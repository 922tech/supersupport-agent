"""Credential ciphers (X25519 sealed box)."""

from __future__ import annotations

import base64
import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


class Cipher(ABC):
    """Symmetric-looking encrypt/decrypt over opaque byte strings."""

    @abstractmethod
    def encrypt(self, plaintext: bytes) -> bytes:
        """Return ciphertext bytes (may include envelope metadata)."""

    @abstractmethod
    def decrypt(self, ciphertext: bytes) -> bytes:
        """Return plaintext bytes; raise ValueError on failure."""


class X25519SealedBoxCipher(Cipher):
    """Encrypt to an X25519 public key; decrypt with the matching private key.

    Wire format: ``mcp1`` || eph_pk(32) || nonce(12) || ChaCha20-Poly1305(ct+tag)
    Key: HKDF-SHA256 over X25519 shared secret.
    """

    MAGIC = b"mcp1"
    _EPH_LEN = 32
    _NONCE_LEN = 12
    _HKDF_INFO_PREFIX = b"supersupport-mcp-creds-v1"

    def __init__(self, private_key: X25519PrivateKey) -> None:
        self._private = private_key
        self._public_raw = private_key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )

    @classmethod
    def from_pem(cls, pem: bytes) -> X25519SealedBoxCipher:
        key = serialization.load_pem_private_key(pem, password=None)
        if not isinstance(key, X25519PrivateKey):
            raise ValueError("PEM is not an X25519 private key")
        return cls(key)

    @classmethod
    def from_pem_path(cls, path: Path | str) -> X25519SealedBoxCipher:
        return cls.from_pem(Path(path).read_bytes())

    @classmethod
    def from_alias(
        cls,
        alias: str,
        *,
        keys_dir: Path | str | None = None,
    ) -> X25519SealedBoxCipher:
        name = _normalize_key_alias(alias)
        root = Path(keys_dir) if keys_dir is not None else _default_keys_dir()
        path = root / f"{name}.pem"
        if not path.is_file():
            raise FileNotFoundError(f"unknown mcp_key_alias: {name}")
        return cls.from_pem_path(path)

    def encrypt(self, plaintext: bytes) -> bytes:
        if not isinstance(plaintext, (bytes, bytearray)):
            raise TypeError("plaintext must be bytes")
        eph = X25519PrivateKey.generate()
        eph_pub_raw = eph.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        shared = eph.exchange(self._private.public_key())
        key = self._kdf(shared, ephemeral_public=eph_pub_raw)
        nonce = os.urandom(self._NONCE_LEN)
        ct = ChaCha20Poly1305(key).encrypt(nonce, bytes(plaintext), eph_pub_raw)
        return self.MAGIC + eph_pub_raw + nonce + ct

    def decrypt(self, ciphertext: bytes) -> bytes:
        if not isinstance(ciphertext, (bytes, bytearray)):
            raise TypeError("ciphertext must be bytes")
        blob = bytes(ciphertext)
        min_len = len(self.MAGIC) + self._EPH_LEN + self._NONCE_LEN + 16
        if len(blob) < min_len or not blob.startswith(self.MAGIC):
            raise ValueError("ciphertext has invalid envelope")
        o = len(self.MAGIC)
        eph_pub_raw = blob[o : o + self._EPH_LEN]
        o += self._EPH_LEN
        nonce = blob[o : o + self._NONCE_LEN]
        o += self._NONCE_LEN
        ct = blob[o:]
        try:
            eph_pub = X25519PublicKey.from_public_bytes(eph_pub_raw)
            shared = self._private.exchange(eph_pub)
            key = self._kdf(shared, ephemeral_public=eph_pub_raw)
            return ChaCha20Poly1305(key).decrypt(nonce, ct, eph_pub_raw)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("decrypt failed") from exc

    def encrypt_b64(self, plaintext: bytes) -> str:
        return base64.b64encode(self.encrypt(plaintext)).decode("ascii")

    def decrypt_b64(self, ciphertext_b64: str) -> bytes:
        raw = (ciphertext_b64 or "").strip()
        if not raw:
            raise ValueError("ciphertext is required")
        try:
            blob = base64.b64decode(raw, validate=True)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("ciphertext must be base64") from exc
        return self.decrypt(blob)

    def encrypt_json(self, obj: Mapping[str, Any]) -> str:
        if not isinstance(obj, Mapping) or not obj:
            raise ValueError("payload must be a non-empty object")
        plain = json.dumps(
            {str(k): str(v) for k, v in obj.items() if v is not None},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return self.encrypt_b64(plain)

    def decrypt_json(self, ciphertext_b64: str) -> dict[str, str]:
        try:
            data = json.loads(self.decrypt_b64(ciphertext_b64).decode("utf-8"))
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ValueError("decrypted payload must be UTF-8 JSON") from exc
        if not isinstance(data, dict) or not data:
            raise ValueError("decrypted payload must be a non-empty JSON object")
        out: dict[str, str] = {}
        for k, v in data.items():
            hk = str(k).strip()
            if not hk or v is None:
                continue
            out[hk] = str(v)
        if not out:
            raise ValueError("decrypted payload has no fields")
        return out

    def _kdf(self, shared: bytes, *, ephemeral_public: bytes) -> bytes:
        return HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=self._HKDF_INFO_PREFIX + ephemeral_public + self._public_raw,
        ).derive(shared)


def _normalize_key_alias(alias: str) -> str:
    name = (alias or "").strip()
    if not name or "/" in name or chr(92) in name or name in (".", ".."):
        raise ValueError("invalid mcp_key_alias")
    return name


def _default_keys_dir() -> Path:
    from harness.config import get_settings

    return get_settings().mcp_keys_dir


def encrypt_mcp_credentials(alias: str, headers: dict[str, str]) -> str:
    """Seal headers JSON for ``alias`` (clients/tests)."""
    return X25519SealedBoxCipher.from_alias(alias).encrypt_json(headers)


def decrypt_mcp_credentials(alias: str, ciphertext_b64: str) -> dict[str, str]:
    """Open sealed credentials for ``alias`` → header map."""
    raw = (ciphertext_b64 or "").strip()
    if not raw:
        raise ValueError("mcp_credentials is required when mcp_key_alias is set")
    return X25519SealedBoxCipher.from_alias(alias).decrypt_json(raw)


def mcp_headers_from_sealed(
    mcp_key_alias: str | None,
    mcp_credentials: str | None,
) -> dict[str, str]:
    """Edge helper: sealed request fields → MCP header map.

    Both absent → {}. One without the other → ValueError.
    Call from API / LiveKit — not from TurnService.
    """
    alias = (mcp_key_alias or "").strip()
    creds = (mcp_credentials or "").strip()
    if not alias and not creds:
        return {}
    if not alias or not creds:
        raise ValueError(
            "mcp_key_alias and mcp_credentials must be sent together"
        )
    return decrypt_mcp_credentials(alias, creds)

