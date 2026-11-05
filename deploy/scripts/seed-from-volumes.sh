#!/usr/bin/env bash
# Seed OpenSearch (selected indexes) + Postgres from ./backups volume.
# Does NOT bake backups into the image — reads BACKUPS_DIR at runtime.
set -euo pipefail

HOST="${OPENSEARCH_HOST:-opensearch}"
PORT="${OPENSEARCH_PORT:-9201}"
OS_USER="${OPENSEARCH_USER:-admin}"
OS_PASS="${OPENSEARCH_PASSWORD:-infini_ggg_foow_OS_01}"

PG_HOST="${POSTGRES_HOST:-postgres}"
PG_PORT="${POSTGRES_PORT:-5432}"
PG_USER="${POSTGRES_USER:-postgres}"
PG_PASS="${POSTGRES_PASSWORD:-1234}"
PG_DB="${POSTGRES_DB:-supersupport}"

BACKUPS_DIR="${BACKUPS_DIR:-/backups}"
OS_ROOT="${BACKUPS_DIR}/opensearch"
PG_ROOT="${BACKUPS_DIR}/postgres"

INDEXES=(
  supersupport_history
  supersupport_checkpoints
  supersupport_kb
  mem0_memories
  mem0migrations
)

pick_stamp() {
  local root="$1"
  if [[ -n "${SEED_STAMP:-}" ]]; then
    echo "${SEED_STAMP}"
    return
  fi
  if [[ -f "${root}/latest" ]]; then
    cat "${root}/latest"
    return
  fi
  # newest directory
  ls -1 "${root}" 2>/dev/null | sort | tail -1 || true
}

echo "==> Waiting for OpenSearch ${HOST}:${PORT}"
for i in $(seq 1 60); do
  if curl -s -u "${OS_USER}:${OS_PASS}" "http://${HOST}:${PORT}" >/dev/null; then
    break
  fi
  sleep 2
done

echo "==> Waiting for Postgres ${PG_HOST}:${PG_PORT}"
export PGPASSWORD="${PG_PASS}"
for i in $(seq 1 60); do
  if pg_isready -h "${PG_HOST}" -p "${PG_PORT}" -U "${PG_USER}" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

# --- OpenSearch ---
OS_STAMP="$(pick_stamp "${OS_ROOT}")"
if [[ -z "${OS_STAMP}" || ! -d "${OS_ROOT}/${OS_STAMP}" ]]; then
  echo "==> No OpenSearch backup under ${OS_ROOT} — skip OS seed"
else
  echo "==> Seeding OpenSearch from ${OS_ROOT}/${OS_STAMP}"
  for idx in "${INDEXES[@]}"; do
    dir="${OS_ROOT}/${OS_STAMP}/${idx}"
    if [[ ! -d "${dir}" ]]; then
      echo "    skip ${idx} (missing)"
      continue
    fi
    echo "    restore ${idx}"
    # Recreate index from saved settings/mappings if present
    if [[ -f "${dir}/index.json" ]]; then
      python3 - "${dir}/index.json" "http://${HOST}:${PORT}" "${OS_USER}" "${OS_PASS}" "${idx}" <<'PY'
import base64, json, sys, urllib.error, urllib.request

path, base, user, password, idx = sys.argv[1:6]
auth = base64.b64encode(f"{user}:{password}".encode()).decode()
raw = json.loads(open(path, encoding="utf-8").read())
body = raw.get(idx) or next(iter(raw.values()))
# Drop read-only / uuid bits
settings = (body.get("settings") or {}).get("index") or body.get("settings") or {}
clean_settings = {
    k: v
    for k, v in settings.items()
    if k
    not in {
        "uuid",
        "version",
        "creation_date",
        "provided_name",
        "routing",
        "resize",
        "store",
    }
    and not str(k).startswith("routing")
}
# keep shards/replicas if present
keep = {}
for k, v in clean_settings.items():
    if k in ("number_of_shards", "number_of_replicas") or "knn" in str(k):
        keep[k] = v
payload = {"settings": keep or {"number_of_shards": 1, "number_of_replicas": 0}}
if "mappings" in body:
    payload["mappings"] = body["mappings"]

def call(method, url, data=None):
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Authorization", f"Basic {auth}")
    if data is not None:
        r.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(r, timeout=60) as res:
            return res.status, res.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()

# delete if exists
call("DELETE", f"{base.rstrip('/')}/{idx}")
status, resp = call(
    "PUT",
    f"{base.rstrip('/')}/{idx}",
    data=json.dumps(payload).encode(),
)
print(f"      create index HTTP {status}")
if status >= 400:
    print(resp[:300])
PY
    fi
    if [[ -f "${dir}/data.ndjson" ]]; then
      python3 - "${dir}/data.ndjson" "http://${HOST}:${PORT}" "${OS_USER}" "${OS_PASS}" "${idx}" <<'PY'
import base64, json, sys, urllib.request

path, base, user, password, idx = sys.argv[1:6]
auth = base64.b64encode(f"{user}:{password}".encode()).decode()
base = base.rstrip("/")

def bulk(lines: list[str]) -> None:
    if not lines:
        return
    body = ("\n".join(lines) + "\n").encode()
    r = urllib.request.Request(f"{base}/_bulk", data=body, method="POST")
    r.add_header("Authorization", f"Basic {auth}")
    r.add_header("Content-Type", "application/x-ndjson")
    with urllib.request.urlopen(r, timeout=180) as res:
        out = json.load(res)
    if out.get("errors"):
        # print first error only
        for item in out.get("items") or []:
            for v in item.values():
                if v.get("error"):
                    print("      bulk error:", v["error"])
                    return

batch: list[str] = []
n = 0
with open(path, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        doc = json.loads(line)
        _id = doc.get("_id")
        src = doc.get("_source") or {}
        meta = {"index": {"_index": idx, "_id": _id}} if _id else {"index": {"_index": idx}}
        batch.append(json.dumps(meta, ensure_ascii=False))
        batch.append(json.dumps(src, ensure_ascii=False))
        n += 1
        if len(batch) >= 400:
            bulk(batch)
            batch = []
if batch:
    bulk(batch)
print(f"      bulk indexed {n} docs")
PY
    fi
  done
fi

# --- Postgres ---
PG_STAMP="$(pick_stamp "${PG_ROOT}")"
if [[ -z "${PG_STAMP}" || ! -d "${PG_ROOT}/${PG_STAMP}" ]]; then
  echo "==> No Postgres backup under ${PG_ROOT} — skip PG seed (migrations still apply on app start)"
else
  DUMP="${PG_ROOT}/${PG_STAMP}/${PG_DB}.dump"
  SQL="${PG_ROOT}/${PG_STAMP}/${PG_DB}.sql"
  echo "==> Seeding Postgres from ${PG_ROOT}/${PG_STAMP}"
  if [[ -f "${DUMP}" ]]; then
    # Drop+recreate public schema objects via pg_restore --clean
    pg_restore -h "${PG_HOST}" -p "${PG_PORT}" -U "${PG_USER}" -d "${PG_DB}" \
      --clean --if-exists --no-owner --no-acl "${DUMP}" \
      || echo "    pg_restore finished with warnings (often OK)"
  elif [[ -f "${SQL}" ]]; then
    psql -h "${PG_HOST}" -p "${PG_PORT}" -U "${PG_USER}" -d "${PG_DB}" -f "${SQL}"
  else
    echo "    no ${PG_DB}.dump or .sql found — skip"
  fi
fi

echo "==> Seed complete"
