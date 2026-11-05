#!/usr/bin/env bash
# Backup ONLY SuperSupport / mem0 indexes (not security, audit, kibana, etc.).
set -euo pipefail

HOST="${OPENSEARCH_HOST:-opensearch}"
PORT="${OPENSEARCH_PORT:-9201}"
USER="${OPENSEARCH_USER:-admin}"
PASS="${OPENSEARCH_PASSWORD:-infini_ggg_foow_OS_01}"
OUT="${BACKUPS_DIR:-/backups}/opensearch"
STAMP="${BACKUP_STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}"
DEST="${OUT}/${STAMP}"

INDEXES=(
  supersupport_history
  supersupport_checkpoints
  supersupport_kb
  mem0_memories
  mem0migrations
)

mkdir -p "${DEST}"
echo "==> OpenSearch backup → ${DEST}"

for idx in "${INDEXES[@]}"; do
  code=$(curl -s -o /dev/null -w "%{http_code}" -u "${USER}:${PASS}" \
    "http://${HOST}:${PORT}/${idx}" || true)
  if [[ "${code}" != "200" ]]; then
    echo "    skip ${idx} (HTTP ${code})"
    continue
  fi
  echo "    dump ${idx}"
  mkdir -p "${DEST}/${idx}"
  curl -s -u "${USER}:${PASS}" "http://${HOST}:${PORT}/${idx}" \
    > "${DEST}/${idx}/index.json"
  curl -s -u "${USER}:${PASS}" -H 'Content-Type: application/json' \
    -X POST "http://${HOST}:${PORT}/${idx}/_search?scroll=2m" \
    -d '{"size":500,"query":{"match_all":{}}}' \
    > "${DEST}/${idx}/_page0.json"
  python3 - "${DEST}/${idx}" "http://${HOST}:${PORT}" "${USER}" "${PASS}" <<'PY'
import base64, json, sys, urllib.request
from pathlib import Path

dest = Path(sys.argv[1])
base = sys.argv[2].rstrip("/")
user, password = sys.argv[3], sys.argv[4]
auth = base64.b64encode(f"{user}:{password}".encode()).decode()

def req(url, data=None, method="GET"):
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Authorization", f"Basic {auth}")
    if data is not None:
        r.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(r, timeout=180) as res:
        return json.load(res)

page = json.loads((dest / "_page0.json").read_text())
scroll_id = page.get("_scroll_id")
out = dest / "data.ndjson"
n = 0
with out.open("w", encoding="utf-8") as f:
    while True:
        hits = (page.get("hits") or {}).get("hits") or []
        if not hits:
            break
        for h in hits:
            rec = {
                "_index": h.get("_index"),
                "_id": h.get("_id"),
                "_source": h.get("_source"),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
        if not scroll_id:
            break
        page = req(
            f"{base}/_search/scroll",
            data=json.dumps({"scroll": "2m", "scroll_id": scroll_id}).encode(),
            method="POST",
        )
        scroll_id = page.get("_scroll_id")
    if scroll_id:
        try:
            req(
                f"{base}/_search/scroll",
                data=json.dumps({"scroll_id": [scroll_id]}).encode(),
                method="DELETE",
            )
        except Exception:
            pass
(dest / "data.meta.json").write_text(json.dumps({"docs": n}), encoding="utf-8")
(dest / "_page0.json").unlink(missing_ok=True)
print(f"      {n} docs")
PY
done

echo "${STAMP}" > "${OUT}/latest"
echo "==> OpenSearch backup done (${STAMP})"
