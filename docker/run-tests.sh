#!/bin/sh
# app-tests entrypoint: full pytest suite, then a smoke run of `serve` (/health) and `mcp --help`.
set -u
cd /app

pytest -q -rs
rc=$?

echo "== smoke: adk-nl2sql mcp --help"
adk-nl2sql mcp --help >/dev/null || rc=1

echo "== smoke: adk-nl2sql serve + /health"
tmp=$(mktemp -d)
# Throwaway sqlite source and a random API key generated here, never stored in the repo.
python - "$tmp" <<'PY'
import json, secrets, sqlite3, sys
d = sys.argv[1]
c = sqlite3.connect(f"{d}/smoke.sqlite")
c.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
c.execute("INSERT INTO items VALUES (1, 'a')")
c.commit()
json.dump({secrets.token_hex(16): {"user_id": "smoke", "allowed_catalogs": ["*"]}},
          open(f"{d}/keys.json", "w"))
PY
# --model names a model so startup needs no key; /health makes no LLM call.
adk-nl2sql serve --sqlite "$tmp/smoke.sqlite" --api-keys-file "$tmp/keys.json" \
  --model gemini-2.5-flash --host 127.0.0.1 --port 8090 > "$tmp/serve.log" 2>&1 &
pid=$!
python - <<'PY' || { rc=1; cat "$tmp/serve.log"; }
import json, sys, time, urllib.request
for _ in range(60):
    try:
        body = json.load(urllib.request.urlopen("http://127.0.0.1:8090/health", timeout=2))
        print("health:", body)
        sys.exit(0 if body.get("status") == "ok" else 1)
    except OSError:
        time.sleep(1)
sys.exit("serve did not answer /health in 60s")
PY
kill "$pid" 2>/dev/null
wait "$pid" 2>/dev/null

echo "== exit code $rc"
exit $rc
