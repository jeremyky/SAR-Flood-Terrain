#!/bin/bash
# Zenodo deposit for the archive built by slurm/archive.sbatch. Never publishes: you review the draft in the
# browser and press Publish there. Run from the repository root.
#
#   bash scripts/zenodo_upload.sh create                 # empty draft with paper/zenodo.json; prints the reserved DOI
#   bash scripts/zenodo_upload.sh upload <dir>           # upload every file in <dir> to that draft (resumable)
#   bash scripts/zenodo_upload.sh check  <dir>           # compare the draft's files (MD5) with <dir>
#
# Token: a Zenodo personal access token with scopes deposit:write and deposit:actions, in $ZENODO_TOKEN or in
# ~/.zenodo_token (chmod 600); it is passed to curl through a file descriptor, never on the command line.
# ZENODO_URL=https://sandbox.zenodo.org for a dry run on the test server (separate account and token). The
# draft id is kept in paper/zenodo_draft.json (paper/zenodo_draft.sandbox.json for the sandbox; not secret).
set -euo pipefail
URL=${ZENODO_URL:-https://zenodo.org}
STATE=paper/zenodo_draft.json
[[ $URL == *sandbox* ]] && STATE=paper/zenodo_draft.sandbox.json
TOKEN=${ZENODO_TOKEN:-$(cat ~/.zenodo_token 2>/dev/null || true)}
[ -n "$TOKEN" ] || { echo "no token: set ZENODO_TOKEN or write it to ~/.zenodo_token" >&2; exit 1; }
api() {  # curl with the token; prints the body, fails with Zenodo's message on an HTTP error
  local out code
  out=$(curl ${CURL_PROGRESS:--sS} -w '\n%{http_code}' \
        -H @<(printf 'Authorization: Bearer %s\n' "$TOKEN") "$@") || return 1
  code=${out##*$'\n'}; out=${out%$'\n'*}
  [[ $code == 2* ]] || { echo "HTTP $code: $out" >&2; return 1; }
  printf '%s\n' "$out"
}
field() { python3 -c "import json,sys; d=json.load(open('$STATE')); print($1)"; }
files() {  # the draft's files as "name size md5 status" lines (Zenodo/InvenioRDM files API)
  local out try
  for try in 1 2 3 4 5; do
    out=$(api "$URL/api/records/$(field "d['id']")/draft/files") && break
    [ "$try" = 5 ] && return 1; sleep 30
  done
  python3 -c '
import json, sys
for f in json.load(sys.stdin)["entries"]:
    print(f["key"], int(f.get("size") or 0), (f.get("checksum") or "-").split(":")[-1], f["status"])' <<< "$out"
}

case ${1:-} in
create)
  [ ! -e "$STATE" ] || { echo "$STATE exists (draft already created); delete it to start over" >&2; exit 1; }
  api -H "Content-Type: application/json" -X POST "$URL/api/deposit/depositions" -d @paper/zenodo.json \
    > "$STATE.tmp" || { rm -f "$STATE.tmp"; exit 1; }
  mv "$STATE.tmp" "$STATE"
  echo "draft:        $(field "d['links']['html']")"
  echo "reserved DOI: $(field "d['metadata']['prereserve_doi']['doi']")"
  echo "next: replace 10.5281/zenodo.PENDING with it (git grep -l 'zenodo[.]PENDING'), commit, sbatch slurm/archive.sbatch"
  ;;
upload)
  dir=${2:?archive directory}
  # Zenodo's files API, three steps per file (register, send content, commit); a single-request upload of a
  # multi-GB file fails there. Any step can time out at Zenodo's gateway, so each file is retried from the
  # state the draft reports (content in but commit lost: commit again). Rerunning skips committed files.
  base="$URL/api/records/$(field "d['id']")/draft/files"
  progress=-sS; [ -t 2 ] && progress="-S --progress-bar"
  for f in "$dir"/*; do
    name=$(basename "$f"); size=$(stat -c %s "$f")
    for try in 1 2 3 4 5 6; do
      [ "$try" = 1 ] || sleep 60
      listing=$(files) || { echo "file listing failed; retrying" >&2; continue; }
      st=$(awk -v n="$name" '$1 == n {print $2 ":" $4}' <<< "$listing")
      [ "$st" = "$size:completed" ] && { echo "done    $name"; continue 2; }
      [ "$try" = 6 ] && break
      if [ "$st" = "$size:pending" ]; then api -X POST "$base/$name/commit" > /dev/null || true; continue; fi
      [ -z "$st" ] || api -X DELETE "$base/$name" > /dev/null || true   # partial earlier attempt
      echo "upload  $name ($(du -h "$f" | cut -f1))$([ "$try" = 1 ] || echo ", attempt $try")"
      api -X POST -H "Content-Type: application/json" -d "[{\"key\": \"$name\"}]" "$base" > /dev/null &&
        CURL_PROGRESS=$progress api -X PUT -H "Content-Type: application/octet-stream" --upload-file "$f" \
          "$base/$name/content" > /dev/null &&
        api -X POST "$base/$name/commit" > /dev/null || true
    done
    echo "giving up on $name for now (draft state: ${st:-none}); rerun the same command later" >&2; exit 1
  done
  echo "all uploaded; run: bash scripts/zenodo_upload.sh check $dir"
  ;;
check)
  dir=${2:?archive directory}
  files | python3 -c '
import sys, hashlib, pathlib
remote = {name: md5 for name, size, md5, status in (line.split() for line in sys.stdin)}
ok = True
for p in sorted(pathlib.Path(sys.argv[1]).iterdir()):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    r = remote.pop(p.name, None)
    good = r == h.hexdigest()
    ok &= good
    print(("ok      " if good else "MISSING " if r is None else "DIFFERS ") + p.name)
for name in remote:
    print("EXTRA   " + name); ok = False
print("all files match" if ok else "mismatch")
' "$dir"
  ;;
*)
  sed -n 2,12p "$0"; exit 1 ;;
esac
