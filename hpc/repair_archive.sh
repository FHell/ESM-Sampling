#!/bin/bash
# Make up the archive copy and the index lines of finished runs whose last step failed (e.g. no space or no free file on
# the project folder): what hpc/run.sh does at its end, for the runs that lack it. Adds only; nothing is overwritten in
# the ledgers, and runs without a final status in run.toml (still computing, preempted) are left alone.
#   bash hpc/repair_archive.sh <campaign> [go]      without "go": only lists what is missing
set -euo pipefail
camp=$1; go=${2:-}
P=${ESM_PROJ:-/p/projects/coen/esm}; T=${ESM_TMP:-/p/tmp/hellmann/esm}
val() { grep -E "^$1 = " "$2" | tail -1 | sed -E 's/^[a-z_]+ = //; s/^"(.*)"$/\1/'; }
for d in "$T/runs/$camp"/*/; do
    r=$(basename "$d"); t=$d/run.toml
    [ -f "$t" ] || continue
    st=$(val status "$t" || true)
    [ "$st" = finished ] || [ "$st" = failed ] || continue
    todo=$(rsync -ain --exclude 'snapshot*' --exclude '.snapshot*' --exclude STOP "$d" "$P/archive/$camp/$r/" | grep -c '^>f' || true)
    line=$(python3 -I - "$t" "$d" <<'PY'
import sys, json, re
last = {}
for l in open(sys.argv[1]):
    m = re.match(r'(\w+) = (.*)$', l)
    if m: last[m[1]] = m[2].strip('"')
g = lambda k: last.get(k, "")
print(json.dumps(dict(run_id=g("run_id"), campaign=g("campaign"), config=g("config"), commit=g("commit"), data_sha=g("data_sha"),
    mode=g("mode"), job_id=g("job_id"), status=g("status"), exit=int(g("exit")), start=g("start"), end=g("end"),
    restarts=int(g("restart_count")), cpus=int(g("cpus")), elapsed=g("elapsed"), max_rss=g("max_rss"), energy_j=g("energy_j"),
    rundir=sys.argv[2].rstrip("/")), separators=(",", ":")))
PY
)
    need=()
    for l in "$P/ledger/runs.jsonl" "$P/campaigns/$camp/runs.jsonl"; do
        grep -qF "\"run_id\":\"$r\"" "$l" 2>/dev/null || need+=("$l")
    done
    [ "$todo" -gt 0 ] || [ ${#need[@]} -gt 0 ] || continue
    echo "$r: $todo files to copy, ${#need[@]} index lines missing"
    [ "$go" = go ] || continue
    if [ "$todo" -gt 0 ]; then
        mkdir -p "$P/archive/$camp/$r"
        rsync -a --exclude 'snapshot*' --exclude '.snapshot*' --exclude STOP "$d" "$P/archive/$camp/$r/"
    fi
    ( flock -w 20 9; for l in "${need[@]}"; do echo "$line" >> "$l"; done ) 9>> "$P/ledger/.lock"
done
