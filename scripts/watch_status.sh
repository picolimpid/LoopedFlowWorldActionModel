#!/usr/bin/env bash
# One compact status report of this project's jobs (read-only). Run on server01:  scripts/watch_status.sh
cd "$(dirname "$0")/.." || exit 1
echo "== $(date '+%F %T') server01 jobs"
ps -u "$USER" -o pid,etime,args | grep "[l]wm.libero_eval\|[l]wm.armc_fit\|[r]un_rows.sh\|[r]un_edits.sh" | grep -v "multiprocessing\|shell-snapshots" | cut -c1-150
echo "== server03 jobs and cards"
ssh uiuc-server03 'ps -u hanqim2 -o pid,etime,args | grep "[l]wm\.\|[r]un_rows.sh\|[r]un_edits.sh" | grep -v "multiprocessing" | cut -c1-150
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr "\n" ";"; echo
grep -o "\"1031:[^,}]*" /run/gpu-guard/status.json 2>/dev/null | tr "\n" " "; echo' 2>&1
echo "== streams (row starts and ends)"
for f in logs/s3_*.log logs/armc_fit.log; do
  [ -f "$f" ] || continue
  echo "-- $f"; grep "^==\|average\|minutes\|Traceback\|Error\|failed\|^done\|to encode" "$f" | tail -6 | cut -c1-260
done
echo "== results"
python3 - <<'PY'
import glob, json, collections
for d in sorted(glob.glob('results/stage0*/*') + glob.glob('results/plus*/*') + glob.glob('results/armc/closed/*')):
    ok = n = err = 0
    for f in glob.glob(d + '/*/task*.json'):
        r = json.load(open(f)); ok += r['successes']; n += r['trials']; err += 'error' in r
    done = 'DONE' if glob.glob(d + '/summary.json') else 'running/partial'
    print(f"{d:58s} {ok:5d}/{n:<5d} {100 * ok / max(n, 1):5.1f}%  errors {err}  {done}")
PY
