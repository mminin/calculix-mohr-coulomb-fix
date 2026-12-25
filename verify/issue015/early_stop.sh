#!/bin/bash
# Stop the solver of an issue-015 run once its hold has clearly become steady flow, so the slot frees up.
# Trigger (from job.sta and the printed overstress only): at least three decades of hold time past the
# first hold increment, overstress > 0.05 c, and overstress at the end >= 0.95 x its value at a tenth of
# the hold time. Sends SIGTERM to ccx only (CalculiX then writes its last converged state); run_one.sh
# goes on to audit and classify the run as usual. Exits when no visc015 job unit is active.
cd $HOME/visc015 || exit 1
active() { systemctl --user list-units 'visc015-*' --state=active,activating --no-legend --plain | grep -v -e visc015-sched | awk '{print $1}'; }
while :; do
  units=$(active); [ -z "$units" ] && break
  for u in $units; do
    pid=$(systemctl --user show -p MainPID --value $u); [ "$pid" -gt 0 ] 2>/dev/null || continue
    dir=$(tr '\0' ' ' < /proc/$pid/cmdline | awk '{n=$3; l=$6; d=ENVIRON["HOME"]"/visc015/"n; if (l!="" && l!="1") d=d"/L"l; print d}')
    [ -f "$dir/job.sta" ] && [ ! -f "$dir/early_stop.txt" ] || continue
    first=$(awk '/^ratio/{print $10}' $dir/meta.txt)
    verdict=$(python3 - "$dir" "$first" <<'PY'
import sys
d, first = sys.argv[1], float(sys.argv[2])
vals = [float(l.split('=')[1].split()[0]) for l in open(d+'/log.txt') if 'viscous overstress' in l]
sta = [l.split() for l in open(d+'/job.sta')]
sta = [(int(f[0]), float(f[4])) for f in sta if len(f) == 7 and f[0].isdigit() and f[2].isdigit()]
n = min(len(vals), len(sta)); hold = [(t, v) for (s, t), v in zip(sta[:n], vals[:n]) if s == 3]
if len(hold) < 5: print('no'); sys.exit()
t0 = hold[0][0]-first; te = hold[-1][0]-t0
if te < 1e3*first: print('no'); sys.exit()
ref = min(hold, key=lambda x: abs((x[0]-t0)-te/10))[1]; ov = hold[-1][1]
print('yes %.4g %.4g %.4g' % (te, ref, ov) if ov > .05 and ov >= .95*ref else 'no')
PY
)
    case $verdict in yes*)
      echo "$(date -Is) steady flow: hold time, overstress at a tenth of it, overstress now = ${verdict#yes }" > $dir/early_stop.txt
      t1=$(pgrep -P $pid | head -1); t2=$(pgrep -P $t1 | head -1); kill -TERM $(pgrep -P $t2)   # run_one.sh > time > timeout > ccx
      echo "$(date -Is) $u stopped: $verdict";;
    esac
  done
  sleep 60
done
echo "$(date -Is) watcher done"
