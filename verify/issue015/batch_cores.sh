#!/bin/bash
# Core-budget queue for the second issue-015 batch: launch each line when the threads of running jobs
# plus its own fit in BUDGET; every job gets the time left to the common DEADLINE (epoch s) as its limit.
# usage: batch_cores.sh QUEUE BUDGET DEADLINE    QUEUE lines: NAME SRC RATIO LEVEL TAU PERIOD FIRST THREADS
q=$1; budget=$2; deadline=$3
used() { local s=0; for u in $(systemctl --user list-units 'visc015-*' --state=active,activating --no-legend --plain | awk '{print $1}' | grep -v visc015-sched); do
  t=$(systemctl --user show -p Description --value $u | awk '{print $NF}'); s=$((s+t)); done; echo $s; }
while read -r name src ratio level tau period first nt hmax; do
  [ -z "$name" ] && continue
  while [ $(( $(used) + nt )) -gt $budget ]; do sleep 30; done
  left=$(( deadline - $(date +%s) - 120 )); [ $left -lt 600 ] && { echo "$(date -Is) no time left for $name"; continue; }
  systemd-run --user --unit="visc015-$name" --collect --description="visc015 $name threads $nt" -p RuntimeMaxSec=$((left+300)) \
    $HOME/visc015/bin/${RUNNER:-run_two.sh} "$name" "$src" "$ratio" "$level" "$tau" "$period" "$first" "$nt" "$left" $hmax
  echo "$(date -Is) launched $name ($nt threads, limit $left s)"; sleep 15
done < "$q"
while [ "$(used)" -gt 0 ]; do sleep 60; done
echo "$(date -Is) batch done"
