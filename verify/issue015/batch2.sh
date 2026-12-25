#!/bin/bash
# Queue runner for issue-015 decks on buildhost: at most MAX jobs (visc015-* units, this one excluded),
# each launched as its own systemd --user unit; waits for MemAvailable > MINMEM_GB before a launch.
# Exits when the queue is empty and its jobs have ended.  usage: batch.sh QUEUE_FILE [MAX] [MINMEM_GB]
# QUEUE_FILE lines: NAME SRC_DECK RATIO [LEVEL [TAU [HOLD_PERIOD [FIRST_INCREMENT]]]]
q=$1; max=${2:-6}; minmem=${3:-24}
active() { systemctl --user list-units 'visc015-*' --state=active,activating --no-legend --plain | grep -v visc015-sched | wc -l; }
while read -r name src ratio level extra; do
  [ -z "$name" ] && continue
  while [ "$(active)" -ge "$max" ] || [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$minmem" ]; do sleep 30; done
  unit=visc015-${name%_rel0007}; [ -n "${level:-}" ] && [ "$level" != 1 ] && unit=$unit-L$level
  systemd-run --user --unit="$unit" --collect -p RuntimeMaxSec=3300 $HOME/visc015/bin/run_one.sh "$name" "$src" "$ratio" ${level:-1} $extra
  echo "$(date -Is) launched $unit"; sleep 20
done < "$q"
while [ "$(active)" -gt 0 ]; do sleep 60; done
echo "$(date -Is) batch done"
