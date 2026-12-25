#!/bin/bash
# Start the rerun queue only once the main queue has launched its last deck (no two schedulers racing).
cd $HOME/visc015
while :; do n=0; while read a b c; do [ -d $a ] || [ -d stopped-serial-$a ] || n=$((n+1)); done < queue.txt; [ $n -eq 0 ] && break; sleep 60; done
sleep 30
exec $HOME/visc015/bin/batch2.sh $HOME/visc015/queue3.txt 6 24
