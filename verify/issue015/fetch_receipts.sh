#!/bin/bash
# Classify finished buildhost runs (exit.txt present, no receipt yet) and copy receipts to issues/evidence/015-visc-*.json.
# usage (repo root): verify/issue015/fetch_receipts.sh
ssh buildhost 'cd ~/visc015 && for e in */exit.txt */L*/exit.txt; do d=${e%/exit.txt}; [ -f $d/audit.json ] || continue; python3 bin/classify.py $d $d/receipt.json > $d/class.txt; done; true'
mkdir -p issues/evidence
ssh buildhost 'cd ~/visc015 && ls */receipt.json */L*/receipt.json 2>/dev/null' | while read -r r; do
  d=${r%/receipt.json}; base=${d%%/*}; short=${base%_rel0007}; lvl=${d#$base}; lvl=${lvl#/}
  out=issues/evidence/015-visc-$short${lvl:+-$lvl}.json
  scp -q "buildhost:visc015/$r" "$out"
done
