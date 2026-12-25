#!/bin/sh
# Byte-identity of the stabilization build against the selected base build with
# the option absent. usage: bitid.sh TARGET DECK...   (frd date/time lines excluded)
# Override the original experiment paths with CCX_STAB_WORK, CCX_BASE_BINARY,
# CCX_STAB_BINARY and CCX_BITID_OUTPUT. For the full rebase checks (including
# required output files and process statuses), use ../issue026/check_rebase.py.
set -u
R=${CCX_STAB_WORK:-$HOME/work/issue025_stabilize}
t=$1; shift
base_bin=${CCX_BASE_BINARY:-$R/bin/ccx-$t-base}
stab_bin=${CCX_STAB_BINARY:-$R/bin/ccx-$t-stab}
base_bin=$(realpath "$base_bin") || exit 1
stab_bin=$(realpath "$stab_bin") || exit 1
out=${CCX_BITID_OUTPUT:-$R/bitid/$t}
failed=no
for deck in "$@"; do
  name=$(basename "$deck" .inp)
  for b in base stab; do
    d=$out/$name/$b; rm -rf "$d"; mkdir -p "$d"; cp "$deck" "$d/job.inp"
    case $b in base) bin=$base_bin;; stab) bin=$stab_bin;; esac
    (cd "$d" && env -u CCX_MC_TCUT OMP_NUM_THREADS=1 CCX_MC_TCUT_RATIO=0.2840254 \
      timeout 30m "$bin" -i job > job.log 2>&1; echo $? > rc)
  done
  a=$out/$name/base; s=$out/$name/stab; same=yes
  cmp -s "$a/rc" "$s/rc" || same=no
  case $(cat "$a/rc"):$(cat "$s/rc") in
    0:0|201:201) ;;
    *) same="no(status)" ;;
  esac
  for ext in dat sta cvg; do
    if [ ! -f "$a/job.$ext" ] || [ ! -f "$s/job.$ext" ]; then
      same="no(missing $ext)"; continue
    fi
    cmp -s "$a/job.$ext" "$s/job.$ext" || same="no($ext)"
  done
  if [ -f "$a/job.frd" ] && [ -f "$s/job.frd" ]; then
    grep -v 'UDATE\|UTIME\|UCOMPILETIME' "$a/job.frd" > "$a/frd.cmp"; grep -v 'UDATE\|UTIME\|UCOMPILETIME' "$s/job.frd" > "$s/frd.cmp"
    cmp -s "$a/frd.cmp" "$s/frd.cmp" || same="no(frd)"
  else
    same="no(missing frd)"
  fi
  echo "$t $name rc $(cat "$a/rc")/$(cat "$s/rc") identical=$same"
  [ "$same" = yes ] || failed=yes
done
[ "$failed" = no ]
