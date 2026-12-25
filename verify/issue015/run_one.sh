#!/bin/bash
# One deck of the issue-015 viscous classification (patch 0033). Run on buildhost under systemd-run --user.
# usage: run_one.sh NAME SRC_DECK RATIO [LEVEL] [TAU] [HOLD_PERIOD] [FIRST_INCREMENT]
# Copies SRC_DECK (read only) to ~/visc015/NAME[/L<level>], adds the hold step, runs ccx with a hard
# 2700 s limit, then audits the final state with hold_audit.py.
set -u
name=$1; src=$2; ratio=$3; level=${4:-1}; tau=${5:-1e-3}; period=${6:-100}; first=${7:-1e-2}
bin=$HOME/visc015/bin/ccx-2.21-0033
# Decks listed in bin/mt_list use the threaded-SPOOLES fallback (2.21 + 0031 + 0033, --mt): the serial
# release-check build cannot finish the largest meshes inside the 2700 s limit.
grep -qx "$name" $HOME/visc015/bin/mt_list 2>/dev/null && bin=$HOME/visc015/bin/ccx-2.21-0031-0033-mt
dir=$HOME/visc015/$name; [ "$level" != 1 ] && dir=$dir/L$level
mkdir -p "$dir" && cd "$dir" || exit 1
python3 $HOME/visc015/bin/prepare_deck.py "$src" job.inp "$period" "$first" --level "$level" || { echo prepare-failed > exit.txt; exit 1; }
{ echo "name $name"; echo "src $src"; echo "src_sha256 $(sha256sum < "$src" | cut -d' ' -f1)";
  echo "job_sha256 $(sha256sum < job.inp | cut -d' ' -f1)"; echo "bin $bin"; echo "bin_sha256 $(sha256sum < $bin | cut -d' ' -f1)";
  echo "ratio $ratio level $level tau $tau hold_period $period first_increment $first"; echo "host $(hostname) start $(date -Is)"; } > meta.txt
env -i PATH=$PATH HOME=$HOME OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE CCX_NPROC_EQUATION_SOLVER=4 \
    CCX_MC_TCUT_RATIO=$ratio CCX_MC_VISCOSITY=$tau /usr/bin/time -f "%e s %M KB" -o time.txt timeout 2700 $bin -i job > log.txt 2>&1
echo $? > exit.txt; echo "end $(date -Is)" >> meta.txt
OPENBLAS_NUM_THREADS=1 python3 $HOME/visc015/bin/hold_audit.py "$dir" "$ratio" audit.json --level "$level" --tau "$tau" > audit.txt 2>&1
rm -f job.frd job.12d spooles.out
