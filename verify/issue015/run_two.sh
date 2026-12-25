#!/bin/bash
# Second-batch run of one issue-015 deck (threaded SPOOLES 89dcbee build, chosen thread count, own timeout).
# usage: run_two.sh NAME SRC_DECK RATIO LEVEL TAU HOLD_PERIOD FIRST_INCREMENT THREADS TIMEOUT_S
set -u
name=$1; src=$2; ratio=$3; level=$4; tau=$5; period=$6; first=$7; nt=$8; limit=$9
bin=$HOME/visc015/bin/ccx-2.21-89dcbee-mt
dir=$HOME/visc015/$name; mkdir -p "$dir" && cd "$dir" || exit 1
python3 $HOME/visc015/bin/prepare_deck.py "$src" job.inp "$period" "$first" --level "$level" || { echo prepare-failed > exit.txt; exit 1; }
{ echo "name $name"; echo "src $src"; echo "src_sha256 $(sha256sum < "$src" | cut -d' ' -f1)";
  echo "job_sha256 $(sha256sum < job.inp | cut -d' ' -f1)"; echo "bin $bin"; echo "bin_sha256 $(sha256sum < $bin | cut -d' ' -f1)";
  echo "ratio $ratio level $level tau $tau hold_period $period first_increment $first"; echo "threads $nt timeout_s $limit";
  echo "host $(hostname) start $(date -Is)"; } > meta.txt
env -i PATH=$PATH HOME=$HOME OMP_NUM_THREADS=$nt OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE CCX_NPROC_EQUATION_SOLVER=$nt \
    CCX_MC_TCUT_RATIO=$ratio CCX_MC_VISCOSITY=$tau /usr/bin/time -f "%e s %M KB" -o time.txt timeout $limit $bin -i job > log.txt 2>&1
echo $? > exit.txt; echo "end $(date -Is)" >> meta.txt
OPENBLAS_NUM_THREADS=1 python3 $HOME/visc015/bin/hold_audit.py "$dir" "$ratio" audit.json --level "$level" --tau "$tau" > audit.txt 2>&1
python3 $HOME/visc015/bin/classify.py "$dir" receipt.json > class.txt 2>&1
rm -f job.frd job.12d spooles.out
