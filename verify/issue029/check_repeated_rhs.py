#!/usr/bin/env python3
"""Check repeated production SPOOLES solves of a healthy captured matrix/RHS.

The optional negative-control mode requires at least one inaccurate threaded
solve. Normal qualification requires every solve accurate at every thread count.
This isolates linear algebra; it does not replace full finite-element suites.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
ROOT=Path(__file__).resolve().parents[2]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('source',type=Path,help='built MT source directory containing spooles.c/spooles.o')
 parser.add_argument('spooles',type=Path)
 parser.add_argument('output',type=Path)
 parser.add_argument('--repetitions',type=int,default=1000)
 parser.add_argument('--expect-failure',action='store_true')
 parser.add_argument('--nonsymmetric',action='store_true',help='exercise nonsymmetric full lower/upper storage using positive row scaling of the captured matrix')
 args=parser.parse_args();source,lib,out=(p.resolve() for p in (args.source,args.spooles,args.output));out.mkdir(parents=True,exist_ok=False)
 if args.repetitions<1:raise ValueError('positive repetition count required')
 fixture=ROOT/'tests/data/issue029-mt-solve.npz'
 with np.load(fixture,allow_pickle=False) as d:
  n=int(d['n']);row=d['row'].astype(np.int32);col=d['column'].astype(np.int32);value=d['value'].astype(np.float64);rhs=d['rhs'].astype(np.float64);sym=int(d['symmetry']);coord=int(d['coord'])
 if args.nonsymmetric:sym=2
 with (out/'matrix.bin').open('wb') as f:
  f.write(np.asarray([n,len(value),sym,coord],dtype=np.int32).tobytes());f.write(row.tobytes());f.write(col.tobytes());f.write(value.tobytes())
 (out/'rhs.bin').write_bytes(rhs.tobytes())
 A=sparse.coo_matrix((value,(row,col)),shape=(n,n)).tocsr();A=A+A.T-sparse.diags(A.diagonal())
 if args.nonsymmetric:A=sparse.diags(1.+.25*(np.arange(n)%7))@A
 normA=float(np.max(np.asarray(abs(A).sum(axis=1))));normb=float(np.max(abs(rhs)))
 reference=spsolve(A,rhs);reference_error=float(np.max(abs(A@reference-rhs))/normb)
 if reference_error>1e-10:raise ValueError('independent reference did not solve the fixture accurately')
 binary=out/'repeated-rhs';command=['cc','-O2','-I',str(source),'-I',str(lib),str(ROOT/'verify/issue029/repeated_rhs.c'),str(source/'spooles.o'),str(lib/'MT/src/spoolesMT.a'),str(lib/'spooles.a'),'-lpthread','-lm','-o',str(binary)]
 subprocess.run(command,check=True)
 report=dict(scope=__doc__,fixture_sha256=sha(fixture),source_sha256=sha(source/'spooles.c'),object_sha256=sha(source/'spooles.o'),harness_sha256=sha(ROOT/'verify/issue029/repeated_rhs.c'),binary_sha256=sha(binary),compile_command=command,independent_residual_over_rhs=reference_error,negative_control=args.expect_failure,nonsymmetric_row_scaling=args.nonsymmetric,runs=[],passed=False)
 try:
  for threads in (1,2,4,8):
   d=out/f'threads-{threads}';d.mkdir();env={k:v for k,v in os.environ.items() if not k.startswith('CCX_')};env.update(CCX_NPROC_EQUATION_SOLVER=str(threads),NUMBER_OF_CPUS=str(threads),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');start=time.monotonic()
   with (d/'solver.log').open('w') as log:
    result=subprocess.run([str(binary),str(out/'matrix.bin'),str(out/'rhs.bin'),str(args.repetitions),str(d/'solutions.bin')],cwd=d,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120)
   if result.returncode:raise ValueError(f'native exit {result.returncode}')
   log_text=(d/'solver.log').read_text(errors='replace')
   if f'Using up to {threads} cpu(s) for spooles' not in log_text:
    raise ValueError('object did not use the requested MT build/thread configuration')
   factor_threads=[int(n) for p in d.glob('spooles*.out')
                   for n in re.findall(r'Using\s+(\d+)\s+threads',p.read_text(errors='replace'))]
   if threads>1 and (len(factor_threads)!=2 or any(n!=threads for n in factor_threads)):
    raise ValueError('both systems must actually factor with the requested parallel thread count')
   raw=(d/'solutions.bin').read_bytes();nn,repeats,systems,reserved=np.frombuffer(raw,dtype=np.int32,count=4);x=np.frombuffer(raw,dtype=np.float64,offset=16).reshape(systems,repeats,nn)
   if nn!=n or repeats!=args.repetitions or systems!=2 or reserved or not np.all(np.isfinite(x)):raise ValueError('invalid native solution records')
   for system,label in enumerate(('structural','radiation')):
    solutions=x[system];residual=np.max(abs((A@solutions.T).T-rhs),axis=1);backward=residual/(normA*np.max(abs(solutions),axis=1)+normb);bad=int(np.sum(backward>1e-12))
    row_result=dict(system=label,threads=threads,factor_threads=factor_threads,solves=int(repeats),bad_solves=bad,worst_backward_error=float(backward.max()),worst_residual_over_rhs=float((residual/normb).max()),native_exit=result.returncode,elapsed_seconds=time.monotonic()-start)
    report['runs'].append(row_result);print(row_result,flush=True)
  observed=any(r['bad_solves'] for r in report['runs']);serial_good=not any(r['bad_solves'] for r in report['runs'] if r['threads']==1)
  report['passed']=(observed and serial_good) if args.expect_failure else not observed
  report['classification']='negative_control_observed' if args.expect_failure and report['passed'] else 'all_production_solves_accurate' if report['passed'] else 'failed'
  if not report['passed']:raise ValueError('negative control not observed' if args.expect_failure else 'inaccurate production triangular solve')
 finally:(out/'results.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
