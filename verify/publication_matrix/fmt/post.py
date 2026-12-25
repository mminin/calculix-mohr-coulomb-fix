from pathlib import Path
import subprocess,sys,os,time,json,hashlib,signal,re,shutil
s=Path(__file__).resolve().parent;serial=Path(sys.argv[1]).resolve()  # completed serial --forecast full suite of the same series (forecast export root)
report_path=s/'output-qualification.json';assert not report_path.exists()
report=dict(source_commit=(s/'SOURCE_COMMIT').read_text().strip(),state='waiting_for_native_suites',configs={},phases=[],full_mt_qualified=False,release_ready=False)
env={k:v for k,v in os.environ.items() if not k.startswith('CCX_') and k not in ('NUMBER_OF_CPUS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS')};env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save():
 p=report_path.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2)+'\n');p.replace(report_path)
def call(name,tool,args,limit=1800):
 cmd=[sys.executable,str(s/'verify/issue029'/tool),*[str(x) for x in args]];log=s/(name+'.log');save()
 with log.open('x') as stream:
  p=subprocess.Popen(cmd,cwd=s,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
  try:code=p.wait(timeout=limit);timeout=False
  except subprocess.TimeoutExpired:
   timeout=True;os.killpg(p.pid,signal.SIGTERM)
   try:code=p.wait(timeout=5)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);code=p.wait()
 report['phases'].append(dict(name=name,command=cmd,exit=code,timeout=timeout,log_sha256=sha(log)));save()
 if timeout or code not in (0,1):raise ValueError(f'{name}: exit {code}, timeout {timeout}')
 return code

def controls(t,kind,extended=False):
 bins=s/'reordered'
 args=['--base',bins/f'ccx-{t}-base','--reordered',*[bins/f'ccx-{t}-{v}' for v in ('seed','dom200','dom50','front16')]]
 if extended:
  seeds=s/'seeds'
  args.extend(seeds/f'ccx-{t}-seed{i}' for i in range(8))
 return args+['--jobs','2','--timeout','180']

def slice_reference(reference,deck,directory):
 directory.mkdir();pending=[f'{deck}.inp',f'{deck}.dat',f'{deck}.frd',f'{deck}.rin',f'{deck}.vwf'];seen=set()
 # These are self-contained sensitivity/rotor decks in this collection. Keep
 # general include/FILE inputs and the normal restart prerequisite if needed.
 sys.path.insert(0,str(s/'verify/issue029'));import check_ordering_null as c
 if deck in c.PREREQUISITES:pending.append(c.PREREQUISITES[deck][0]+'.inp')
 while pending:
  name=pending.pop()
  if name in seen:continue
  seen.add(name);source=reference/name
  if not source.is_file():continue
  destination=directory/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)
  if source.suffix=='.inp':
   text=source.read_text(errors='replace');pending.extend(n.strip().strip('"') for n in re.findall(r'(?:INPUT|FILE)\s*=\s*([^,\s]+)',text,re.I))

def load(path):return json.loads(path.read_text())
try:
 save()
 states={t:load(s/f'qualification-{t}.json') for t in ('2.21','master')}
 if not all(d['state']=='all_native_suites_completed' for d in states.values()):raise ValueError('native suites not completed')
 report['state']='assessing_complete_outputs';save()
 for kind in ('forecast-mt',):
  for t in ('2.21','master'):
   key=f'{kind}-{t}';entry=report['configs'][key]=dict(passed=False,state='assessing')
   native=states[t]['configs'][kind];actual=Path(native['output_directory']);reference=serial/f'_work/{t}/test-full-patched';prefix=s/('assessment-'+key)
   ordinary=Path(str(prefix)+'-ordinary');call(key+'-ordinary','assess_differences.py',[actual,reference,ordinary,*controls(t,kind)])
   od=load(ordinary/'report.json');entry['ordinary_report']=str(ordinary/'report.json');entry['ordinary_invalid']=od['invalid']
   numeric={Path(r['file']).stem for r in od['results'] if r['verdict']=='BLOCKS' and 'structure' not in r}
   resolved_numeric=set();entry['ordinary_fallbacks']={}
   for deck in sorted(numeric):
    sliced=s/f'slice-{key}-{deck}';slice_reference(reference,deck,sliced)
    out=s/f'fallback-{key}-{deck}';call(key+'-fallback-'+deck,'assess_differences.py',[actual,sliced,out,*controls(t,kind,True)])
    d=load(out/'report.json');entry['ordinary_fallbacks'][deck]=str(out/'report.json')
    if d['passed']:resolved_numeric.add(deck)
   modal=Path(str(prefix)+'-modal.json');call(key+'-modal','compare_modal.py',[actual,reference,modal],180)
   md=load(modal);entry['modal_report']=str(modal)
   cyclic=Path(str(prefix)+'-cyclic');call(key+'-cyclic','assess_cyclic.py',[actual,reference,cyclic,*controls(t,kind)])
   cd=load(cyclic/'report.json');entry['cyclic_report']=str(cyclic/'report.json')
   remaining=Path(str(prefix)+'-remaining');call(key+'-remaining','assess_remaining.py',[actual,reference,ordinary/'report.json',remaining,*controls(t,kind)])
   rd=load(remaining/'report.json');entry['remaining_report']=str(remaining/'report.json');unresolved=set(rd['unresolved']);entry['remaining_fallbacks']={}
   for name in sorted(unresolved):
    manifest=s/f'manifest-{key}-{name}.json';data=dict(od);data['results']=[r for r in od['results'] if r['file']==name];manifest.write_text(json.dumps(data))
    out=s/f'remaining-fallback-{key}-{name}';call(key+'-remaining-fallback-'+name,'assess_remaining.py',[actual,reference,manifest,out,*controls(t,kind,True)])
    d=load(out/'report.json');entry['remaining_fallbacks'][name]=str(out/'report.json')
    if d['passed']:unresolved.remove(name)
   mesh_files={r['file'] for r in od['results'] if r.get('structure_kind')=='mesh changed'}
   refined_ok=True;entry['refinement_report']=None
   if mesh_files:
    out=Path(str(prefix)+'-refinement');call(key+'-refinement','assess_refinement.py',[actual,reference,out,'--decks',*[Path(n).stem for n in sorted(mesh_files)],*controls(t,kind)])
    d=load(out/'report.json');entry['refinement_report']=str(out/'report.json');refined_ok=d['passed']
   generated=Path(str(prefix)+'-generated.json');call(key+'-generated','audit_generated.py',[actual,reference,generated],180)
   gd=load(generated);entry['generated_report']=str(generated)
   cyclic_groups={(f['file'],r['step'],r['mode']) for f in cd['files'] for r in f.get('components',[])}
   modal_unassessed={(f['file'],r['step'],r['mode']) for f in md['files'] for r in f.get('unassessed',[]) if 'step'in r and 'mode'in r}
   unresolved_modal=[f['file'] for f in md['files'] for r in f.get('unassessed',[]) if 'step'not in r or 'mode'not in r]
   unresolved_modal += [str(x) for x in sorted(modal_unassessed-cyclic_groups)]
   hard=[r for r in od['results'] if r['verdict']=='BLOCKS' and not(
    ('structure'not in r and Path(r['file']).stem in resolved_numeric) or
    (r.get('structure_kind')=='mesh changed' and refined_ok))]
   # Nonmodal FRD exclusions are all covered by remaining/refinement certificates;
   # modal exclusions need the explicit per-group union, never a file-level pass.
   entry.update(state='completed',remaining_unresolved=sorted(unresolved),ordinary_unresolved=hard,modal_unresolved=unresolved_modal,
     passed=bool(native['native_qualified']) and not od['invalid'] and not hard and cd['passed'] and
      not md['failed_checks'] and not md['file_errors'] and not unresolved_modal and not rd['invalid'] and
      not unresolved and refined_ok and gd['passed'],native_receipt_sha256=sha(s/f'qualification-{t}.json'))
   save();print(key,'passed',entry['passed'],'ordinary blockers',len(hard),'other unresolved',sorted(unresolved),'modal',unresolved_modal,flush=True)
 report.update(state='completed',full_mt_qualified=all(c['passed'] for c in report['configs'].values()))
except BaseException as error:
 report.update(state='failed',error=str(error));save();raise
save()
