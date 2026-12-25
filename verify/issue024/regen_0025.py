#!/usr/bin/env python3
"""Regenerate 0025 from its pinned original plus the reviewed return-root delta.

All work happens in new scratch trees. Validate every full build configuration
with no patch fuzz before replacing either distributed patch. Original metadata
and every other file section are retained. Source caches are never edited.
"""
import argparse
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parents[2]
BASE='8afac91'
NAME='0025-add-abaqus-mohr-coulomb-flow-potential.patch'
spec=importlib.util.spec_from_file_location('patch_series',ROOT/'scripts/patch_series.py')
series=importlib.util.module_from_spec(spec);spec.loader.exec_module(series)


def sha(data):return hashlib.sha256(data).hexdigest()


def apply(tree,data):
    result=subprocess.run(['patch','--batch','--forward','-F','0','-p1'],input=data,cwd=tree,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if result.returncode:raise ValueError(result.stdout.decode(errors='replace'))


def digest(tree):
    return {str(p.relative_to(tree)):sha(p.read_bytes()) for p in sorted(tree.rglob('*')) if p.is_file() and '.git' not in p.relative_to(tree).parts}


def replace_material_section(original,before,after):
    text=original.decode();match=re.search(r'^diff --git a/src/mohrcoulomb\.f b/src/mohrcoulomb\.f\n',text,re.M)
    if not match:raise ValueError('missing material patch section')
    end=re.search(r'^diff --git |^-- $',text[match.end():],re.M)
    if not end:raise ValueError('missing next section/footer')
    stop=match.end()+end.start()
    delta=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),'a/src/mohrcoulomb.f','b/src/mohrcoulomb.f',n=3))
    return (text[:match.start()]+'diff --git a/src/mohrcoulomb.f b/src/mohrcoulomb.f\n'+delta+text[stop:]).encode()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('cache',type=Path,help='directory containing TARGET/upstream source caches');parser.add_argument('--check',action='store_true');args=parser.parse_args()
    work=Path(tempfile.mkdtemp(prefix='regenerate-0025-',dir=ROOT/'_work'));delta=(Path(__file__).with_name('return_roots.diff')).read_bytes();report=dict(baseline=BASE,delta_sha256=sha(delta),work=str(work),targets={},passed=False)
    patches={};started={};cache_before={}
    try:
        for target in ('2.21','master'):
            upstream=(args.cache/target/'upstream').resolve();cache_before[target]=digest(upstream)
            original=subprocess.check_output(['git','show',f'{BASE}:patches/{target}/{NAME}'],cwd=ROOT)
            distributed=ROOT/'patches'/target/NAME;started[target]=distributed.read_bytes()
            prefix=work/target/'through-0024';shutil.copytree(upstream,prefix,ignore=shutil.ignore_patterns('.git'))
            for patch in series.select(ROOT,target):
                if int(patch.name[:4])>=25:break
                apply(prefix,patch.read_bytes())
            before=(prefix/'src/mohrcoulomb.f').read_text();apply(prefix,original);old=(prefix/'src/mohrcoulomb.f').read_text();apply(prefix,delta);corrected=(prefix/'src/mohrcoulomb.f').read_text()
            anchor='      subroutine llt_mcmw('
            if old[:old.index(anchor)]!=corrected[:corrected.index(anchor)]:raise ValueError('non-Abaqus material prefix changed')
            candidate=replace_material_section(original,before,corrected);patches[target]=candidate
            record=dict(original_patch_sha256=sha(original),new_patch_sha256=sha(candidate),unchanged_material_prefix_sha256=sha(old[:old.index(anchor)].encode()),configurations={});report['targets'][target]=record
            for label,forecast,mt in [('default',False,False),('forecast',True,False),('mt',False,True),('forecast-mt',True,True)]:
                trees=[]
                for variant,replacement in [('old',original),('new',candidate)]:
                    tree=work/target/label/variant;shutil.copytree(upstream,tree,ignore=shutil.ignore_patterns('.git'))
                    for patch in series.select(ROOT,target,forecast=forecast,mt=mt):apply(tree,replacement if patch.name==NAME else patch.read_bytes())
                    trees.append(digest(tree/'src'))
                if trees[0].keys()!=trees[1].keys():raise ValueError('source file set changed')
                changed=[name for name in trees[0] if trees[0][name]!=trees[1][name]]
                if changed!=['mohrcoulomb.f']:raise ValueError(f'unexpected changed files: {changed}')
                record['configurations'][label]=dict(passed=True,changed_source_files=changed,material_source_sha256=trees[1]['mohrcoulomb.f'])
            if digest(upstream)!=cache_before[target]:raise ValueError('source cache changed')
        if not args.check:
            for target in ('2.21','master'):
                path=ROOT/'patches'/target/NAME
                if path.read_bytes()!=started[target]:raise ValueError('distributed patch changed during regeneration')
            for target in ('2.21','master'):
                path=ROOT/'patches'/target/NAME;temporary=path.with_suffix('.patch.tmp');temporary.write_bytes(patches[target]);temporary.replace(path)
        report.update(passed=True,distributed_patches_updated=not args.check)
    finally:
        (work/'qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(work/'qualification.json')


if __name__=='__main__':main()
