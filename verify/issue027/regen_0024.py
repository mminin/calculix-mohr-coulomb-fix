#!/usr/bin/env python3
"""Regenerate both 0024 patches and verify default/forecast application matrices.

Uses a new private directory, verifies the committed old generator against the
old patch, preserves its author/date/message, and replaces both patches only
after all four full-series source checks succeed.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('patch_series', ROOT/'scripts/patch_series.py')
series = importlib.util.module_from_spec(spec)
spec.loader.exec_module(series)
GIT = ['git', '-c', 'user.name=regen', '-c', 'user.email=regen@localhost', '-c', 'commit.gpgsign=false']
NOTE = '''Revised 2026-12-14 (issue 027): bound relaxation masses by the native
Mohr-Coulomb elastic unloading stiffness as well as the current tangent.
Use scratch stiffness/load arrays, refresh at each increment attempt, and
allow zero current plastic stiffness when the elastic bound is positive.'''


def run(command, cwd=None, data=None):
    return subprocess.run(command, cwd=cwd, input=data, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=True).stdout.decode()


def patch(directory, path):
    output = run(['patch', '-p1', '-F0', '--batch', '--no-backup-if-mismatch', '-d', str(directory)],
                 data=path.read_bytes())
    print(output, end='', flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision', nargs='?', default='HEAD')
    parser.add_argument('--cache-root', type=Path, default=ROOT/'_work')
    args = parser.parse_args()
    parent = ROOT/'_work/issue027'
    parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='regenerate-', dir=parent))
    old_generator = work/'old-generator'
    old_generator.mkdir()
    revision = run(GIT+['rev-parse', args.revision], ROOT).strip()
    for name in ('apply_relax.py', 'relaxation.c', 'relaxation.h'):
        content = subprocess.check_output(GIT+['show', f'{revision}:relax/stage2/{name}'], cwd=ROOT)
        (old_generator/name).write_bytes(content)
    report = dict(old_generator_revision=revision, work=str(work), targets={})
    generated, headers = {}, []
    for target in ('2.21', 'master'):
        directory = work/target
        directory.mkdir()
        base = directory/'base'
        cache = args.cache_root.resolve()/target/'upstream'
        shutil.copytree(cache, base, ignore=shutil.ignore_patterns('.git'))
        run(GIT+['init', '-q'], base)
        run(GIT+['add', '-A'], base)
        run(GIT+['commit', '-q', '-m', 'upstream'], base)
        for path in series.select(ROOT, target):
            if int(path.name[:4]) < 24:
                patch(base, path)
        run(GIT+['add', '-A'], base)
        run(GIT+['commit', '-q', '-m', 'through 0023, default'], base)
        original = next((ROOT/'patches'/target).glob('0024-*.patch'))
        old, committed, new = (directory/name for name in ('old-generator', 'committed-patch', 'new'))
        for destination in (old, committed, new):
            shutil.copytree(base, destination)
        run([sys.executable, str(old_generator/'apply_relax.py'), str(old/'src'), str(old_generator)])
        run(GIT+['am', '-q', str(original)], committed)
        run(['diff', '-r', '-q', str(old/'src'), str(committed/'src')])
        print(target, 'old generator reproduces committed patch source', flush=True)
        run([sys.executable, str(ROOT/'relax/stage2/apply_relax.py'), str(new/'src'), str(ROOT/'relax/stage2')])
        author = run(GIT+['log', '-1', '--format=%an <%ae>'], committed).strip()
        date = run(GIT+['log', '-1', '--format=%aD'], committed).strip()
        message = run(GIT+['log', '-1', '--format=%B'], committed).strip()
        if NOTE not in message:
            marker = message.find('Co-Authored-By:')
            message = (message[:marker].rstrip()+'\n\n'+NOTE+'\n\n'+message[marker:] if marker >= 0
                       else message+'\n\n'+NOTE)
        headers.append((author, date, message))
        body = directory/'message.txt'
        body.write_text(message+'\n')
        run(GIT+['add', '-A'], new)
        run(GIT+['commit', '-q', '--author='+author, '--date='+date, '-F', str(body)], new)
        output = directory/'0024.patch'
        output.write_bytes(subprocess.check_output(GIT+['format-patch', '-1', '--stdout'], cwd=new))
        applications = []
        for forecast in (False, True):
            for mt in (False, True):
                label = ('forecast' if forecast else 'default')+('-mt' if mt else '')
                check = directory/label
                shutil.copytree(cache, check, ignore=shutil.ignore_patterns('.git'))
                offsets = []
                for path in series.select(ROOT, target, forecast=forecast, mt=mt):
                    actual = output if int(path.name[:4]) == 24 else path
                    text = patch(check, actual)
                    offsets += [line for line in text.splitlines() if 'offset' in line.lower()]
                applications.append(dict(forecast=forecast, mt=mt, passed=True, offsets=offsets))
        generated[original] = output
        report['targets'][target] = dict(old_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                                         new_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                                         old_generator_matches=True, applications=applications)
    if headers[0] != headers[1]:
        raise ValueError('target patch author/date/messages differ')
    for destination, source in generated.items():
        shutil.copyfile(source, destination)
    (work/'regeneration.json').write_text(json.dumps(report, indent=2)+'\n')
    print(work/'regeneration.json', flush=True)


if __name__ == '__main__':
    main()
