#!/usr/bin/env python3
"""Compact the pinned r160 excavation crop and run bounded diagnostic cases.

Only labels change in the compacted model. The crop's artificial cut supports,
full-precision initial stresses, material and load path are retained. This is a
small diagnostic problem, not original-model equilibrium/capacity acceptance.
"""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT/'tests/data/issue020-r160.inp'
FIXTURE_SHA256 = 'a2c921f6c2a4ac8e9322d42fe17ab2cb6a364ed1c0eabfca10684c67ee1f9eb3'
ALLOWED = {'*NODE','*ELEMENT','*MATERIAL','*ELASTIC','*MOHRCOULOMB',
           '*MOHRCOULOMBHARDENING','*DENSITY','*SOLIDSECTION','*NSET','*ELSET',
           '*BOUNDARY','*AMPLITUDE','*INITIALCONDITIONS','*STEP','*STATIC',
           '*TEMPERATURE','*DLOAD','*CLOAD','*NODEPRINT','*ELPRINT',
           '*NODEFILE','*ELFILE','*ENDSTEP'}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def keyword(card):
    return re.sub(r'\s+', '', card.split(',')[0]).upper()


def options(card):
    return {k.strip().upper(): v.strip().upper() for part in card.split(',')[1:]
            if '=' in part for k,v in [part.split('=',1)]}


def blocks(text):
    result = []
    for line in text.splitlines():
        if line.lstrip().startswith('*') and not line.lstrip().startswith('**'):
            result.append((line, []))
        else:
            if not result: result.append(('', []))
            result[-1][1].append(line)
    return result


def data(rows):
    return [row for row in rows if row.strip() and not row.lstrip().startswith('**')]


def compact(text):
    parsed = blocks(text); nodes, elements, nsets, esets = {}, {}, set(), set()
    for card, rows in parsed:
        if not card: continue
        key = keyword(card); opt = options(card)
        if key not in ALLOWED or any(s.strip().upper()=='GENERATE' for s in card.split(',')):
            raise ValueError(f'unsupported card for compact crop: {card}')
        if key in ('*NODE','*NSET') and 'NSET' in opt: nsets.add(opt['NSET'])
        if key in ('*ELEMENT','*ELSET') and 'ELSET' in opt: esets.add(opt['ELSET'])
        if key == '*NODE':
            for row in data(rows):
                fields = [s.strip() for s in row.split(',')]
                label = int(fields[0])
                if label <= 0 or label in nodes or len(fields) not in (3,4):
                    raise ValueError('invalid/duplicate node')
                if not all(Decimal(s.replace('D','E')).is_finite() for s in fields[1:]):
                    raise ValueError('nonfinite coordinates')
                nodes[label] = fields[1:]
        elif key == '*ELEMENT':
            if opt.get('TYPE') != 'CPE8': raise ValueError('only full CPE8 supported')
            for row in data(rows):
                fields = list(map(int, row.split(','))); label = fields[0]
                if label <= 0 or label in elements or len(fields) != 9:
                    raise ValueError('invalid/duplicate CPE8 element')
                elements[label] = fields[1:]
    if not nodes or not elements or any(n not in nodes for c in elements.values() for n in c):
        raise ValueError('missing mesh nodes/elements')
    nm = {old: new for new,old in enumerate(sorted(nodes),1)}
    em = {old: new for new,old in enumerate(sorted(elements),1)}
    stress_points = set(); output = []

    def reference(value, mapping, sets):
        token = value.strip()
        if token.isdigit():
            if int(token) not in mapping: raise ValueError('undefined numeric reference')
            return str(mapping[int(token)])
        if token.upper() not in sets: raise ValueError('undefined named set')
        return token

    for card, rows in parsed:
        if card: output.append(card)
        key = keyword(card); opt = options(card)
        for row in rows:
            if not row.strip() or row.lstrip().startswith('**'):
                output.append(row); continue
            fields = [s.strip() for s in row.split(',')]
            if key == '*NODE': fields[0] = reference(fields[0], nm, set())
            elif key == '*ELEMENT':
                fields[0] = reference(fields[0], em, set())
                fields[1:] = [reference(s, nm, set()) for s in fields[1:]]
            elif key in ('*NSET','*ELSET'):
                mapping = nm if key == '*NSET' else em
                fields = [reference(s, mapping, set()) for s in fields if s]
            elif key in ('*BOUNDARY','*CLOAD','*TEMPERATURE'):
                fields[0] = reference(fields[0], nm, nsets)
            elif key == '*DLOAD': fields[0] = reference(fields[0], em, esets)
            elif key == '*INITIALCONDITIONS':
                if opt.get('TYPE') == 'STRESS':
                    point = (int(fields[0]), int(fields[1]))
                    if len(fields) != 8 or point in stress_points or not 1 <= point[1] <= 27:
                        raise ValueError('invalid/duplicate initial stress point')
                    if not all(Decimal(s.replace('D','E')).is_finite() for s in fields[2:]):
                        raise ValueError('nonfinite initial stress')
                    stress_points.add(point); fields[0] = reference(fields[0], em, set())
                elif opt.get('TYPE') == 'TEMPERATURE': fields[0] = reference(fields[0], nm, nsets)
                else: raise ValueError('unsupported initial-condition type')
            output.append(', '.join(fields) if key in ('*NODE','*ELEMENT','*NSET','*ELSET',
                          '*BOUNDARY','*CLOAD','*DLOAD','*TEMPERATURE','*INITIALCONDITIONS') else row)
    if stress_points != {(e, ip) for e in elements for ip in range(1,28)}:
        raise ValueError('complete 27-point initial stress required for every CPE8')
    result = '\n'.join(output)+'\n'
    manifest = dict(source_sha256=digest(text), compact_sha256=digest(result), nodes=len(nodes),
                    elements=len(elements), integration_points=27*len(elements),
                    original_max_node=max(nodes), original_max_element=max(elements),
                    node_labels_old_to_new=nm, element_labels_old_to_new=em,
                    change='Dense positive labels only; numeric payloads retained without float reformatting.',
                    full_original_model_accepted=False)
    return result, manifest


def profile(text, procedure='newton', hold=False, budget=200):
    if procedure not in ('newton','relaxation') or budget <= 0:
        raise ValueError('invalid procedure/budget')
    parsed = blocks(text)
    if sum(keyword(c)=='*STEP' for c,_ in parsed) != 1 or sum(keyword(c)=='*STATIC' for c,_ in parsed) != 1:
        raise ValueError('one fresh STATIC step required')
    changed_amplitudes = set(); output = []
    for card, rows in parsed:
        key = keyword(card)
        if key == '*STATIC':
            if re.sub(r'\s+', '', card).upper() != '*STATIC':
                raise ValueError('source must use ordinary STATIC before profiling')
            values = data(rows)
            if len(values) != 1: raise ValueError('one explicit STATIC data row required')
            fields = [s.strip() for s in values[0].split(',')]
            if len(fields) != 4: raise ValueError('four STATIC time parameters required')
            card = '*STATIC' if procedure == 'newton' else f'*STATIC,RELAXATION,RATIO=1e-5,STEPS={budget}'
            if hold: fields = [fields[0], fields[0], fields[2], fields[0]]
            rows = [', '.join(fields)]
            if procedure == 'relaxation':
                # One cutback is enough to test the failed-attempt transition.
                # Avoid replaying six expensive attempts in a diagnostic case.
                rows += ['*CONTROLS,PARAMETERS=TIME INCREMENTATION','4,8,9,16,10,4,0,1','']
        elif key == '*AMPLITUDE' and hold:
            name = options(card).get('NAME')
            if name not in ('UPR','DOWNR'): raise ValueError('unexpected crop amplitude')
            values = data(rows)
            if len(values) != 1: raise ValueError('expected two-point crop amplitude')
            fields = [s.strip() for s in values[0].split(',')]
            if len(fields) != 4: raise ValueError('expected two-point crop amplitude')
            fields[3] = fields[1]; rows = [', '.join(fields)]; changed_amplitudes.add(name)
        if key == '*NODEPRINT':
            continue  # Complete fields requested below, for the existing Nall/Eall sets.
        if key == '*ENDSTEP':
            output += ['*NODE PRINT,NSET=Nall','U','*EL PRINT,ELSET=Eall','S,PEEQ',
                       '*NODE FILE','U','*EL FILE','S,PEEQ']
        if card: output.append(card)
        output += rows
    if hold and changed_amplitudes != {'UPR','DOWNR'}:
        raise ValueError('both load amplitudes must be held')
    return '\n'.join(output)+'\n'


def build(output):
    text = FIXTURE.read_text()
    if digest(text) != FIXTURE_SHA256: raise ValueError('pinned r160 fixture changed')
    dense, manifest = compact(text)
    if (manifest['nodes'], manifest['elements']) != (623,180):
        raise ValueError('pinned r160 crop topology changed')
    output.mkdir(parents=True, exist_ok=False)
    (output/'compact.inp').write_text(dense)
    for hold in (False,True):
        kind = 'hold' if hold else 'ramp'
        (output/f'newton-{kind}.inp').write_text(profile(dense, hold=hold))
        for budget in (20,200,2000):
            (output/f'relaxation-{kind}-{budget}.inp').write_text(profile(dense,'relaxation',hold,budget))
    manifest['profiles'] = {p.name:digest(p.read_text()) for p in sorted(output.glob('*.inp'))}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,help='new output directory for generated inputs')
    args = parser.parse_args(); result = build(args.output)
    print(f"Built {result['elements']} elements, {result['nodes']} dense nodes and {result['integration_points']} material points")
