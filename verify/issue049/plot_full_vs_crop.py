"""Plot ended native full-A/cropped-A runs, including matched-load cavity fields.

No solver run. Raw force maxima come from native logs, not model-dependent
percentages in .cvg. Field panels use the same original nodes/elements at one
printed load; missing data fail instead of being interpolated or filled with 0.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from crop_sensitivity import mesh, region

COLORS = ['#2166ac', '#d6601b']
CORE = [-450, 450, -400, 1]
ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def read_history(run, log):
    sta = []
    for line in (run/'job.sta').read_text().splitlines():
        f = line.split()
        if len(f) >= 7 and f[0] == '2' and f[1].isdigit():
            sta.append(dict(increment=int(f[1]), attempt=int(f[2].rstrip('U')),
                            failed=f[2].endswith('U'), iterations=int(f[3]),
                            release=float(f[5]), increment_size=float(f[6])))
    rows = []; inc = att = iteration = 0; total = 0.; qam = None
    for line in log.read_text().splitlines():
        match = re.match(r'\s*increment (\d+) attempt (\d+)', line)
        if match: inc, att = map(int, match.groups())
        match = re.match(r'\s*actual total time=\s*([\d.eE+\-]+)', line)
        if match: total = float(match[1])
        match = re.match(r'\s*iteration (\d+)\s*$', line)
        if match: iteration = int(match[1])
        match = re.match(r'\s*time avg\. forc=\s*([\d.eE+\-]+)', line)
        if match: qam = float(match[1])
        match = re.match(r'\s*largest residual force=\s*([\d.eE+\-]+) in node (\d+) and dof (\d+)', line)
        if match and total > 1.00000001:
            rows.append(dict(increment=inc, attempt=att, iteration=iteration,
                             force_N=abs(float(match[1])), node=int(match[2]),
                             dof=int(match[3]), qam_N=qam))
    keys = [(int(f[1]), int(f[2]), int(f[3])) for line in (run/'job.cvg').read_text().splitlines()
            if len(f := line.split()) >= 7 and f[0] == '2' and f[1].isdigit()]
    if [(r['increment'], r['attempt'], r['iteration']) for r in rows] != keys:
        raise ValueError('native log and CVG iteration keys differ')
    return sta, rows


def read_displacements(path, time, ids):
    values = {}; frame_time = None; active = False; found = False
    with path.open() as stream:
        for line in stream:
            if line.startswith('  100CL'):
                frame_time = float(line.split()[2])
            elif line.startswith(' -4'):
                active = line.startswith(' -4  DISP') and abs(frame_time-time) < 1e-9
            elif active and line.startswith(' -1'):
                node = int(line[3:13])
                if node in ids:
                    if node in values: raise ValueError('duplicate displacement node')
                    values[node] = [float(line[13:25]), float(line[25:37])]
            elif active and line.startswith(' -3'):
                found = True; break
    if not found or values.keys() != set(ids):
        raise ValueError('missing matched-time displacement frame or nodes')
    return values


def read_gp(path, time, ids):
    ids = sorted(ids); position = {e: i for i, e in enumerate(ids)}
    result = {}; mode = None; array = None; seen = set()

    def finish():
        if array is not None:
            if len(seen) != len(ids)*27 or not np.isfinite(array).all():
                raise ValueError('incomplete matched-load integration-point field')
            result[mode] = array

    with path.open() as stream:
        for line in stream:
            f = line.split(); text = line.strip()
            if text.startswith('stresses') or text.startswith('equivalent plastic strain'):
                finish(); array = None; seen = set()
                mode = 'S' if text.startswith('stresses') else 'PEEQ'
                if len(result) == 2: break
                if abs(float(f[-1])-time) < 1e-9:
                    array = np.full((len(ids), 27, 6 if mode == 'S' else 1), np.nan)
            elif array is not None and f and f[0].isdigit() and len(f) == (8 if mode == 'S' else 3):
                el, gp = int(f[0]), int(f[1])
                if el in position:
                    if not 1 <= gp <= 27 or (el, gp) in seen: raise ValueError('invalid or duplicate point')
                    seen.add((el, gp)); array[position[el], gp-1] = list(map(float, f[2:]))
        else:
            finish()
    if set(result) != {'S', 'PEEQ'}: raise ValueError('missing matched-load stress or PEEQ')
    return result


def polygons(nodes, elements, ids=None):
    return np.array([[nodes[elements[e][i]] for i in ORDER] for e in (sorted(elements) if ids is None else ids)])


def base_mesh(ax, poly, bounds, color='#edf0f2', edges='#b8c0c7'):
    from matplotlib.collections import PolyCollection
    ax.add_collection(PolyCollection(poly, facecolor=color, edgecolor=edges, linewidth=.25))
    ax.set(xlim=bounds[:2], ylim=bounds[2:], xlabel='x (m)', ylabel='y (m)')
    ax.set_aspect('equal'); ax.grid(alpha=.12); ax.set_axisbelow(True)


def save(fig, out, name):
    import matplotlib.pyplot as plt
    for ext in ('png', 'pdf'):
        fig.savefig(out/(name+'.'+ext), dpi=190, facecolor='white')
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.patches import Rectangle
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full', type=Path, default=Path('_work/fix0031/caseA'))
    p.add_argument('--crop', type=Path, default=Path('_work/issue049-moderate-full-20261223'))
    p.add_argument('--output', type=Path, default=Path('issues/evidence/049-full-vs-crop'))
    p.add_argument('--release', type=float, default=.415)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    runs = [a.full, a.crop]; labels = ['Full A', 'Cropped A']
    meshes = [mesh(r/'job.inp') for r in runs]
    polys = [polygons(*m) for m in meshes]
    histories = [read_history(r, r/('ccx.log' if i == 0 else 'native.log')) for i, r in enumerate(runs)]
    full_nodes, full_els = meshes[0]
    kept, _, cut = region(full_nodes, full_els, [-4000, 4000, -3000, 1])
    if set(meshes[1][1]) != kept: raise ValueError('unexpected cropped region')
    core_ids = sorted(region(full_nodes, full_els, CORE)[0]); core_nodes = {n for e in core_ids for n in full_els[e]}
    report = dict(date='2026-12-23', release=a.release, core_bounds=CORE, core_elements=len(core_ids),
                  limits='Full uses 4 assembly/1 equation-solver thread; crop uses 8/8. These are not controlled precision or mesh-only comparisons. Matching field panels use only the same printed release, original nodes and Gauss points; no interpolation in load.', runs=[])
    for i, (run, (nodes, els), (sta, rows)) in enumerate(zip(runs, meshes, histories)):
        if any(r['node'] not in nodes for r in rows): raise ValueError('unknown residual node')
        significant = [r for r in rows if r['force_N'] > 1.]
        in_core = lambda r: CORE[0] <= nodes[r['node']][0] <= CORE[1] and CORE[2] <= nodes[r['node']][1] <= CORE[3]
        report['runs'].append(dict(name=labels[i], path=str(run), elements=len(els),
            native_residual_records=len(rows), residual_maxima_above_1N=len(significant),
            completed_attempt_iterations=sum(r['iterations'] for r in sta),
            unfinished_iteration_records=len(rows)-sum(r['iterations'] for r in sta),
            above_1N_in_core=sum(in_core(r) for r in significant),
            max_recorded_residual_outside_core_N=max([r['force_N'] for r in rows if not in_core(r)], default=0.),
            max_recorded_residual_N=max(r['force_N'] for r in rows),
            input_sha256=hashlib.sha256((run/'job.inp').read_bytes()).hexdigest(),
            last_accepted_release=sta[-1]['release'], failed_attempts=sum(r['failed'] for r in sta)))

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout='constrained')
    bounds = [-8400, 8400, -8700, 350]
    for i, ax in enumerate(axes[0]):
        base_mesh(ax, polys[i], bounds)
        ax.add_patch(Rectangle((-4000, -3000), 8000, 3000, fill=False, ec=COLORS[1], lw=1.5, ls='--'))
        ax.add_patch(Rectangle((CORE[0], CORE[2]), CORE[1]-CORE[0], -CORE[2], fill=False, ec='#b2182b', lw=1.3))
        if i:
            xy = np.array([full_nodes[n] for n in cut]); ax.scatter(*xy.T, s=6, color=COLORS[1], zorder=4)
        ax.set_title(f'{labels[i]}: {len(meshes[i][1]):,} CPE8 elements')
        ax.text(.02, .03, 'Sides: ux=0; bottom: ux=uy=0' if i == 0 else 'New cut boundary: ux=uy=0 (149 nodes)', transform=ax.transAxes, fontsize=9)
    for i, (sta, rows) in enumerate(histories):
        work = np.cumsum([0]+[r['iterations'] for r in sta]); release = np.r_[0., [r['release'] for r in sta]]
        axes[1, 0].step(work, release, where='post', color=COLORS[i], lw=2, label=labels[i])
        fail = np.array([r['failed'] for r in sta]); axes[1, 0].scatter(work[1:][fail], release[1:][fail], marker='x', s=32, color=COLORS[i], zorder=5)
        if len(rows) > work[-1]: axes[1, 0].plot([work[-1], len(rows)], [release[-1]]*2, ':', color=COLORS[i])
        axes[1, 1].semilogy(np.arange(1, len(rows)+1), [max(r['force_N'], 1e-7) for r in rows], color=COLORS[i], lw=.9, alpha=.85, label=labels[i])
    axes[1, 0].axhline(.5290625, color=COLORS[0], alpha=.35, ls='--')
    axes[1, 0].set(xlabel='Cumulative Newton iterations in release step', ylabel='Accepted release fraction', ylim=(-.02, 1.06), title='Full: 30-minute timeout; crop: full release in 9m 21s')
    axes[1, 0].text(.04, .91, '× Failed attempt; dotted tail = unfinished attempt', transform=axes[1, 0].transAxes, fontsize=9)
    axes[1, 1].set(xlabel='Newton iteration in release step', ylabel='Largest nodal force imbalance (N)', title='Raw force residual, not % of a model-wide average')
    for ax in axes[1]: ax.grid(alpha=.2); ax.legend(loc='lower right')
    fig.suptitle('Case A: full domain versus a crop with clamped cut edges', fontsize=16)
    fig.supxlabel('Same material and retained loads. Thread counts differ: full assembly/solver 4/1, crop 8/8. No mesh-only or rounding-error cause is isolated.', fontsize=9)
    save(fig, a.output, 'overview')

    data = [read_gp(r/'job.dat', 1+a.release, core_ids) for r in runs]
    disp = [read_displacements(r/'job.frd', 1+a.release, core_nodes) for r in runs]
    face_u = [np.array([np.mean([u[n][1] for n in full_els[e]]) for e in core_ids])*1000 for u in disp]
    values = [face_u, [d['S'][:, :, 1].mean(axis=1)/1e6 for d in data], [d['PEEQ'][:, :, 0].max(axis=1) for d in data]]
    titles = ['Mean nodal uy (mm)', 'Mean GP σyy (MPa)', 'Maximum GP PEEQ']
    poly = polygons(full_nodes, full_els, core_ids)
    fig, axes = plt.subplots(3, 3, figsize=(15, 10.5), layout='constrained')
    for row, (pair, title) in enumerate(zip(values, titles)):
        lo, hi = min(v.min() for v in pair), max(v.max() for v in pair)
        diff = pair[1]-pair[0]; lim = max(np.max(abs(diff)), 1e-30)
        for col, array in enumerate([*pair, diff]):
            ax = axes[row, col]
            im = PolyCollection(poly, array=array, cmap='RdBu_r' if col == 2 else 'viridis', norm=Normalize(-lim, lim) if col == 2 else Normalize(lo, hi), edgecolors='none', rasterized=True)
            ax.add_collection(im); ax.set(xlim=CORE[:2], ylim=[CORE[2], 5], xlabel='x (m)', ylabel='y (m)'); ax.set_aspect('equal')
            ax.set_title(f'{labels[col] if col < 2 else "Crop − full"}\n{title}', fontsize=10)
            fig.colorbar(im, ax=ax, shrink=.78, pad=.015)
    fig.suptitle(f'Cavity fields at the SAME accepted release λ = {a.release:.3f}', fontsize=16)
    fig.supxlabel('Original shared mesh, undeformed coordinates. uy: mean of 8 nodal values; σyy: mean of 27 GP values; PEEQ: max of 27 GP values.\nFull/crop share each row’s color scale; difference columns have their own signed scales. No comparison beyond the common printed load.\nThread counts also differ: full assembly/solver 4/1, crop 8/8. Field differences do not isolate a mesh-only or precision effect.', fontsize=9)
    save(fig, a.output, 'matched-fields')
    u0 = np.array([disp[0][n] for n in sorted(core_nodes)]); u1 = np.array([disp[1][n] for n in sorted(core_nodes)])
    report['matched_fields'] = dict(nodes=len(core_nodes), gauss_points=len(core_ids)*27,
        displacement_difference_inf_m=float(np.max(abs(u1-u0))),
        stress_difference_inf_Pa=float(np.max(abs(data[1]['S']-data[0]['S']))),
        peeq_difference_inf=float(np.max(abs(data[1]['PEEQ']-data[0]['PEEQ']))))

    vmax = max(r['force_N'] for _, rows in histories for r in rows); norm = LogNorm(1e-6, vmax)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout='constrained')
    for col, ((nodes, els), (_, rows)) in enumerate(zip(meshes, histories)):
        groups = defaultdict(list)
        for r in rows: groups[r['node']].append(r['force_N'])
        ids = sorted(groups); xy = np.array([nodes[n] for n in ids]); peaks = [max(groups[n]) for n in ids]
        sizes = [10+6*np.log2(1+len(groups[n])) for n in ids]
        for row in range(2):
            ax = axes[row, col]; base_mesh(ax, polys[col], bounds if row == 0 else [*CORE[:2], CORE[2], 5])
            scatter = ax.scatter(*xy.T, c=peaks, s=sizes, cmap='plasma', norm=norm, alpha=.85, edgecolors='white', linewidth=.3, zorder=3)
            if row == 0: ax.add_patch(Rectangle((CORE[0], CORE[2]), CORE[1]-CORE[0], -CORE[2], fill=False, ec='#b2182b', lw=1.2))
            stats = report['runs'][col]
            ax.set_title(f'{labels[col]} — '+('whole domain' if row == 0 else f'cavity zoom: {stats["above_1N_in_core"]}/{stats["residual_maxima_above_1N"]} maxima >1 N inside core'))
    fig.colorbar(scatter, ax=list(axes.flat), shrink=.8, label='Peak recorded residual at each highlighted node (N)')
    fig.suptitle('Where the largest nodal residual occurs during Newton iterations', fontsize=16)
    fig.supxlabel('Global maximum at each Newton iteration, including rejected trials. Size: iteration count at that node; color: its largest force.\nOnly global maxima are logged: smaller residuals elsewhere are not mapped. This does not locate the origin of roundoff or exclude far-field conditioning.\nThread counts: full assembly/solver 4/1, crop 8/8. These runs alone cannot isolate a mesh-only or precision cause.', fontsize=9)
    save(fig, a.output, 'residual-locations')
    report['input_hashes'] = {str(r/f): hashlib.sha256((r/f).read_bytes()).hexdigest() for r in runs for f in ['job.inp','job.sta','job.cvg','job.dat','job.frd']}
    report['input_hashes'].update({str(r/f): hashlib.sha256((r/f).read_bytes()).hexdigest()
                                   for r, f in [(a.full, 'ccx.log'), (a.crop, 'native.log')]})
    (a.output/'measurements.json').write_text(json.dumps(report, indent=1)+'\n')
    print(json.dumps({k:report[k] for k in ['runs','matched_fields']}, indent=1))


if __name__ == '__main__':
    main()
