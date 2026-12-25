"""Independent nodal/gravity forces for the held, small-strain CPE8 crop.

Only constant amplitudes, one density, EALL gravity and homogeneous fixed
supports are supported. Native residuals and element force routines are unused.
"""
import numpy as np

from small_reproducer import blocks, data, keyword, options
from excavation_work import shape


def gravity_forces(equations, volume, density, acceleration, n):
    equations = np.asarray(equations)
    volume = np.asarray(volume)
    acceleration = np.asarray(acceleration)
    if (equations.ndim != 2 or equations.shape[1] != 16
            or equations.dtype.kind not in 'iu'
            or volume.shape != (len(equations), 27)
            or acceleration.shape != (2,) or not np.isfinite(acceleration).all()
            or not np.isfinite(volume).all() or np.any(volume <= 0)
            or not np.isfinite(density) or density <= 0
            or np.any(equations < -1) or np.any(equations >= n)):
        raise ValueError('invalid plane gravity geometry, density or equations')
    points = (-np.sqrt(3/5), 0., np.sqrt(3/5))
    values = np.array([shape(x, y)[0] for _ in points for y in points for x in points])
    mass = density*np.einsum('ga,eg->ea', values, volume)
    local = (mass[:, :, None]*acceleration).reshape(equations.shape)
    active = equations >= 0
    force = np.zeros(n)
    np.add.at(force, equations[active], local[active])
    return force


def assemble(text, operator):
    parsed = blocks(text)
    nodes, sets, amplitudes, densities = {}, {}, {}, []
    for card, rows in parsed:
        key, opts, values = keyword(card), options(card), data(rows)
        if key in ('*DSLOAD', '*TRANSFORM', '*EQUATION', '*MPC'):
            raise ValueError('unsupported load or input coordinate/constraint transformation')
        if key == '*NODE':
            for row in values:
                f = row.split(','); label = int(f[0]); xyz = list(map(float, f[1:]))
                if (label in nodes or len(xyz) not in (2, 3)
                        or len(xyz) == 3 and xyz[2] != 0 or not np.isfinite(xyz).all()):
                    raise ValueError('expected unique original XY nodes')
                nodes[label] = tuple(xyz[:2])
            if 'NSET' in opts:
                sets[opts['NSET']] = set(nodes)
        elif key == '*NSET':
            if set(opts) != {'NSET'}:
                raise ValueError('only explicit node sets supported')
            labels = {int(x) for row in values for x in row.split(',') if x.strip()}
            if opts['NSET'] in sets:
                raise ValueError('repeated node set')
            sets[opts['NSET']] = labels
        elif key == '*DENSITY':
            if len(values) != 1 or len(values[0].split(',')) != 1:
                raise ValueError('one constant density required')
            densities.append(float(values[0]))
        elif key == '*AMPLITUDE':
            f = [float(x) for row in values for x in row.split(',') if x.strip()]
            if (set(opts) != {'NAME'} or len(f) != 4 or not np.isfinite(f).all()
                    or f[0] != 0 or f[2] <= 0 or f[1] != f[3]
                    or opts['NAME'] in amplitudes):
                raise ValueError('unique constant two-point amplitudes required')
            amplitudes[opts['NAME']] = f[1]
    if len(densities) != 1 or not np.isfinite(densities[0]) or densities[0] <= 0:
        raise ValueError('one positive finite density required')
    snapshot, meta = operator.snapshot, operator.snapshot.meta
    co = snapshot.read('co', (meta['nk'], 3))
    dofs = snapshot.read('nactdof', (meta['nk'], meta['mt']), snapshot.integer)
    roots = {}
    for node, axis in zip(*np.where(dofs[:, 1:3] > 0)):
        key = (*co[node, :2], axis+1)
        if key in roots:
            raise ValueError('ambiguous native plane coordinate/equation mapping')
        roots[key] = int(dofs[node, axis+1]-1)
    if len(roots) != operator.n or len(set(roots.values())) != operator.n:
        raise ValueError('incomplete free-equation mapping')
    if any(label <= 0 or label > len(co) or tuple(co[label-1, :2]) != xy
           for label, xy in nodes.items()):
        raise ValueError('input coordinates differ from captured geometry')
    fixed = set()
    for card, rows in parsed:
        if keyword(card) != '*BOUNDARY':
            continue
        if options(card):
            raise ValueError('unsupported boundary parameters')
        for row in data(rows):
            f = [x.strip() for x in row.split(',')]
            if len(f) != 4 or float(f[3]) != 0:
                raise ValueError('only homogeneous fixed supports supported')
            labels = {int(f[0])} if f[0].isdigit() else sets.get(f[0].upper())
            if labels is None or not labels <= nodes.keys():
                raise ValueError('unknown boundary node/set')
            fixed.update((label, axis) for label in labels
                         for axis in range(int(f[1]), int(f[2])+1))
    nodal, gravity = np.zeros(operator.n), np.zeros(operator.n)
    loaded = set(); body_seen = False
    for card, rows in parsed:
        key, opts = keyword(card), options(card)
        if key not in ('*CLOAD', '*DLOAD'):
            continue
        if set(opts) != {'AMPLITUDE'} or opts['AMPLITUDE'] not in amplitudes:
            raise ValueError('explicit supported load amplitude required')
        amplitude = amplitudes[opts['AMPLITUDE']]
        for row in data(rows):
            f = [x.strip() for x in row.split(',')]
            if key == '*CLOAD':
                if len(f) != 3:
                    raise ValueError('malformed nodal load')
                label, axis, value = int(f[0]), int(f[1]), float(f[2])
                if (label not in nodes or axis not in (1, 2) or not np.isfinite(value)
                        or (label, axis) in loaded):
                    raise ValueError('invalid or repeated nodal load')
                loaded.add((label, axis))
                equation = roots.get((*nodes[label], axis))
                if equation is None:
                    if (label, axis) not in fixed:
                        raise ValueError('loaded free DOF has no equation')
                else:
                    if (label, axis) in fixed:
                        raise ValueError('fixed input DOF is free in capture')
                    nodal[equation] += value*amplitude
            else:
                if body_seen or len(f) != 6 or [x.upper() for x in f[:2]] != ['EALL', 'GRAV']:
                    raise ValueError('only uniform EALL gravity supported')
                body_seen = True
                magnitude = float(f[2]); direction = np.array(list(map(float, f[3:])))
                if (not np.isfinite(magnitude) or not np.isfinite(direction).all()
                        or direction[2] != 0 or abs(np.linalg.norm(direction)-1) > 1e-12):
                    raise ValueError('finite unit XY gravity direction required')
                gravity += gravity_forces(operator.eq, operator.volume, densities[0],
                                          magnitude*amplitude*direction[:2], operator.n)
    return nodal+gravity, dict(nodal_force_inf=float(abs(nodal).max()),
                              gravity_force_inf=float(abs(gravity).max()),
                              original_nodes=len(nodes), density=densities[0])
