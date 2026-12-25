"""Strict native little-endian int32, binary-double static FRD reader.

Used for thread comparisons whose stress threshold is below ASCII output
resolution. ASCII, modal and other binary encodings require separate readers.
Keep mesh, time/step metadata, component descriptors and ordered node IDs.
"""
from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np

WIDTHS = {1: 8, 2: 6, 3: 4, 4: 20, 5: 15, 6: 10, 7: 3,
          8: 6, 9: 4, 10: 8, 11: 2, 12: 3}


@dataclass
class Frame:
    header: tuple
    name: str
    descriptors: tuple
    ids: np.ndarray
    values: np.ndarray


def read(path):
    path = Path(path)
    size = path.stat().st_size
    nodes, elements, frames, headers = None, None, [], []
    ended = False
    with path.open('rb') as stream:
        def exact(count):
            if count < 0 or count > size-stream.tell():
                raise ValueError('truncated binary FRD payload')
            data = stream.read(count)
            if len(data) != count:
                raise ValueError('truncated binary FRD payload')
            return data

        def values(count, width):
            dtype = np.dtype([('id', '<i4'), ('value', '<f8', (width,))])
            if count <= 0 or width <= 0:
                raise ValueError('empty binary FRD block')
            rows = np.frombuffer(exact(count*dtype.itemsize), dtype=dtype)
            if (np.any(rows['id'] <= 0) or len(set(rows['id'])) != count
                    or not np.isfinite(rows['value']).all()):
                raise ValueError('invalid binary FRD IDs, byte order or values')
            return rows

        while line := stream.readline():
            if line.startswith(b'    2C'):
                fields = line.split()
                if nodes is not None or len(fields) != 3 or fields[2] != b'3':
                    raise ValueError('expected one binary-double node block')
                nodes = values(int(fields[1]), 3)
            elif line.startswith(b'    3C'):
                fields = line.split()
                if nodes is None or elements is not None or len(fields) != 3 or fields[2] != b'2':
                    raise ValueError('expected binary int32 connectivity after nodes')
                count = int(fields[1])
                if count <= 0 or count*24 > size-stream.tell():
                    raise ValueError('invalid binary element count')
                elements, identities, node_ids = [], set(), set(nodes['id'])
                for _ in range(count):
                    identity, kind, group, material = struct.unpack('<4i', exact(16))
                    if identity <= 0 or identity in identities or kind not in WIDTHS:
                        raise ValueError('invalid binary element identity or type')
                    identities.add(identity)
                    conn = struct.unpack(f'<{WIDTHS[kind]}i', exact(WIDTHS[kind]*4))
                    if not set(conn) <= node_ids:
                        raise ValueError('element references missing nodes')
                    elements.append((identity, kind, group, material, *conn))
            elif line.startswith(b'    1PSTEP'):
                headers = [line.rstrip()]
            elif line.startswith(b'    1P'):
                raise ValueError('unsupported static FRD metadata')
            elif line.startswith(b'  100C'):
                if (elements is None or not headers or line[74:75] != b'3'
                        or line[54:58].strip() != b'0'
                        or not np.isfinite(float(line[12:24]))):
                    raise ValueError('expected static binary-double field')
                header = tuple(headers+[line.rstrip()])
                descriptor = stream.readline().split()
                if len(descriptor) != 4 or descriptor[0] != b'-4' or descriptor[3] != b'1':
                    raise ValueError('invalid binary field descriptor')
                name = descriptor[1].decode('ascii')
                descriptors, width = [], 0
                for _ in range(int(descriptor[2])):
                    d = stream.readline().split()
                    if not d or d[0] != b'-5':
                        raise ValueError('missing binary component descriptor')
                    descriptors.append(tuple(d))
                    width += d[-1] != b'1ALL'
                rows = values(int(line[24:36]), width)
                if not set(rows['id']) <= set(nodes['id']):
                    raise ValueError('field references missing nodes')
                frames.append(Frame(header, name, tuple(descriptors), rows['id'], rows['value']))
            elif line.strip() == b'9999':
                if stream.read().strip():
                    raise ValueError('data follows binary FRD end marker')
                ended = True
                break
            elif not line.startswith((b'    1U', b'    1C')):
                raise ValueError('unexpected binary FRD record')
    if nodes is None or elements is None or not frames or not ended:
        raise ValueError('incomplete binary FRD file')
    return nodes, tuple(elements), frames


def ascii_values(values):
    """Native ASCII path casts to float32, then prints %.5E (frdselect.c)."""
    return np.array([float(f'{v:.5E}') for v in values.astype(np.float32).flat]).reshape(values.shape)


def compare(actual, reference):
    nodes, elements, frames = read(actual)
    refnodes, refelements, refframes = read(reference)
    if not np.array_equal(nodes, refnodes) or elements != refelements:
        raise ValueError('binary FRD geometry or connectivity differs')
    if len(frames) != len(refframes):
        raise ValueError('binary FRD frame count differs')
    errors, printed = {}, {}
    for a, b in zip(frames, refframes):
        if (a.header != b.header or a.name != b.name or a.descriptors != b.descriptors
                or not np.array_equal(a.ids, b.ids) or a.values.shape != b.values.shape):
            raise ValueError('binary FRD time, step, quantity, components or node IDs differ')
        if a.name == 'ERROR':
            continue  # Existing stock thread-dependent mesh estimator exclusion.
        error = float(abs(a.values-b.values).max()/max(float(abs(b.values).max()), 1e-300))
        errors[a.name] = max(errors.get(a.name, 0.), error)
        printed[a.name] = printed.get(a.name, True) and np.array_equal(ascii_values(a.values), ascii_values(b.values))
    good = (set(errors) >= {'DISP', 'PE', 'STRESS'} and printed['DISP']
            and printed['PE'] and errors['STRESS'] <= 1e-10)
    return dict(passed=bool(good), double_relative_errors=errors,
                ascii_precision_equal={k: bool(v) for k, v in printed.items()})
