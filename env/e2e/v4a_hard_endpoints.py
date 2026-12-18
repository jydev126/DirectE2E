"""CPU-only endpoint and successor audit on the 327 matched distance-weighted chains."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median

BASE = Path('eval_results/e2e/navsim_navhard_two_stage')
NEW = BASE.parent / 'navsim_v4a_bnfix_frozen'
OUT = NEW / 'navhard'
RUNS = {'v4': BASE / 'full/v4', 'v4a': OUT / 'full'}


def read(path, key):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    result = {r[key]: r for r in rows}
    assert len(rows) == len(result)
    return result


def write(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def geometry(parents, tokens):
    """Use the same four drivable layer types as PDMScorer, at the submitted endpoint."""
    import lzma
    import pickle
    import numpy as np
    import shapely
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
    from env.e2e.navsim_epdms_cache import cpu_only

    cpu_only()
    cache = json.loads((BASE / 'metric_cache/index.json').read_text())
    predictions = {}
    for name, folder in RUNS.items():
        with np.load(folder / 'predictions.npz') as data:
            predictions[name] = dict(zip(data['tokens'], data['poses'][:, -1]))
    rows = []
    for t in parents:
        data = Path(cache[t]['path']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == cache[t]['sha256']
        metric = pickle.loads(lzma.decompress(data))
        drivable = metric.drivable_area_map
        indices = drivable.get_indices_of_map_type([
            Layer.ROADBLOCK, Layer.INTERSECTION, Layer.DRIVABLE_AREA, Layer.CARPARK_AREA])
        polygons = [drivable._geometries[i] for i in indices]
        assert polygons
        area = shapely.union_all([p if p.is_valid else shapely.make_valid(p) for p in polygons])
        ego = metric.ego_state
        vp = ego.car_footprint.vehicle_parameters
        corners = np.array([[x, y] for x in (vp.front_length, -vp.rear_length)
                            for y in (vp.width / 2, -vp.width / 2)])
        row = dict(parent=t)
        for name in RUNS:
            pose = predictions[name][t]
            a = ego.rear_axle.heading + float(pose[2])
            c, s = math.cos(a), math.sin(a)
            token = tokens[name][t]
            end = np.array([float(token['endpoint_x']), float(token['endpoint_y'])])
            points = shapely.points(corners @ [[c, s], [-s, c]] + end)
            margin = shapely.distance(points, area.boundary) * np.where(shapely.contains(area, points), 1, -1)
            assert np.isfinite(margin).all()
            row[name + '_corner_margin_m'] = float(margin.min())
        rows.append(row)
    write(OUT / 'endpoint_margins.csv', rows)
    cpu_only()


def load():
    chains = {k: read(d / 'chains.csv', 'parent') for k, d in RUNS.items()}
    tokens = {k: read(d / 'tokens.csv', 'token') for k, d in RUNS.items()}
    assert chains['v4'].keys() == chains['v4a'].keys() and len(chains['v4']) == 450
    assert tokens['v4'].keys() == tokens['v4a'].keys() and len(tokens['v4']) == 5912
    parents = [t for t in chains['v4'] if all(tab[t]['uniform_fallback'] == 'False'
                                             for tab in chains.values())]
    assert len(parents) == 327
    return parents, chains, tokens


def point(r, kind):
    return complex(float(r[kind + '_x']), float(r[kind + '_y']))


def audit():
    parents, chains, tokens = load()
    margins = read(OUT / 'endpoint_margins.csv', 'parent')
    assert margins.keys() == set(parents)
    children = {t: [] for t in parents}
    a, b = tokens.values()
    for child, r in a.items():
        for key in ('stage', 'parent', 'start_point_x', 'start_point_y', 'longitudinal_m', 'lateral_m'):
            assert r[key] == b[child][key]
        if r['stage'] == '2' and r['parent'] in children:
            children[r['parent']].append(child)
    rows = []
    for t, ids in children.items():
        # Fit rotation + translation from global rear axles to the expert endpoint frame.
        world = [point(a[i], 'start_point') for i in ids]
        local = [complex(float(a[i]['longitudinal_m']), float(a[i]['lateral_m'])) for i in ids]
        x, y = sum(world) / len(ids), sum(local) / len(ids)
        rot = sum((p-x).conjugate()*(q-y) for p, q in zip(world, local))
        rot /= abs(rot)
        err = max(abs((p-x)*rot+y-q) for p, q in zip(world, local))
        assert err < 1e-6
        r = chains['v4'][t]
        row = dict(group=r['group'], side=r['side'], log=r['log'], **margins[t], fit_error_m=err)
        for name, data in tokens.items():
            end = point(data[t], 'endpoint')
            u = (end-x)*rot+y
            raw = [math.exp(-abs(p-end)**2/0.2) for p in world]
            ws = [float(data[i]['weight']) for i in ids]
            assert sum(raw) > 1e-8 and max(abs(w-v/sum(raw)) for w, v in zip(ws, raw)) < 1e-10
            best = ids[ws.index(max(ws))]
            item = dict(x_m=u.real, y_m=u.imag, child=best, weight=max(ws),
                        child_x_m=a[best]['longitudinal_m'], child_y_m=a[best]['lateral_m'],
                        child_v4_DAC=a[best]['DAC'], child_v4a_DAC=b[best]['DAC'],
                        child_v4_EPDMS=a[best]['EPDMS'], child_v4a_EPDMS=b[best]['EPDMS'],
                        stage1=float(data[t]['EPDMS']), stage2_DAC=float(chains[name][t]['stage2_DAC']),
                        combined=float(chains[name][t]['combined_EPDMS']))
            row.update({name+'_'+k: v for k, v in item.items()})
        row['dx_m'] = row['v4a_x_m'] - row['v4_x_m']
        row['dy_m'] = row['v4a_y_m'] - row['v4_y_m']
        row['delta_abs_y_m'] = abs(row['v4a_y_m']) - abs(row['v4_y_m'])
        row['delta_margin_m'] = float(row['v4a_corner_margin_m']) - float(row['v4_corner_margin_m'])
        # Axis swap: keep successor scores fixed, evaluate both orders of replacing x and y.
        weights = {}
        for i, j in [('v4', 'v4'), ('v4a', 'v4a'), ('v4a', 'v4'), ('v4', 'v4a')]:
            end = complex(row[i+'_x_m'], row[j+'_y_m'])
            raw = [math.exp(-abs(p-end)**2/0.2) for p in local]
            fallback = sum(raw) <= 1e-8
            if i != j:
                row['fallback_' + ('x' if i == 'v4a' else 'y')] = fallback
            weights[i, j] = [1/len(ids)]*len(ids) if fallback else [v/sum(raw) for v in raw]
        for metric in ('DAC', 'EPDMS'):
            shift = sum((float(b[i]['weight'])-float(a[i]['weight'])) *
                        (float(a[i][metric])+float(b[i][metric]))/2 for i in ids)
            if metric == 'DAC':
                row['weight_dac'] = shift
            else:
                row['weight_combined'] = shift*(row['v4_stage1']+row['v4a_stage1'])/2
            key = 'weight_dac' if metric == 'DAC' else 'weight_combined'
            scale = 1 if metric == 'DAC' else (row['v4_stage1']+row['v4a_stage1'])/2
            values = [scale * sum(w*(float(a[i][metric])+float(b[i][metric]))/2
                                  for w, i in zip(ws, ids)) for ws in weights.values()]
            original, changed, x_only, y_only = values
            assert abs(changed-original-row[key]) < 1e-7
            row[key+'_x'] = (x_only-original+changed-y_only)/2
            row[key+'_y'] = (y_only-original+changed-x_only)/2
        rows.append(row)
    with (NEW / 'paired_v4.csv').open() as f:
        paired = {r['scope']: r for r in csv.DictReader(f) if r['metric'] == 'both_distance'}
    for col in ['weight_combined', 'weight_dac']:
        assert int(paired[col]['chains_in_group']) == len(rows)
        assert abs(sum(r[col] for r in rows)*100/450 - float(paired[col]['delta_pp'])) < 1e-10
        for rank, r in enumerate(sorted(rows, key=lambda v: v[col]), 1):
            r[col+'_rank'] = rank
    print('Maximum fit error (m)', max(r['fit_error_m'] for r in rows))
    for metric in ('weight_combined', 'weight_dac'):
        rows.sort(key=lambda r: r[metric])
        stable = [r for r in rows if not (r['fallback_x'] or r['fallback_y'])]
        for subset in (rows, rows[:10], stable):
            print(metric, len(subset), 'pp total / x / y',
                  *[sum(r[metric+k] for r in subset)*100/450 for k in ('', '_x', '_y')],
                  'hybrid fallback', sum(r['fallback_x'] or r['fallback_y'] for r in subset),
                  'dominant child changed', sum(r['v4_child'] != r['v4a_child'] for r in subset))
            for key in ('dx_m', 'dy_m', 'delta_abs_y_m', 'delta_margin_m'):
                print(key, 'median', median(r[key] for r in subset), 'positive', sum(r[key]>0 for r in subset))
    rows.sort(key=lambda r: r['weight_combined'])
    write(OUT / 'endpoint_audit.csv', rows)


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in ([], ['--geometry']):
        raise SystemExit('Run with assertions enabled and optional --geometry')
    if sys.argv[1:] == ['--geometry']:
        parents, _, tokens = load()
        geometry(parents, tokens)
    else:
        audit()
