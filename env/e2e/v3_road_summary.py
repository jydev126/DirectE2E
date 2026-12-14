"""Summarize only validation diagnostics, without loading any model or metric cache."""
import argparse
from pathlib import Path
import numpy as np
from env.e2e.listwise_cache import atomic_json, digest, read


def group_counts(mask, fields):
    n=int(mask.sum())
    counts={name:int((mask&values).sum()) for name,values in fields.items()}
    assert sum(counts.values())==n
    return dict(n=n,counts=counts,percent={k:(100*v/n if n else None) for k,v in counts.items()})


def summarize(data,mask):
    b=data['bucket']
    result=group_counts(mask,{str(k):b==k for k in range(1,5)})
    result['unique_frames']=len(np.unique(data['frame'][mask]))
    start,inter,knot=(data[k] for k in ('start','intermediate','sampled_knots'))
    result['bucket4_detail']=group_counts(mask&(b==4),dict(t0=start,
        sampled_knot_only_or_plus_intermediate=~start&knot,intermediate_only=~start&~knot&inter,
        tracking_only=~data['open_10hz']))
    result['strict_tracking_split']=group_counts(mask,{'1':b==1,'2':b==2,
        '3_static_or_open_10hz':(b==3)|((b==4)&data['open_10hz']),
        '4_tracking_only':(b==4)&~data['open_10hz']})
    inside=(b>=3)
    body=data['official_corners']
    disc=data['official_disc']
    raw=data['raw_corners']
    raw_disc=data['raw_disc']
    result['official_open8']=group_counts(mask&inside,dict(both_fail=body&disc,
        disc_only=disc&~body,corners_only=body&~disc,both_pass=~body&~disc))
    result['bucket3_detail']=group_counts(mask&(b==3),dict(
        source_vector_discs_and_corners_pass=~raw&~raw_disc,
        source_vector_only_discs_fail=~raw&raw_disc,
        source_vector_corners_fail=raw))
    result['bucket3_corner_overlap']=group_counts(mask&(b==3),dict(
        all_official_violations_inside_source=~data['raw_and_official'],
        some_inside_source=data['raw_and_official']&data['layer_difference'],
        no_violation_inside_source=~data['layer_difference']))
    result['bucket2_corners_also_fail']=int((mask&(b==2)&body).sum())
    result['closed_first_t0']=int((mask&(data['first_closed']==0)).sum())
    result['all_open10_intermediate_bad']=int((mask&inter).sum())
    result['bucket4_any_intermediate_bad']=int((mask&(b==4)&inter).sum())
    result['bucket4_t0_with_intermediate']=int((mask&(b==4)&start&inter).sum())
    result['bucket4_first_closed_0p1s_histogram']=np.bincount(data['first_closed'][mask&(b==4)],minlength=41).tolist()
    clearance=data['margin'][mask&(b==3)&raw_disc&data['mismatch']]
    if len(clearance):
        result['sdf_clearance_m_when_source_discs_fail_in_bucket3_p05_p50_p95']=np.quantile(clearance,[.05,.5,.95]).tolist()
    return result


def main(root):
    verify=read(root/'road_dac_gap_checks.json')
    replay=read(root/'road_replay.json')
    assert digest(root/'road_dac_gap_rows.npz')==verify['rows_sha256']
    assert digest(root/'road_replay.npz')==replay['file_sha256']
    with np.load(root/'road_dac_gap_rows.npz') as a, np.load(root/'road_replay.npz') as r:
        d=dict(a)
        index=d['frame'],d['mode']
        np.testing.assert_array_equal(d['token'],r['tokens'][d['frame']])
        np.testing.assert_array_equal(d['bucket']==2,(r['uncovered'][index]>0)&d['has_valid_map'])
        d['margin']=r['margin'][index]
    assert d['closed_10hz'].all() and replay['flips']==0
    np.testing.assert_array_equal(d['margin']>=0,d['y_road'])
    np.testing.assert_array_equal(d['start']|d['intermediate']|d['sampled_knots'],d['open_10hz'])
    np.testing.assert_array_equal(d['first_closed']==0,d['start'])
    v=d['speed']
    slices={'all':v>=0,'<0.5':v<.5,'0.5-5':(v>=.5)&(v<5),'5-10':(v>=5)&(v<10),'>=10':v>=10}
    mismatch,selected=d['mismatch'],d['selected_dac_only']
    groups=dict(mismatch=mismatch,selected_dac_only=selected,selected_dac_only_mismatch=selected&mismatch,
                selected_dac_only_already_flagged=selected&~mismatch)
    result=dict(split='navtrain-val',checkpoint='epoch 8 EMA',checks=verify,replay=replay,
        code=digest(__file__),speed='norm(vx,vy) in m/s, half-open slices, current frame',
        buckets={'1':'map invalid','2':'map valid but any of the 32 circle centers outside the SDF center domain',
            '3':'all centers in domain but at least one corner outside official DAC layers at the 8 predicted poses',
            '4':'8 knots inside, closed loop outside; see bucket4_detail for t=0, interpolation and tracking-only'},
        strict_tracking_split='Disjoint alternative: 3 includes any static open-loop violation including t=0 or interpolation, 4 requires clean 41-state open loop.',
        ratios='percent within the given population and speed slice, null when empty. Counts can overlap between populations.',
        source='80 m half-width around rear axle. nuPlan DRIVABLE_AREA = road_segments, intersections, generic_drivable_areas, carpark_areas. Round to nearest cell center, fillPoly outer minus holes, OR, no morphology, 0.25m signed EDT.',
        official='100 m half-width around vehicle center. Allowed ROADBLOCK, INTERSECTION, DRIVABLE_AREA, CARPARK_AREA. Check actual cached layers in checks.layers. Strict polygon contains for each corner at t=0..4s every 0.1s.',
        discs='Continuous four discs, r=hypot(5.176/8,2.297/2), distance to boundary of polygon union, not just center membership.',
        populations={name:{s:summarize(d,m&keep) for s,keep in slices.items()} for name,m in groups.items()})
    for group in result['populations'].values():
        for j in '1234':
            assert group['all']['counts'][j]==sum(group[k]['counts'][j] for k in slices if k!='all')
    atomic_json(root/'road_dac_gap_audit.json',result)
    for key,ss in result['populations'].items():
        print(key,ss['all']['counts'],ss['all']['bucket4_detail']['counts'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--val',required=True,type=Path)
    main(parser.parse_args().val)
