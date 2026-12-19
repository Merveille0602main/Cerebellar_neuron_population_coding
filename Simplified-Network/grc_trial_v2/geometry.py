"""Verify the actual compiled cable fields against the intended tail grid."""
import argparse
import json
from reduced import builder,layout,resistance,np,u,HERE
import brainstate as bs


def check(m):
    gr=builder(m)(fold_pf=True,temperature_celsius=32.).build().cell
    cv=gr.cvs[14:]
    area=np.asarray([float(c.area.to_decimal(u.um**2)) for c in cv])
    r=np.array([float((c.r_axial_prox+c.r_axial_dist).to_decimal(u.ohm))/1.e6 for c in cv])
    ratios=resistance(m)
    w=layout(m)
    np.testing.assert_allclose(area/area[0],w,rtol=2.e-10)
    np.testing.assert_allclose(r/r[0],ratios*w,rtol=2.e-10)
    assert len(cv)==len(w)
    return dict(n_cv=gr.n_cv,pf_cv=len(w),pf_area_um2=float(area.sum()),
                PF_folded_total_axial_Mohm=float(r.sum()),
                first_changed_site=int(np.flatnonzero(w!=1)[0]) if (w!=1).any() else None,
                pf_apparent_width_each_arm_um=(20*w).tolist(),
                equivalent_folded_ra_ohm_cm=(25*ratios).tolist())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',nargs='+',required=True)
    parser.add_argument('--out',type=str,required=True)
    args=parser.parse_args()
    bs.environ.set(precision=64)
    records={m:check(m) for m in ['ref',*args.models]}
    for m,r in records.items():
        if m.startswith('taper'):
            np.testing.assert_allclose(r['pf_area_um2'],records['ref']['pf_area_um2'],rtol=1.e-10)
    with open(args.out,'w') as file:
        json.dump(records,file,indent=2,allow_nan=False)
        file.write('\n')
    print('Cable values verified',list(records))
