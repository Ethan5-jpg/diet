from unittest import TestCase
import numpy as np
import pandas as pd
import pressure_parts as p
from test_sweep import cohort


def data(seed):
    d,_=cohort(650,seed)
    rng=np.random.default_rng(seed)
    y=pd.DataFrame(index=d.index)
    u=d.gut_upf.to_numpy(float)
    for i,label in enumerate(p.VALUES):
        names=["pressure:"+k+"_blood_pressure_"+label for k in p.POSTURES]
        base=90+rng.normal(size=len(d))*4+(i-1)*u
        for k in names:
            y[k]=base+rng.normal(size=len(d))
        y[p.ALIAS[i]]=(y[names[1]]+y[names[2]])/2
        if i==0:
            del y[names[2]]
        else:
            del y[names[1]]
    for k in p.OTHER:
        y[k]=68+u+rng.normal(size=len(d))
    return d,y


class PressureParts(TestCase):
    def test_outcome_blocks(self):
        d,y=data(399)
        spec=p.s.learn(d,y,["pressure"])["pressure","upf"]
        w=p.learn(d,y,"upf",spec)
        z=np.array(p.indices(spec[0]))
        self.assertTrue((w[z[2],3]==0).all() and (w[z[:2],4]==0).all())
        y.loc[0,"dbp"]=np.nan
        keep,v,u=p.project(y,spec,w)
        self.assertEqual(keep.sum(),len(d)-1)
        np.testing.assert_allclose(v[:,0],u.sum(1))
        np.testing.assert_allclose(v[:,6],.5*(y["pressure:standing_one_min_blood_pressure_systolic"]+
                y["pressure:standing_three_min_blood_pressure_systolic"])[1:]-
                y["pressure:lying_blood_pressure_systolic"][1:])
        d.loc[0,"role"]="reserved"
        with self.assertRaisesRegex(ValueError,"training only"):
            p.learn(d,y,"upf",spec)

    def test_product_identity_and_derivatives(self):
        d,y=data(320)
        spec=p.s.learn(d,y,["pressure"])
        weights={x:p.learn(d,y,x,spec["pressure",x]) for x in p.DIETS}
        results={}
        for i,role in enumerate(p.s.EVAL):
            t,z=data(10+i)
            t["role"]=role
            r=results[role]=p.evaluate(t,z,spec,weights,i,reps=199)
            for k,v in r["sections"].items():
                self.assertAlmostEqual(sum(v[j]["value"] for j in p.PARTS),r["rows"][k+"/full"]["ab"])
                lo,hi=v["refit_gap"]
                gap=abs(r["rows"][k+"/pulse_refit"]["ab"])-abs(r["rows"][k+"/BP_refit"]["ab"])
                self.assertTrue(lo<=gap<=hi)
        joint=p.replication(results)
        self.assertEqual(len(joint),44)
        self.assertTrue(all(z["holm"]>=z["p"] for z in joint.values()))

    def test_malformed_panel(self):
        with self.assertRaises(ValueError):
            p.indices(["sbp","dbp","pulse"])
