from unittest import TestCase
import numpy as np
from test_sweep import cohort
import variability as v


def frames():
    r=np.random.default_rng(652)
    d,_=cohort(1200,51)
    d["meanCGM"]=r.normal(size=len(d))
    d["device"]=np.where(np.arange(len(d))%5==0,"B","A")
    for k in v.KEYS:
        d[k]=r.normal(size=len(d))+.5*d.gut_upf+2*d.meanCGM+.1*d.meanCGM**2
    d.loc[600:,"role"]="outside"
    return d.iloc[:600].copy(),d.iloc[600:].copy()


class Variability(TestCase):
    def test_discovery_residuals(self):
        tr,t=frames()
        old=t.gut_upf.to_numpy()
        v1=v.projections(tr,t,old)
        np.testing.assert_allclose(v1[:,3],.5*(v1[:,4]+v1[:,5]))
        t.loc[t.index[:10],"daySD"]+=100
        v2=v.projections(tr,t,old)
        np.testing.assert_allclose(v2[10:],v1[10:])
        np.testing.assert_allclose(v2[:,5],v1[:,5])
        t.loc[t.index[-1],v.FAM]=tr[v.FAM].iloc[0]
        with self.assertRaisesRegex(ValueError,"training split"):
            v.projections(tr,t,old)

    def test_factorial_identities(self):
        tr,t=frames()
        old=np.random.default_rng(65).normal(size=len(t))+.15*t.gut_upf
        d=v.projections(tr,t,old)
        t.loc[601,"sodium"]=np.nan
        z=v.analyse(t,d,123,reps=599)
        self.assertEqual(z["complete"],599)
        self.assertEqual(z["tests"],56)
        for k,r in z["contrasts"].items():
            x={label:p["value"] for label,p in r.items()}
            self.assertAlmostEqual(x["via_a"]+x["via_b"],x["change"])
            self.assertAlmostEqual(x["body"]+x["nutrition"]+x["other"],x["change"])
            self.assertAlmostEqual(z["models"]["same_people"][k]["ab"]-
                                   z["models"]["expanded"][k]["ab"],x["change"])
        pairs=v.combine({name:z for name in v.s.EVAL})
        self.assertEqual(len(pairs),24)
        self.assertTrue(all(u["holm"]>=u["p"] for u in pairs.values()))
