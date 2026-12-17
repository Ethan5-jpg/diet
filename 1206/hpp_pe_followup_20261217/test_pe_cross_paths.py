import unittest
import pe_cross_paths as h
import numpy as np
from test_item_indirect import cohort


class CrossPaths(unittest.TestCase):
    def test_reference(self):
        rng=np.random.default_rng(9781)
        s=cohort(132,rng)
        c,x,d,m,y=[s[k] for k in ("c","x","d","m","y")]
        m=m[:,1:]
        y=y[:,1]+d*x*m[:,0]+m[:,0]*m[:,1]*d
        a=h.first(c,x,d,m)
        r=h.fit(c,x,d,m,y,a)
        for i,j in h.PAIRS:
            z=h.sig.contrast(c,x,m[:,i],d,m[:,j],y)
            prefix=h.p.LABELS[i]+"."+h.p.LABELS[j]+"."
            for k,v in z.items():
                if prefix+k in r:
                    self.assertAlmostEqual(r[prefix+k],v)

    def test_pipeline(self):
        rng=np.random.default_rng(9783)
        s=cohort(802,rng)
        t=cohort(132,rng)
        t.update(host=t["c"],molecule=t["y"]+rng.normal(size=t["y"].shape))
        t["q"][:8,0]=np.nan
        a=h.evaluate(s,t)
        self.assertEqual(len([k for k in a if k.split(".")[-1] in h.PARAM]),216)
        self.assertEqual(set(a),set(h.evaluate(s,t,rng)))
