import unittest
import pe_grain_paths as p
from test_pe_grain_early import studies
import numpy as np


class SourceProducts(unittest.TestCase):
    def test_products(self):
        rng=np.random.default_rng(6274)
        s=studies(792,rng)
        t=studies(131,rng)
        t["common"]=t["c"]
        t["y36"][:3]=np.nan
        result=p.evaluate(s,t)
        counts=[k for k in result if k.endswith((".mid",".gap.mod",".gap.low",".gap.high"))]
        self.assertEqual(len(counts),60)
        self.assertEqual(set(result),set(p.evaluate(s,t,rng)))
        for end in ("PE","363"):
            for key in ("mid","mod","low","high"):
                joint=result[end+".joint.gap."+key]
                self.assertAlmostEqual(joint,sum(result[end+"."+label+".gap."+key]
                                                 for label in p.p.LABELS))
        self.assertGreater(p.calibration(s,"parallel")["tilt"]["r"],.6)

    def test_direction(self):
        rng=np.random.default_rng(6276)
        s=studies(1000,rng)
        d=s["d"]
        x=s["x"]
        m=(.3+d*.2)*x[:,1]-.4*x[:,0]+s["c"][:,1]
        a=p.first(s["c"],d,p.measure(x),m[:,None])
        np.testing.assert_allclose(a[:,0],[.7,.9])
