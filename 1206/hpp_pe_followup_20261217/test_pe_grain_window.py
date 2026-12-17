import unittest
import pe_grain_window as f
import numpy as np


class Window(unittest.TestCase):
    def test_same_rows(self):
        rng=np.random.default_rng(3256)
        n=88
        d=rng.integers(0,2,n).astype(float)
        g=np.arange(n)//2
        designs={k:np.c_[np.ones(n),rng.normal(size=(n,i+3))]
                  for i,k in enumerate(("basic","full","timed"))}
        raw=rng.gamma(1,1,(n,7))
        x=f.gr.three(raw)
        a,b=rng.normal(size=(2,n,4))
        b[:,3]+=x[:,1]
        s=f.check_diet(designs,d,g,raw,a,b)
        self.assertAlmostEqual(s["full.three.triad"]["follow"]["beta"],1.,delta=.4)
        self.assertEqual(len(s),24)
        t=dict(PE=rng.normal(size=(n,2)),mol=rng.normal(size=(n,2)))
        p=f.check_pe(designs,d,g,raw,a,b,t)
        self.assertEqual(len(p),32)
        w=p["full.PE.triad.change"]
        self.assertAlmostEqual(w["difference"]["beta"],w["prior"]["beta"]-w["follow"]["beta"])
