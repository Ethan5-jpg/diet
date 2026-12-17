from types import SimpleNamespace
import unittest
from unittest.mock import patch
import pe_label_transfer as lt
import pe_hot_markers as mk
import numpy as np
import pandas as pd


class Markers(unittest.TestCase):
    def test_union(self):
        rng=np.random.default_rng(4013)
        n=160
        z=rng.normal(size=(n,3))
        d=rng.integers(0,2,n)
        x=rng.normal(size=n)
        w=x+rng.normal(size=n)*.4
        m=np.exp(z)*.001
        a=np.log1p(m.sum(1)/1.e-4)
        s=np.ones(n,bool)
        y=np.c_[rng.normal(size=n),rng.normal(size=n)-d*x*lt.p.io.dosage(a)]
        r=SimpleNamespace(a=SimpleNamespace(raw=np.c_[z,a]),c=np.ones((n,1)),raw=m,d=d,
                           y=y,sel=s,g=np.arange(n),nf=n)
        frames={k:pd.DataFrame({"hot_weight":v}) for k,v in zip(("union","full","short"),(x,w,-w))}
        fit=lt.pairs(r,frames)
        with patch.object(mk.st,"signs"):
            t=mk.estimate(r,{"union":x,"full":w},{"PE":y})
        g=t["union.PE.change"]["triad"]["beta"]-t["full.PE.change"]["triad"]["beta"]
        self.assertAlmostEqual(g,fit["full.change"]["contrast"]["beta"])
