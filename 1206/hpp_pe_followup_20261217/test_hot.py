import unittest
import pe_hot as h
import numpy as np
import pandas as pd
from types import SimpleNamespace
from unittest.mock import patch


class HotItems(unittest.TestCase):
    def test_swap(self):
        rng=np.random.default_rng(33013)
        n=152
        x,w,u,z=rng.normal(size=(4,n))
        d=rng.integers(0,2,n)
        r=SimpleNamespace(t=pd.DataFrame(index=range(n)),d=d,g=np.arange(n),
             a=SimpleNamespace(raw=np.c_[x,u,w,z]),c=np.c_[np.ones(n),u],
             sel=np.ones(n,bool),y=np.c_[w,w-x*z*d+rng.normal(size=n)*.02])
        a=pd.DataFrame({k+"_"+q:v for k,v in zip(("hot","salad","unknown","without"),(x,w,-w,w-u))
                        for q in ("weight","fiber","days")})
        with patch.object(h.ck,"codes",return_value={h.ck.COOK:np.exp(w)}):
            table=h.direct(r,a)
        self.assertLess(table["weight.salad.change"]["unique"]["beta"],-.4)
        out=h.robustness(r,None,{"main":x})
        self.assertLess(out["main.change"]["high"],-.4)
