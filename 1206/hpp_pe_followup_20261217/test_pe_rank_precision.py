import unittest
import numpy as np
from contextlib import redirect_stdout
from io import StringIO
import pe_rank_precision as f


class RankPrecision(unittest.TestCase):
    def test_tail_counts_vs_individual_refits(self):
        rng=np.random.default_rng(744189)
        n=90
        g=np.arange(n)//2
        d=np.arange(n)%2
        c=np.c_[np.ones(n),rng.normal(size=(n,2))]
        x=rng.normal(size=n)
        z=rng.normal(size=(n,3))
        y=rng.normal(size=(n,2))
        y[:,1]+=x*z[:,0]*d*2
        nf=int(g.max()+1)
        start=299
        end=3099
        prefix=2*np.random.default_rng(1703).integers(0,2,(start,nf),dtype=np.int8)-1
        gen=np.random.default_rng(f.SEED)
        tail=[2*gen.integers(0,2,(min(2048,end-i),nf),dtype=np.int8)-1
              for i in range(start,end,2048)]
        signs=np.vstack([prefix]+tail)
        labels=["a","b","c"]
        data=c,x,d,z,{"pe_36:3":y},g,{"a":0,"b":1},labels
        rows=[]
        expected=[]
        for phase in ("change","conditioned"):
            w=f.p.precov(c,d,y,phase)
            u=f.p.series(y)[phase]
            for j,label in enumerate(labels):
                r,_=f.rank.wild.run(w,x,d,z[:,j],u,g,prefix)
                r.update(position=j,label=label,key="pe_36:3."+phase)
                rows.append(r)
                a,_=f.rank.wild.run(w,x,d,z[:,j],u,g,signs)
                expected.append(a["wild"])
        with redirect_stdout(StringIO()):
            result=f.refine(data,rows,start,end,1703)["rows"]
        self.assertEqual(result[0]["draws"],end)
        for v,ref,adj in zip(result,expected,f.p.adjusted(expected)):
            if "wild" in v:
                self.assertEqual(v["wild"],ref)
            self.assertEqual(v["decision"],bool(adj<=.05))
            self.assertLessEqual(v["holm_bounds"][0],adj)
            self.assertGreaterEqual(v["holm_bounds"][1],adj)
