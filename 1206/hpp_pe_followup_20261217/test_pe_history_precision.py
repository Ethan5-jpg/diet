import unittest
from types import SimpleNamespace
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
import pe_history_precision as f


class Precision(unittest.TestCase):
    def test_operator_and_focal_keys(self):
        rng=np.random.default_rng(74)
        n=119
        c=np.c_[np.ones(n),rng.normal(size=(n,2))]
        d=np.arange(n)%2
        g=np.arange(n)//2
        nf=int(g.max()+1)
        s=2*rng.integers(0,2,(918,nf),dtype=np.int8)-1
        a=rng.normal(size=n)
        b=rng.uniform(0,.041,n)
        y=f.p.scaled(rng.normal(size=(n,2)))
        v=rng.normal(size=n)
        op=f.operator(c,v,y[:,0],g)
        _,ref=f.scope.hs.inference(c,v,y[:,0],g,s,1.)
        np.testing.assert_allclose(abs(f.draw_t(op,s)),ref,rtol=1.e-8,atol=1.e-10)
        r=SimpleNamespace(d=d,c=c,g=g,controls=dict(basic=c[:,:2]))
        inputs=({"diet":a},{"T":b},{"lipid":y})
        for name,w in [("basic",c[:,:2]),("split",c),("shared",c)]:
            if name!="shared":
                w=np.c_[w,w*d[:,None]]
            m=f.p.precov(w,d,y,"conditioned")
            rows,_=f.scope.hs.contrasts(m,f.p.io.dosage(a),f.p.io.dosage(np.log1p(b/.0001)),
                                       d,y[:,1],g,s,1.)
            for role,row in rows.items():
                k="diet.lipid.T."+name+".conditioned."+role
                e=f.compile_row(r,inputs,k,dict(row,n=n))
                self.assertEqual((1+f.count_exceedance(e,s))/(len(s)+1),row["wild"])

    def test_stopping_agrees_with_full_draws(self):
        m=8
        rng=np.random.default_rng(420)
        g=np.arange(48)//2
        n=int(g.max()+1)
        c=np.c_[np.ones(len(g)),rng.normal(size=(len(g),2))]
        op=f.operator(c,rng.normal(size=len(g)),rng.normal(size=len(g)),g)
        stages=[99,499,999,1999]
        first=2*np.random.default_rng(f.scope.hs.SEED).integers(0,2,(99,n),dtype=np.int8)-1
        r=np.random.default_rng(f.SEED)
        total=np.vstack([first]+[2*r.integers(0,2,(j-i,n),dtype=np.int8)-1
                                  for i,j in zip(stages,stages[1:])])
        entries={str(j):(op,np.arange(n),float(h)) for j,h in enumerate([0.,1.,2.,3.,4.,5.,7.,50.])}
        rows={k:dict(wild=(1+f.count_exceedance(e,first))/100,wide_max=1.)
              for k,e in entries.items()}
        expected=f.p.adjusted([(1+f.count_exceedance(e,total))/2000 for e in entries.values()])
        with redirect_stdout(StringIO()):
            out=f.refine(rows,n,entries.get,stages)["rows"]
        self.assertTrue(any(a["complete"] for a in out.values()))
        self.assertTrue(any(not a["complete"] for a in out.values()))
        for j,u in enumerate(out.values()):
            self.assertLessEqual(u["holm_bounds"][0],expected[j])
            self.assertGreaterEqual(u["holm_bounds"][1],expected[j])
            self.assertEqual(u["decision"],bool(expected[j]<=f.ALPHA))
            self.assertEqual("wild" in u,u["complete"])
            self.assertTrue(np.isfinite(u["mc_holm_interval"]).all())

    def test_resolution(self):
        a=np.zeros(1440,dtype=int)
        self.assertGreater(f.bounds(a,a+19999,19999)[0][0],.05)
        self.assertLess(f.bounds(a,a+19999,f.STAGES[-1])[0][0],.05)
