import unittest
import pe_core as p
import pe_item_indirect as item
import pe_molecular_paths as mol
import pe_transport as tr
import pe_stats as st
import numpy as np


def cohort(n,rng):
        q=rng.normal(size=(n,6))
        d=rng.integers(0,2,n).astype(float)
        x=.65*q[:,0]+.35*q[:,1]+rng.normal(size=n)*.35
        m=np.c_[.5*x,.2*x,.3*x,-.1*x]+rng.normal(size=(n,4))
        c=np.c_[np.ones(n),rng.normal(size=(n,2))]
        y=np.c_[rng.normal(size=n),.5*m[:,0]+rng.normal(size=n)]
        return dict(x=x,m=m,q=q,d=d,g=np.arange(n)//2,c=c,shared=c,full=c,y=y)

class Pathways(unittest.TestCase):
    def test_multivariate_equivalence(self):
        rng=np.random.default_rng(886781)
        a,b=cohort(690,rng),cohort(120,rng)
        x=np.c_[a["x"],a["q"][:,2:4]]
        z=tr.evaluate(a,b)
        obs=item.evaluate(a,b,x)
        self.assertEqual(sum(k.endswith((".mid",".gap.mod")) for k in obs),60)
        for k,v in obs.items():
            if k.startswith("0."):
                self.assertAlmostEqual(z["calibrated.full."+k[2:]],v)
        self.assertEqual(set(item.evaluate(a,b,x,rng)),set(obs))

    def test_incomplete_molecules(self):
        rng=np.random.default_rng(886782)
        t=cohort(136,rng)
        c,g,d,x,m,y=[t[k] for k in ("c","g","d","x","m","y")]
        x[:6]=np.nan
        q=y.copy()
        q[-10:,0]=np.nan
        args=(c,g,d,x,m,dict(pe1=y,pe2=q))
        obs=mol.evaluate(*args)
        check=np.arange(6,len(x)-10)
        b=p.scaled(q[check])
        z=st.single(c[check],p.io.dosage(x[check]),d[check],p.io.dosage(m[check,0]),
                b[:,1]-b[:,0],p.groups(g[check]))[0]
        self.assertAlmostEqual(z["gap"]["beta"],obs["pe2.change.triad.gap.interaction"])
        self.assertEqual(sum(k.endswith((".mid",".gap.mediated")) for k in obs),80)
        self.assertEqual(set(obs),set(mol.evaluate(*args,rng)))
