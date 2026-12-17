import unittest
import numpy as np
import pe_history_scope as f


class Scope(unittest.TestCase):
    def test_nested_family(self):
        names=(*f.hs.p.co.FOODS,"estimate","item","veg","diary")
        pairs=[(s,y,k,phase,focus) for s in names for y in f.ENDPOINTS
               for k,phase,focus in f.combinations(s,y)]
        self.assertEqual(len(pairs)*9,1440)
        self.assertEqual(sum(z[-1] for z in pairs)*9,216)
        self.assertEqual(len(pairs),len(set(pairs)))

    def test_wild_test_invariant_to_portion_units(self):
        rng=np.random.default_rng(4478)
        n=144
        c=np.c_[np.ones(n),rng.normal(size=(n,3))]
        x,z=rng.normal(size=(2,n))
        d=rng.integers(0,2,n)
        g=np.arange(n)//2
        y=.5*x*z*d+rng.normal(size=n)
        signs=rng.choice([-1,1],size=(179,g.max()+1))
        v,t=f.hs.contrasts(c,x,z,d,y,g,signs,1.)
        a,u=f.hs.contrasts(c,x,z,d,y,g,signs,.982)
        np.testing.assert_allclose(t,u)
        for name in v:
            self.assertAlmostEqual(v[name]["t"],a[name]["t"])
            self.assertEqual(v[name]["wild"],a[name]["wild"])
