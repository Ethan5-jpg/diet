import unittest
import numpy as np
import pe_history_slopes as f


class Slopes(unittest.TestCase):
    def test_separate_regressions_and_shared_model(self):
        rng=np.random.default_rng(34811)
        n=220
        c=np.c_[np.ones(n),rng.normal(size=(n,3))]
        x,z=rng.normal(size=(2,n))
        d=rng.integers(0,2,n)
        g=np.arange(n)//2
        y=x*z*(.3-d)+c[:,1]*(1+2*d)+rng.normal(size=n)*.5
        signs=rng.choice([-1,1],(41,g.max()+1))
        width=.4
        levels=[-.3,.6]
        unit=width*(levels[1]-levels[0])
        earlier=f.dose.w.lip.sz.effect(c,x,d,z,y,g,levels,width)
        a,m=f.contrasts(c,x,z,d,y,g,signs,unit)
        b,_=f.contrasts(np.c_[c,c*d[:,None]],x,z,d,y,g,signs,unit)
        for j,label in enumerate(("no","yes")):
            for k in ("beta","se"):
                self.assertAlmostEqual(a[label][k],earlier[label]["difference"][k])
            use=d==j
            expected=np.linalg.lstsq(np.c_[c,x,z,x*z][use],y[use],rcond=None)[0][-1]*unit
            self.assertAlmostEqual(b[label]["beta"],expected)
        self.assertAlmostEqual(earlier["spread"]["beta"],a["gap"]["beta"])
        self.assertEqual(len(m),len(signs))
