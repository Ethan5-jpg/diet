import unittest
import numpy as np
import pe_stool_pair as q
import pe_matched_pe as m


class JointTiming(unittest.TestCase):
    def test_joint(self):
        rng=np.random.default_rng(72)
        u=rng.normal(size=(312,6))
        x,z=u[:,0],u[:,1:3]
        d=(u[:,3]>0).astype(float)
        c=np.c_[np.ones(len(x)),u[:,4]]
        g=np.arange(len(x))//2
        y=(x*d)*(z[:,0]*.25-z[:,1]*.8)+u[:,5]
        b=q.row(c,d,x,z,y)
        a=q.describe(c,d,x,z,y,g)
        self.assertAlmostEqual(a["test"]["beta"],b[3])
        self.assertAlmostEqual(q.row(c,d,x,z[:,::-1],y)[3],-b[3])
        joint=np.c_[c,d,x,x*d,z,z*x[:,None],z*d[:,None],z*(x*d)[:,None]]
        self.assertTrue(np.allclose(np.linalg.lstsq(joint,y,rcond=None)[0][-2:],b[:2]))
        mat=np.stack([z,z],axis=1)
        args=c,d,np.c_[x,u[:,5]],mat,{k:u[:,4:] for k in q.TRAITS},g
        self.assertEqual(len(q.evaluate(args,rng)),64)

    def test_molecules(self):
        rng=np.random.default_rng(36)
        n=210
        x,z=rng.normal(size=(2,n))
        c=np.c_[np.ones(n),rng.normal(size=n)]
        d=rng.integers(0,2,n)
        g=np.arange(n)//2
        mat=rng.normal(size=(n,2,5))
        mat[:10,:,2]=np.nan
        mat[10:20,:,0]=np.nan
        a=m.compare(c,d,x,z,g,mat)
        self.assertEqual(a["available"]["change"]["n"],200)
        for tag in q.CLOCK:
            v=a["all5"][tag]
            self.assertEqual(v["n"],190)
            bet=v["bet"]
            self.assertAlmostEqual(v["tests"]["vs_mean"]["beta"],bet[0]-np.mean(bet[1:]))
            self.assertAlmostEqual(v["tests"]["vs_1"]["beta"],bet[0]-bet[1])
            self.assertEqual(v["equality"]["df"],4)
