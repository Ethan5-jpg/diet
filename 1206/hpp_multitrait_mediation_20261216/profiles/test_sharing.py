from unittest import TestCase
import numpy as np
import sharing as m
from test_sweep import cohort


class Axes(TestCase):
    def test_constraints_and_reference(self):
        d,y=cohort(650,14)
        v=np.random.default_rng(165).lognormal(size=(len(d),100))
        v=v/v.sum(1,keepdims=True)
        sel,u,meta=m.train(d,v,"fiber",6,directions=4)
        self.assertEqual(u.shape,(len(sel),12))
        self.assertLess(meta["error_per_row"],1.e-8)
        c=m.confounders(d,np.ones(len(d),bool))
        p=m.residual(c,m.clr(v,sel)@u)
        b=m.residual(c,m.zscore(m.clipped(d[meta["columns"]].to_numpy(float))))
        self.assertLess(abs(p[:,1]@b[:,:3]).max(),1.e-6)
        self.assertLess(abs(p[:,2]@b[:,3:]).max(),1.e-6)
        self.assertLess(abs(p[:,3]@b).max(),1.e-6)
        d.loc[0,"role"]="outside"
        with self.assertRaisesRegex(ValueError,"discovery only"):
            m.train(d,v,"upf",6,directions=2)

    def test_vector_derivatives(self):
        r=np.random.default_rng(38)
        n=400
        q=m.orthogonal(np.column_stack([np.ones(n),r.normal(size=(n,6))]))
        data=m.zscore(r.normal(size=(n,13)))
        x,y,mu=data[:,0],data[:,1],data[:,2:]
        z,w=m.parallel(q,x,mu,y)
        for j in range(mu.shape[1]):
            val,inf=m.a.associations(q,np.column_stack([x,mu[:,j],y]))
            np.testing.assert_allclose(z[:,j],val[:,0],atol=1.e-9)
            np.testing.assert_allclose(w[:,:,j],inf[:,:,0],atol=1.e-9)
        self.assertEqual(m.contrasts(w).shape,(3,n,4))

    def test_conditional_contrast(self):
        x=np.array([.2,.12,.1,.05,.07,.09])
        np.testing.assert_allclose(m.contrasts(x),[.02,.22,.15,-.03])
