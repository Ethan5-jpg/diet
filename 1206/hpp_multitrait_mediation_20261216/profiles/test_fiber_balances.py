import unittest
import fiber_balances as b
import numpy as np


class BalanceChecks(unittest.TestCase):
    def test_reproduce_fitted_ranking(self):
        rng=np.random.default_rng(10)
        n=380
        ab=rng.dirichlet(np.ones(81),size=n)
        c=np.column_stack([np.ones(n),rng.normal(size=n)])
        x=rng.normal(size=n)+ab[:,5]*20
        logs=np.log(ab+b.EPS)
        data=(logs.T,np.ones_like(ab.T,dtype=np.float32),c,x)
        ref=b.res.train_score(ab,x,c)
        sel,w=b.res.ranking(ab,ref)
        top=b.selected(data,np.arange(n))
        scores=b.scores(logs,top)
        for j,k in enumerate(b.K):
            self.assertTrue(np.allclose(scores[:,j],b.res.simplified(ab,sel,w,k)))
            self.assertEqual(b.overlap(top,top,k),1.)
            self.assertEqual(b.overlap(top,top[::-1],k),0.)
