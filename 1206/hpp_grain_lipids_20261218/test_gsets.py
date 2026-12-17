import unittest
import numpy as np
import gsets as b


class SetScores(unittest.TestCase):
    def test_signs(self):
        mat=np.random.default_rng(71).normal(size=(9,10))
        mat/=np.linalg.norm(mat,axis=0,keepdims=True)
        names=["bread|"+k+"_"+str(i)+"|B" for k in ("tag","pc") for i in range(5)]
        rows,ps,z,mx=b.permutation(mat,names,1101,314)
        raw,high=b.r.signs(mat,314,1101,1)
        self.assertTrue(np.allclose(ps,raw))
        self.assertTrue(np.allclose(b.tail(mx,z),high))
        self.assertAlmostEqual(rows["bread|B|tag"]["stat"],z[:5].mean())
        self.assertAlmostEqual(rows["bread|B|all"]["stat"],z.mean())
        row,_,_,_=b.permutation(mat,["bread|a"+str(i)+"|B" for i in range(10)],11,567)
        self.assertEqual(len(row),1)
