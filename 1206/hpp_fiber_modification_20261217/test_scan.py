import unittest
import json
import numpy as np
import multi_score as ms
import panels as pa


class Molecular(unittest.TestCase):
    def test_null_and_alternative(self):
        rng=np.random.default_rng(231)
        n=180
        g=np.arange(n)//2
        raw=rng.normal(size=(n,4))
        c=np.c_[np.ones(n),rng.normal(size=n)]
        y=rng.normal(size=(n,2))
        y[:,1]+=2*raw[:,0]*raw[:,1]
        a=pa.Panel("test",g,{"full":c},raw,y,y[:,:1],g)
        vals={"real":y,"control":rng.normal(size=(n,2)),"tiny":np.full_like(y,np.nan)}
        vals["control"][:25,0]=np.nan
        rows,s=ms.columns(a,vals,"full")
        out=ms.simulate(rows,s,draws=999)
        self.assertEqual(len(rows),24)
        self.assertEqual(len(out),24)
        self.assertEqual(rows[0]["max_full"],.001)
        self.assertEqual(rows[-1]["n"],155)
        self.assertTrue(all(r["max_full"]>=r["sign"] for r in rows))
        json.dumps([rows,out],allow_nan=False)


if __name__=="__main__":
    unittest.main()
