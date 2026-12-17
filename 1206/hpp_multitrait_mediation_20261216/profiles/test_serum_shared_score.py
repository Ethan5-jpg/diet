import unittest
import serum_shared_score as p
import numpy as np


class SharedDiscovery(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(73)
        n,nd,nt=181,90,70
        self.n=n
        g=np.arange(n)
        ids,codes=p.selection([g,g],[g<170,g>12])
        survey=rng.normal(size=(n,5)),rng.normal(size=n),rng.normal(size=(nt,5))
        c=np.column_stack([np.ones(n),rng.normal(size=(n,3))])
        logs=rng.normal(size=(14,n+nt+2*nd))
        obs=np.ones((14,n))
        train=(logs,obs,c,rng.normal(size=(n,1)))
        serum=(rng.normal(size=(n,22)),rng.normal(size=(2*nt,22)),np.ones(n,bool),c)
        keep=np.ones(nt,bool)
        keep[-1]=False
        gd=np.arange(nd)
        gt=np.arange(nt-1)
        base=np.column_stack([np.ones(nd),rng.normal(size=(nd,2))])
        diet=rng.normal(size=(nd,6))
        designs={"scheduled":np.ones((nt-1,1)),"size":c[:-1][:nt-1]}
        self.prep=ids,codes,survey,train,g%5,serum,keep,gd,gt,base,diet,designs

    def test_family_indices(self):
        ids,codes=self.prep[:2]
        self.assertTrue(np.array_equal(codes[0][13:],codes[1][:-11]))
        self.assertEqual(tuple(map(len,ids)),(170,168))
        self.assertEqual(len(np.unique(np.concatenate(codes))),self.n)

    def test_separate_checks(self):
        first,_=p.one(self.prep,0)
        self.prep[-2][:,1]*=-1.
        second,_=p.one(self.prep,0)
        self.assertNotAlmostEqual(first["change"],second["change"])
        self.assertAlmostEqual(first["scheduled.follow"],second["scheduled.follow"])
        self.prep[5][1][:,0]*=-1.
        third,_=p.one(self.prep,0)
        self.assertEqual(second["change"],third["change"])
        self.assertNotAlmostEqual(second["scheduled.follow"],third["scheduled.follow"])

    def test_paired_differences(self):
        row,_,_=p.run(self.prep,draws=10)
        for k in ("scheduled.","size."):
            value=lambda s:row[k+s]["value"]
            self.assertAlmostEqual(value("follow")-value("prior"),value("change"))

    def test_repeatability(self):
        self.assertEqual(p.one(self.prep,3),p.one(self.prep,3))


if __name__=="__main__":
    unittest.main()
