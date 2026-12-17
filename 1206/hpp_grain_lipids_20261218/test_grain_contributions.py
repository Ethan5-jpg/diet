import unittest
import numpy as np
import grain_contributions as a


class ContributionTest(unittest.TestCase):
    def test_single_panel_agrees_and_order_does_not_matter(self):
        rng=np.random.default_rng(7852)
        x=rng.exponential(size=(245,11))
        m=rng.normal(size=(245,2))
        c=np.c_[np.ones(len(x)),rng.normal(size=(len(x),3))]
        g=np.arange(len(x))//2
        unit=np.ones((1,2))
        part,slope=a.estimates([a.partial(c,x,m)],unit)
        for j,y in enumerate(a.p.io.dosage(m).T):
            ref=a.s.estimates(c,g,x,y,list(map(str,range(7))))
            np.testing.assert_allclose(part[:,j],[w["part"] for w in ref["swap"].values()])
            np.testing.assert_allclose(slope[:,j],[w["beta"] for w in ref["swap"].values()])
        ix=rng.permutation(7)
        v=x[:,np.r_[0,ix+1,8,9,10]]
        q,r=a.estimates([a.partial(c,v,m)],unit)
        np.testing.assert_allclose(q,part[ix])
        np.testing.assert_allclose(r,slope[ix])

    def test_distinct_panel_slopes_and_shared_contrast(self):
        rng=np.random.default_rng(873)
        blocks=[]
        total=[]
        designs=[]
        foods=[]
        ys=[]
        for count in (86,127,92):
            c=np.c_[np.ones(count),rng.normal(size=count)]
            x=rng.normal(size=(count,8))
            m=rng.normal(size=(count,2))+x[:,1:3]
            u,w,t=a.partial(c,x,m)
            z,food=a.s.replace(x)
            designs.append(np.c_[c,z,food.sum(1)])
            foods.append(food[:,:-1])
            ys.append(a.p.io.dosage(m))
            blocks.append((u,w,t))
            total.append(t)
        weights=np.array([[.4,.2],[.4,.5],[.2,.3]])
        part,slope=a.estimates(blocks,weights)
        np.testing.assert_allclose(part.sum(0),(weights*np.array(total)).sum(0))
        from scipy.linalg import block_diag
        design=np.c_[block_diag(*designs),np.vstack(foods)]
        coef=np.linalg.lstsq(design,np.vstack(ys),rcond=None)[0][-3:]
        np.testing.assert_allclose(slope[:-1]-slope[-1],coef)
        self.assertTrue(np.isfinite(part).all())

    def test_stable_and_uncertain_ranks(self):
        rng=np.random.default_rng(301)
        point=np.array([[.4,-.3],[.05,.01],[.05,.6]])
        boot=point+rng.normal(scale=.015,size=(399,3,2))
        r=a.summarize(("x","y","z"),point,point,boot)
        self.assertEqual(r["rows"]["E"]["x"]["max_rank"],1)
        self.assertEqual(r["rows"]["B"]["z"]["max_rank"],1)
        self.assertEqual(r["rows"]["B"]["x"]["min_rank"],3)
        self.assertEqual(r["rows"]["E"]["y"]["min_rank"],2)
        self.assertEqual(r["rows"]["E"]["y"]["max_rank"],3)

    def test_refinement_preserves_food_and_omits_sparse_splits(self):
        x=np.ones((120,len(a.l.NAMES)+4))
        sub={k:np.zeros(len(x)) for k in a.SPLITS}
        sub["flat.pita"][:65]=.75
        sub["rice.brown"][:9]=.10
        names,(w,)=a.refinement([(x,sub)])
        self.assertIn("flat.rest",names)
        self.assertIn("flat.pita",names)
        self.assertIn("rice",names)
        self.assertNotIn("rice.brown",names)
        np.testing.assert_allclose(w.sum(1),x.sum(1))
