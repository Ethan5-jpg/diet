from unittest import TestCase
import numpy as np
import pandas as pd
import components as z
from test_contrast_boot import synthetic
from test_contrast_time import dates


class ComponentTests(TestCase):
    def test_direct_regression_and_swap(self):
        r=np.random.default_rng(31005)
        n=600
        u,v,m,y,y2,c=r.normal(size=(6,n))
        c=np.column_stack([np.ones(n),c])
        x=np.column_stack([u+.4*v,v])
        m=m+.4*u+.2*v
        y=np.column_stack([y+.3*m,y2+.7*m])
        g=np.arange(n)//2
        paths,pt,inf,t=z.components(c,x,m,y,g)
        s=z.zscore(z.clipped(x))
        m,y=z.zscore(m),z.zscore(y)
        w=np.column_stack([c,s])
        a=np.linalg.lstsq(w,m,rcond=None)[0][-2:]
        b=np.linalg.lstsq(np.column_stack([w,m]),y,rcond=None)[0][-1]
        np.testing.assert_allclose(pt,(a[0]-a[1])*np.r_[1.,b])
        self.assertAlmostEqual(paths["lipid/low_fibre"]["ab"],a[1]*b[0])
        p2,q,h,v=z.components(c,x[:,::-1],m,y,g)
        np.testing.assert_allclose(q,-pt,atol=1.e-10)
        np.testing.assert_allclose(h,-inf,atol=1.e-10)
        np.testing.assert_allclose(v["standardized_sum"],t["standardized_sum"])

    def test_common_support_and_anchors(self):
        tr,d,ab,raw=synthetic()
        d=dates(d)
        inputs=z.cb.bundle(tr,d,ab,raw)
        scores=z.ct.projections(inputs,d)
        rng=np.random.default_rng(43)
        h=pd.DataFrame({"tg":rng.normal(size=len(d)),"glu":rng.normal(size=len(d)),
                        "visits":1,"lag":50},index=d.index)
        h.iloc[::7,0]=np.nan
        orig,_=z.cb.draw(inputs,0)
        ref={"full":{"results":{}},"history":{"results":{}}}
        results={}
        for role in z.s.EVAL:
            a={k.split("/",1)[1]:dict(ab=v) for k,v in orig.items() if k.startswith(role+"/")}
            ref["full"]["results"][role]=dict(n=int(d.role.eq(role).sum()),rows=a)
            ref["history"]["results"][role]=z.ph.analyze(d,scores,h,role,42,reps=199)
            u=results[role]=z.analyze(d,scores,h,role,ref,193,reps=199)
            self.assertEqual(len(u["differences"]),36)
            self.assertEqual(len(u["details"]),12)
            self.assertGreater(u["details"]["full/upf/basic"]["n"],u["details"]["history/upf/basic"]["n"])
        t=z.combine(results)
        self.assertTrue(all(u["holm"]>=u["p"] for u in t.values()))
        ref["full"]["results"][role]["rows"]["upf/basic/matched"]["ab"]=[100.,100.]
        with self.assertRaisesRegex(ValueError,"original projection"):
            z.analyze(d,scores,h,role,ref,193,reps=199)

    def test_misaligned_history(self):
        tr,d,_,_=synthetic()
        with self.assertRaisesRegex(ValueError,"alignment"):
            z.analyze(d,None,d.iloc[::-1],z.s.EVAL[0],None,1)
