import unittest
import numpy as np
import pe_history_timing as f


class PairedStool(unittest.TestCase):
    def test_joint_signal_and_order(self):
        rng=np.random.default_rng(73915)
        n=172
        c=np.c_[np.ones(n),rng.normal(size=n)]
        x=rng.normal(size=n)
        d=np.arange(n)%2
        z=rng.normal(size=(n,2))
        g=np.arange(n)//2
        y=(x*d)*(z[:,0]-.25*z[:,1])+x*z[:,1]*.50+rng.normal(size=n)*.01
        a=f.evaluate(c,x,d,z,y,g,.80)
        b=f.evaluate(c,x,d,z[:,::-1],y,g,.80)
        self.assertAlmostEqual(a["yes.joint_sum"]["beta"],1.,delta=.01)
        self.assertAlmostEqual(a["yes.joint_diff"]["beta"],.60,delta=.01)
        self.assertAlmostEqual(a["gap.joint_diff"]["beta"],1.,delta=.01)
        for k in ("yes","no","gap"):
            for name in ("difference","joint_diff"):
                self.assertAlmostEqual(a[k+"."+name]["beta"],-b[k+"."+name]["beta"])
                self.assertAlmostEqual(a[k+"."+name]["se"],b[k+"."+name]["se"])

    def test_common_unit(self):
        a=np.arange(101,dtype=float)
        values,levels=f.fixed(np.c_[a,a+4],a,np.array([25.,75.]))
        self.assertAlmostEqual(levels[1],values[75,0])
        self.assertAlmostEqual(levels[1],values[71,1])

    def test_all_markers_both_waves(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import patch
        rng=np.random.default_rng(1721)
        n=124
        a=rng.uniform(.001,.013,(n,3))
        b=rng.uniform(.001,.013,(n,3))
        b[111:]=np.nan
        r=SimpleNamespace(raw=a,sel=np.arange(n),g=np.arange(n)//3,d=np.arange(n)%2,
                          t=None,c=np.c_[np.ones(n),rng.normal(size=n)])
        meta={"form."+k:dict(percent=[.5*m,.9*m]) for k,m in zip(("T","RE","E"),(3,2,1))}
        codes={f.pair.ck.COOK:rng.integers(1,7,n)}
        panels={"pe_36:3":rng.normal(size=(n,2))}
        with (patch.object(f.p,"prepare"),patch.object(f.p,"result",return_value=dict(meta=meta)),
              patch.object(f.p,"write") as save,patch.object(f.p,"cohort",return_value=r),
              patch.object(f.pair.flank,"late",return_value=b),
              patch.object(f.pair.ck,"codes",return_value=codes),
              patch.object(f.pair.lip,"panels",return_value=panels),redirect_stdout(StringIO())):
            f.main()
        payload=save.call_args.args[1]
        self.assertEqual(len(payload["rows"]),504)
        self.assertEqual(payload["n"],111)
        self.assertEqual(set(payload["meta"]),{"T","RE","E"})
        self.assertEqual(sum("holm" in v for v in payload["rows"].values()),144)
