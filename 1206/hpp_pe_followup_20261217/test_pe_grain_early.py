import unittest
import numpy as np
import pe_grain_early as f
from test_item_indirect import cohort


def studies(n,rng):
    data=cohort(n,rng)
    data["x"]=data["q"][:,:3]+rng.normal(size=(n,3))*.5+3.
    data["y36"]=data["y"]+rng.normal(size=(n,2))
    data["q"][::8,1]=np.nan
    return data


class Calibration(unittest.TestCase):
    def test_q_only(self):
        rng=np.random.default_rng(1712)
        s,t,v=[studies(n,rng) for n in (810,130,556)]
        t["y36"][:4]=np.nan
        checks=f.validate(s,t,v)
        self.assertGreater(checks["external"]["tilt"]["r"],.7)
        raw=f.learn(s,t)
        swapped=f.learn(dict(s,d=1.-s["d"],m=np.zeros_like(s["m"])),t)
        np.testing.assert_allclose(raw,swapped)
        rot=f.rotate(raw)
        np.testing.assert_allclose(rot[:,1]/2-rot[:,0],raw[:,0])
        obs=f.evaluate(s,t)
        self.assertEqual(len(obs),24)
        self.assertEqual(set(obs),set(f.evaluate(s,t,rng)))
        z=f.p.io.dosage(t["m"][:,0])
        y=f.p.series(f.p.scaled(t["y"]))["change"]
        result=f.gc.serum.contrast(t["c"],raw,z,t["d"],y,t["g"])[0]["swap"]
        self.assertAlmostEqual(obs["PE.change.triad.fixed"],result["beta"])
