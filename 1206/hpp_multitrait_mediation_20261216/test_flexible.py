"""The held-out family's outcomes must not affect its nuisance predictions."""
import unittest

import numpy as np

from flexible import fold_ids, residuals


class Flexible(unittest.TestCase):
    def test_predictions_out_of_group(self):
        g = np.arange(440)//2
        rng = np.random.default_rng(193)
        c = rng.normal(size=(len(g), 3))
        v = c**2+rng.normal(size=c.shape)
        ix = fold_ids(g, 51)
        np.testing.assert_array_equal(ix[::2], ix[1::2])
        old = residuals(c, v, g, 51)
        altered = v.copy()
        altered[ix == 0] += 5.
        new = residuals(c, altered, g, 51)
        for k in old:
            np.testing.assert_allclose((altered-new[k])[ix == 0], (v-old[k])[ix == 0], atol=1.e-9)


if __name__ == "__main__":
    unittest.main()
