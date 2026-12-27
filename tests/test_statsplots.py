import unittest

import numpy as np
from matplotlib import pyplot as plt

from plottery.statsplots import corner


class CornerTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(42)
        self.chains = [rng.normal(size=(2, n)) for n in (995, 199)]

    def test_unequal_chains(self):
        fig, diagonal, off = corner(
            self.chains, medians1d=False, percentiles1d=False, verbose=False
        )
        self.addCleanup(plt.close, fig)
        self.assertEqual(len(diagonal), 2)
        self.assertEqual(len(off), 1)
        for axis in diagonal:
            self.assertEqual(len(axis.lines), 2)

    def test_unequal_chains_with_likelihood_and_limits(self):
        fig, diagonal, _ = corner(
            self.chains,
            lnlike=[-np.sum(chain ** 2, axis=0) for chain in self.chains],
            limits=[(-2, 2), (-2, 2)],
            medians1d=False,
            percentiles1d=False,
            verbose=False,
        )
        self.addCleanup(plt.close, fig)
        for axis in diagonal:
            self.assertEqual(len(axis.lines), 4)
            for line in axis.lines:
                self.assertTrue(np.isfinite(line.get_ydata()).all())
