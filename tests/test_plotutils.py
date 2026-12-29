"""Regression tests for colorscale's opacity handling."""

import numpy as np
from matplotlib.colors import ListedColormap

from plottery.plotutils import colorscale


def test_alpha_keeps_rgb_and_normalization():
    values = [1, 10, 100]
    original, _ = colorscale(array=values, log=True)
    colors, mappable = colorscale(array=values, log=True, alpha=0.25)

    np.testing.assert_allclose(colors[:, :3], original[:, :3])
    np.testing.assert_allclose(colors[:, 3], 0.25)
    np.testing.assert_allclose(mappable.to_rgba(values), original)


def test_alpha_zero_for_regular_samples():
    colors, _ = colorscale(n=4, alpha=0)
    np.testing.assert_array_equal(colors[:, 3], np.zeros(4))


def test_default_preserves_listed_colormap_opacity():
    cmap = ListedColormap([(1, 0, 0, 0.2), (0, 0, 1, 0.8)])
    default, _ = colorscale(n=2, cmap=cmap)
    overridden, _ = colorscale(n=2, cmap=cmap, alpha=0.5)

    np.testing.assert_allclose(default[:, 3], [0.2, 0.8])
    np.testing.assert_allclose(overridden[:, 3], 0.5)
    np.testing.assert_allclose(cmap([0., 1.]), default)
