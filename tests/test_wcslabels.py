import unittest
from unittest.mock import Mock, patch

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FormatStrFormatter

from plottery import astroplots


class WCSLabelsTest(unittest.TestCase):
    def setUp(self):
        self.figure = Figure()
        FigureCanvasAgg(self.figure)
        self.ax = self.figure.subplots()
        for axis in (self.ax.xaxis, self.ax.yaxis):
            axis.set_minor_locator(FixedLocator([0.5]))
            axis.set_minor_formatter(FormatStrFormatter("%.1f"))

    def draw_labels(self, **kwargs):
        # One major tick per axis, without requiring the optional astLib.
        wcs = Mock()
        wcs.pix2wcs.side_effect = wcs.wcs2pix.side_effect = lambda x, y: (x, y)
        with patch.object(astroplots, "astCoords", create=True) as coords:
            coords.hms2decimal.return_value = coords.dms2decimal.return_value = 1
            coords.decimal2hms.return_value = coords.decimal2dms.return_value = "00:00:01"
            astroplots.wcslabels(wcs, (0, 2), (0, 2), ax=self.ax, **kwargs)
        self.figure.canvas.draw()

    def assert_colors(self, tick, label, frame):
        for axis in (self.ax.xaxis, self.ax.yaxis):
            for marks in (axis.get_major_ticks(), axis.get_minor_ticks()):
                self.assertTrue(marks)
                for mark in marks:
                    edge = mark.tick1line.get_markeredgecolor()
                    self.assertEqual(to_rgba(edge), to_rgba(tick))
                    self.assertEqual(to_rgba(mark.label1.get_color()), to_rgba(label))
        for spine in self.ax.spines.values():
            self.assertEqual(spine.get_edgecolor(), to_rgba(frame))

    def test_default_colors(self):
        self.draw_labels()
        self.assert_colors("w", "k", "w")

    def test_independent_colors(self):
        self.draw_labels(tick_color="red", label_color="blue", axes_color="green")
        self.assert_colors("red", "blue", "green")

    def test_frame_follows_ticks(self):
        self.draw_labels(tick_color="orange")
        self.assert_colors("orange", "k", "orange")

    def test_common_color(self):
        self.draw_labels(color="navy")
        self.assert_colors("navy", "navy", "navy")

    def test_common_color_overrides_individual_colors(self):
        self.draw_labels(color="navy", tick_color="r", label_color="b", axes_color="g")
        self.assert_colors("navy", "navy", "navy")
