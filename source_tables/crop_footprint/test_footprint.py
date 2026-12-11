"""Run with python3 -B -m unittest -v test_footprint from this directory."""
from math import cos, radians, sin, sqrt
import unittest

from audit_footprint import audit


class FootprintTests(unittest.TestCase):
    def measure(self, affine, width=200, height=160, along_axis="rows"):
        return audit(width, height, affine, along_axis, (32, 40), 0.01, 0.1)

    def test_rotated_metric_grid(self):
        t = radians(37)
        result = self.measure((.2*cos(t), .2*sin(t), 500000, .2*sin(t), -.2*cos(t), 3200000))
        self.assertTrue(result["pass"])
        self.assertAlmostEqual(result["row_extent_m"], 32)
        self.assertAlmostEqual(result["column_extent_m"], 40)

    def test_rotated_unequal_pixel_steps(self):
        t = radians(37)
        affine = (.4*cos(t), .2*sin(t), 0, .4*sin(t), -.2*cos(t), 0)
        self.assertTrue(self.measure(affine, width=100)["pass"])
        result = self.measure(affine)
        self.assertFalse(result["pass"])
        self.assertAlmostEqual(result["across_error_m"], 40)

    def test_swapped_along_axis(self):
        self.assertTrue(self.measure((.2, 0, 0, 0, -.2, 0), 160, 200, "columns")["pass"])

    def test_shear_can_preserve_both_edge_lengths(self):
        result = self.measure((.2, .1, 0, 0, sqrt(.03), 0))
        self.assertTrue(result["lengths_pass"])
        self.assertFalse(result["pass"])

    def test_native_ida_spacing(self):
        step = 0.02498187546957728
        result = self.measure((step, 0, 0, 0, -step, 0))
        self.assertAlmostEqual(result["along_m"], 3.997100075132365)
        self.assertFalse(result["pass"])

    def test_invalid_geometry(self):
        for affine in [(0, 0, 0, 0, 0, 0), (1, 1, 0, 1, 1, 0), (float("nan"), 0, 0, 0, 1, 0)]:
            with self.assertRaises(ValueError):
                self.measure(affine)
