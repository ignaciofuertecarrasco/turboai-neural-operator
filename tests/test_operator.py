"""Grid geometry, input channels and error metrics; the published numbers when the results are present."""
import json

import numpy as np
import pytest

from turboai_operator import RESULTS
from turboai_operator.train import rel_l2


def test_relative_l2_ignores_the_blade():
    true = np.ones((1, 4, 8, 8))
    pred = true.copy()
    mask = np.ones((1, 8, 8))
    mask[0, :4] = 0
    pred[:, :, :4] = 99.0                       # wrong values inside the blade do not count
    assert np.allclose(rel_l2(pred, true, mask), 0.0)


def test_signed_distance_of_a_circle():
    pytest.importorskip("turboai")
    from turboai_operator.grid import NX, NY, geometry_channels, grid_axes
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    circle = np.c_[0.02 + 0.005 * np.cos(t), 0.01 + 0.005 * np.sin(t)]
    sdf, mask = geometry_channels(circle[::-1])          # order of the points must not matter
    x, y = grid_axes()
    assert sdf.shape == (NY, NX) and mask.shape == (NY, NX)
    i, j = np.argmin(np.abs(y - 0.01)), np.argmin(np.abs(x - 0.02))
    assert mask[i, j] == 0 and sdf[i, j] < 0              # centre of the circle is inside
    assert mask[0, 0] == 1 and sdf[0, 0] > 0


@pytest.mark.skipif(not (RESULTS / "metrics.json").exists(), reason="results not present")
def test_published_metrics():
    m = json.loads((RESULTS / "metrics.json").read_text())
    assert m["test"]["n"] == 32 and m["ood"]["n"] == 16
    assert 0 < m["test"]["rel_l2"]["Mach"] < 0.5
