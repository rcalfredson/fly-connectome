import numpy as np
import pandas as pd

from fly_connectome.home_vector.analysis.fc2_source_patterns import measure, references, windows


def test_crosswise_excludes_reverse_straight_and_stationary():
    data = dict(controls=np.array([[[0., 1., 0.], [0., 1., 0.], [0., 0., 0.]]]),
                targets=np.array([[[-2., 0.], [0., 2.], [0., 2.]]]),
                decoded=np.zeros((1, 3, 2)), time_s=np.array([5., 6., 7.]))
    refs = references(data)
    masks = dict(windows("rotated_paths", data, [{"history": "102"}], refs))
    np.testing.assert_array_equal(masks["crosswise"], [[False, True, False]])
    assert np.isnan(refs["decoded"]).all()
    assert np.isnan(refs["reverse"][0, 2])


def test_reverse_bump_and_absent_drive():
    cells = pd.DataFrame(dict(spatial_preferred_deg=[0, 90, 180, 270], type="FC2A"))
    pattern = np.array([[[0., 1., 2., 1.], [0., 0., 0., 0.]]])
    refs = dict(reverse=np.full((1, 2), -180.), home=np.full((1, 2), 90.))
    row, = measure(pattern, cells, refs, {"all": np.ones((1, 2), bool)})
    assert row["directional_samples"] == 1
    np.testing.assert_allclose([row["reverse_error_deg"], row["home_error_deg"]], [0., 90.], atol=1e-9)
