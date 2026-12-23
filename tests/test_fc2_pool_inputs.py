import numpy as np
import pandas as pd
import pytest

from fly_connectome.home_vector.analysis.fc2_feedforward_replay import pool_inputs


@pytest.mark.parametrize("mode, targets", [
    ("relay", {"hDeltaH"}),
    ("fc2", {"FC2A", "FC2B"}),
    ("both", {"hDeltaH", "FC2A", "FC2B"}),
])
def test_pool_inputs(mode, targets):
    edges = pd.DataFrame(dict(
        target_type=["hDeltaH", "FC2A", "FC2B"] * 2,
        contacts=[1, 10, 4, 1789, 40, 6],
        effective_weight=[8., 18., 27.] * 2,
    ))
    edges["denominator"] = edges.contacts / edges.effective_weight
    result = pool_inputs(edges, mode)
    for target, group in result.groupby("target_type"):
        original = edges.loc[group.index]
        if target in targets:
            assert group.denominator.nunique() == 1
            np.testing.assert_allclose(group.effective_weight, group.contacts / group.denominator)
            assert group.effective_weight.sum() == pytest.approx(original.effective_weight.sum())
        else:
            pd.testing.assert_frame_equal(group, original)
