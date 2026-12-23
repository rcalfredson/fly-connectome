import numpy as np

from fly_connectome.home_vector.analysis.fc2_pool_attribution import contributions


def test_interaction_shared_across_switch_orders():
    # A alone saves 2 degrees, B alone costs 1, and together they save 7.
    table = contributions(np.array([20., 18., 21., 13.]), ["A", "B"])
    np.testing.assert_allclose(table.alone_gain, [2., -1.])
    np.testing.assert_allclose(table.last_gain, [8., 5.])
    np.testing.assert_allclose(table.shapley_gain, [5., 2.])
