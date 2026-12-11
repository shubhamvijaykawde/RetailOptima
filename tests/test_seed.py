import random

import numpy as np

from retailoptima.utils.seed import set_seed


def test_set_seed_is_reproducible():
    a = set_seed(7).normal(size=3)
    py_a = random.random()
    b = set_seed(7).normal(size=3)
    py_b = random.random()
    np.testing.assert_array_equal(a, b)
    assert py_a == py_b
