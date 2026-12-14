"""
conftest.py: How to share fixtures across multiple test modules without importing them.
"""

import pytest
import numpy as np

@pytest.fixture
def feature_map_2d():
    print("Creating 2D feature map")
    return np.array([
        [1, 3, 2, 4],
        [5, 6, 7, 8],
        [9, 2, 1, 3],
        [4, 5, 6, 7]
    ])