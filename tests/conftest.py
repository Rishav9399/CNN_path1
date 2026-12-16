"""
conftest.py: How to share fixtures across multiple test modules without importing them.
"""

import pytest
import numpy as np

@pytest.fixture
def feature_map_2d():
    return np.array([
        [1, 3, 2, 4],
        [5, 6, 7, 8],
        [9, 2, 1, 3],
        [4, 5, 6, 7]
    ])

@pytest.fixture
def feature_map_3d():
    return np.array([
            [
                [1, 10], [3, 30], [2, 20], [4, 40]
            ],
            [
                [5, 50], [6, 60], [7, 70], [8, 80]
            ],
            [
                [9, 90], [2, 20], [1, 10], [3, 30]
            ],
            [
                [4, 40], [5, 50], [6, 60], [7, 70]
            ]
        ])

@pytest.fixture
def feature_map_3d_back():
    return np.array([
        [[1, 10], [3, 30], [2, 20]],
        [[5, 50], [6, 60], [7, 70]],
        [[9, 90], [2, 20], [1, 10]]
    ])