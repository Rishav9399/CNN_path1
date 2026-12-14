import pytest
import numpy as np
from src.layers.pooling import max_pool_2d, max_pool

"""
def test_fixture_execution(feature_map_2d):
    assert feature_map_2d.shape == (4, 4)
"""

def test_max_pool_2d(feature_map_2d):

    # Act: Execute the function
    actual = max_pool_2d(feature_map_2d, pool_size=2, stride=2)

    # Assert: Define and verify expected output
    expected = np.array([
        [6, 8],
        [9, 7]
    ])

    np.testing.assert_array_equal(actual, expected)

def test_max_pool_3d():

    feature_map = np.array([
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

    # Act: Execute the function
    actual = max_pool(feature_map, pool_size=2, stride=2)
    
    # Assert: Define and verify expected output
    expected = np.array([
        [
            [6, 60], [8, 80]
        ],
        [
            [9, 90], [7, 70]
        ]
    ])
    
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == (2, 2, 2)


def test_max_pool_2d_invalid_pool_size():
    
    feature_map = np.array([
        [1,  3,  2,  4],
        [5,  6,  7,  8],
        [9,  2,  1,  3],
        [4,  5,  6,  7]
    ])

    with pytest.raises(ValueError):
        max_pool_2d(feature_map, pool_size=0, stride=2)

def test_max_pool_2d_invalid_stride():

    feature_map = np.array([
        [1,  3,  2,  4],
        [5,  6,  7,  8],
        [9,  2,  1,  3],
        [4,  5,  6,  7]
    ])

    with pytest.raises(ValueError):
        max_pool_2d(feature_map, pool_size=2, stride=0)

def test_max_pool_2d_invalid_dimensions():

    feature_map = np.zeros((4, 4, 2))

    with pytest.raises(ValueError):
        max_pool_2d(feature_map, pool_size=2, stride=2)

def test_max_pool_3d_invalid_dimensions():

    feature_map = np.zeros((4, 4))

    with pytest.raises(ValueError):
        max_pool(feature_map, pool_size=2, stride=2)


def test_max_pool_3d_invalid_pool_size():
    
    feature_map = np.array([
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

    with pytest.raises(ValueError):
        max_pool(feature_map, pool_size=0, stride=2)

def test_max_pool_3d_invalid_stride():
    
    feature_map = np.array([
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

    with pytest.raises(ValueError):
        max_pool(feature_map, pool_size=2, stride=0)

def test_max_pool_2d_pool_size_too_large():

    feature_map = np.array([
            [1,  3,  2,  4],
            [5,  6,  7,  8],
            [9,  2,  1,  3],
            [4,  5,  6,  7]
        ])

    with pytest.raises(ValueError):
        max_pool_2d(feature_map, pool_size=5, stride=2)

def test_max_pool_3d_pool_size_too_large(feature_map_3d):
    
    with pytest.raises(ValueError):
        max_pool(feature_map_3d, pool_size=10, stride=2)

## PARAMETERIZATION ==> [ Run the same test logic against multiple inputs. ]
# We can reuse the function with different Inputs.
@pytest.mark.parametrize(
    "pool_size, stride",
    [
        (0, 2),
        (2, 0),
        (5, 2)
    ]
)
def test_invalid_pooling(feature_map_2d, pool_size, stride):

    with pytest.raises(ValueError):
        max_pool_2d(feature_map_2d, pool_size, stride)

@pytest.mark.parametrize(
    "pool_size, stride",
    [
        (0, 2),
        (2, 0),
        (5, 2)
    ]
)
def test_invalid_pooling_3d(feature_map_3d, pool_size, stride):

    with pytest.raises(ValueError):
            max_pool(feature_map_3d, pool_size, stride)


def test_max_pool_2d_window_equals_input(feature_map_2d):

   
    actual = max_pool_2d(feature_map_2d, pool_size=4, stride=1)
    expected = np.array([[9]])

    np.testing.assert_array_equal(actual, expected)

    assert actual.shape == (1, 1)

def test_max_pool_2d_pool_size_one(feature_map_2d):

   
    actual = max_pool_2d(feature_map_2d, pool_size=1, stride=1)
    expected = np.array([
        [1, 3, 2, 4],
        [5, 6, 7, 8],
        [9, 2, 1, 3],
        [4, 5, 6, 7]
    ])

    np.testing.assert_array_equal(actual, expected)

    assert actual.shape == (4, 4)
        