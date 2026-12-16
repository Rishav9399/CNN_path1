import pytest
import numpy as np
from src.layers.pooling import max_pool_2d, max_pool, max_pool_2d_backward, max_pool_3d_backward

def test_max_pool_2d(feature_map_2d):

    # Act: Execute the function
    actual, _ = max_pool_2d(feature_map_2d, pool_size=2, stride=2)

    # Assert: Define and verify expected output
    expected = np.array([
        [6, 8],
        [9, 7]
    ])

    np.testing.assert_array_equal(actual, expected)

def test_max_pool_3d(feature_map_3d):

    # Act: Execute the function
    actual, _ = max_pool(feature_map_3d, pool_size=2, stride=2)
    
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

def test_max_pool_2d_invalid_dimensions():

    feature_map = np.zeros((4, 4, 2))

    with pytest.raises(ValueError):
        max_pool_2d(feature_map, pool_size=2, stride=2)

def test_max_pool_3d_invalid_dimensions():

    feature_map = np.zeros((4, 4))

    with pytest.raises(ValueError):
        max_pool(feature_map, pool_size=2, stride=2)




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

   
    actual, _ = max_pool_2d(feature_map_2d, pool_size=4, stride=1)
    expected = np.array([[9]])

    np.testing.assert_array_equal(actual, expected)

    assert actual.shape == (1, 1)

def test_max_pool_2d_pool_size_one(feature_map_2d):

   
    actual, _ = max_pool_2d(feature_map_2d, pool_size=1, stride=1)
    expected = np.array([
        [1, 3, 2, 4],
        [5, 6, 7, 8],
        [9, 2, 1, 3],
        [4, 5, 6, 7]
    ])

    np.testing.assert_array_equal(actual, expected)

    assert actual.shape == (4, 4)

def test_max_pool_2d_overlapping_windows():

    feature_map = np.array([
        [1,  3,  2],
        [5,  6,  7],
        [9,  2,  1]
    ])

    actual, _ = max_pool_2d(feature_map, pool_size=2, stride=1)
    expected = np.array([
        [6, 7],
        [9, 7]
    ])

    np.testing.assert_array_equal(actual, expected)

    assert actual.shape == (2, 2)

def test_max_pool_2d_backward_non_overlapping(feature_map_2d):

    dL_doutput = np.array([
        [10, 20],
        [30, 40]
    ])

    _ , max_positions = max_pool_2d(
    feature_map_2d,
    pool_size=2,
    stride=2
    )

    actual = max_pool_2d_backward(
        dL_doutput,
        max_positions,
        input_shape=feature_map_2d.shape
    )

    expected = np.array([
        [0,  0,  0,  0],
        [0, 10,  0, 20],
        [30, 0,  0,  0],
        [0,  0,  0, 40]
    ])

    np.testing.assert_array_equal(actual, expected)

def test_max_pool_2d_backward_overlapping():

    feature_map = np.array([
        [1, 3, 2],
        [5, 6, 7],
        [9, 2, 1]
    ])

    dL_doutput = np.array([
        [10, 20],
        [30, 40]
    ])

    _, max_positions = max_pool_2d(
        feature_map,
        pool_size=2,
        stride=1
    )

    actual = max_pool_2d_backward(
        dL_doutput,
        max_positions,
        input_shape=feature_map.shape
    )

    expected = np.array([
        [0,  0,  0],
        [0, 10, 60],
        [30, 0,  0]
    ])

    np.testing.assert_array_equal(actual, expected)

def test_max_pool_2d_backward_tied_maximum():

    feature_map = np.array([
        [5, 5],
        [1, 2]
    ])

    dL_doutput = np.array([
        [10]
    ])

    _, max_positions = max_pool_2d(
        feature_map,
        pool_size=2,
        stride=1
    )

    actual = max_pool_2d_backward(
        dL_doutput,
        max_positions,
        input_shape=feature_map.shape
    )

    expected = np.array([
        [10, 0],
        [ 0, 0]
    ])

    expected_positions = np.array([[[0, 0]]])

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(max_positions, expected_positions)

def test_max_pool_3d_max_positions():

    feature_map = np.array([
        [[1, 10], [3, 30], [2, 20]],
        [[5, 50], [6, 60], [7, 70]],
        [[9, 90], [2, 20], [1, 10]]
    ])

    _, actual_max_pos = max_pool(
        feature_map,
        pool_size=2,
        stride=1
    )

    expected_positions = np.array([
        [
            [[1, 1], [1, 1]],
            [[1, 2], [1, 2]]
        ],
        [
            [[2, 0], [2, 0]],
            [[1, 2], [1, 2]]
        ]
    ])

    assert actual_max_pos.shape == (2, 2, 2, 2)

    np.testing.assert_array_equal(actual_max_pos, expected_positions)

def test_max_pool_3d_backward_non_overlapping(feature_map_3d_back):

    dL_doutput = np.array([
        [[10, 100]]
    ])
    _ , max_positions = max_pool(
    feature_map_3d_back,
    pool_size=2,
    stride=2
    )

    actual = max_pool_3d_backward(
        dL_doutput,
        max_positions,
        input_shape=feature_map_3d_back.shape
    )

    expected = np.array([
        [[0, 0], [0, 0], [0, 0]],
        [[0, 0], [10, 100], [0, 0]],
        [[0, 0], [0, 0], [0, 0]]
    ])

    np.testing.assert_array_equal(actual, expected)


def test_max_pool_3d_backward_overlapping(feature_map_3d_back):

    dL_doutput = np.array([
        [[10, 100], [20, 200]],
        [[30, 300], [40, 400]]
    ])

    _, max_positions = max_pool(
        feature_map_3d_back,
        pool_size=2,
        stride=1
    )

    actual = max_pool_3d_backward(
        dL_doutput,
        max_positions,
        input_shape=feature_map_3d_back.shape
    )

    expected = np.array([
        [
            [0, 0],
            [0, 0],
            [0, 0]
        ],
        [
            [0, 0],
            [10, 100],
            [60, 600]
        ],
        [
            [30, 300],
            [0, 0],
            [0, 0]
        ]
    ])

    np.testing.assert_array_equal(actual, expected)
