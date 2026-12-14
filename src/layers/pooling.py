import numpy as np



def max_pool_2d(feature_map, pool_size = 2,stride = 2):

    if pool_size > feature_map.shape[0] or pool_size > feature_map.shape[1]:
        raise ValueError("Pool size cannot exceed the feature map dimensions.")

    if stride < 1:
        raise ValueError("Stride must be at least 1.")

    if pool_size < 1:
        raise ValueError("Pool size must be at least 1.")

    if feature_map.ndim != 2:
            raise ValueError("Expected a 2D feature map (height, width).")

    output_height = ( feature_map.shape[0] - pool_size ) // stride + 1
    output_width = ( feature_map.shape[1] - pool_size ) // stride + 1



    ## For the 2D Feature Map Implementation.
    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):

            start_row = i * stride
            start_col = j * stride

            region = feature_map[
                start_row : start_row + pool_size,
                start_col : start_col + pool_size
            ]

            output[i, j] = np.max(region)

    return output




def max_pool(feature_map, pool_size = 2, stride = 1):

    if pool_size > feature_map.shape[0] or pool_size > feature_map.shape[1]:
        raise ValueError("Pool size cannot exceed the feature map dimensions.")

    if stride < 1:
        raise ValueError("Stride must be at least 1.")

    if pool_size < 1:
        raise ValueError("Pool size must be at least 1.")

    if feature_map.ndim != 3:
        raise ValueError("Expected a 3D feature map (height, width, channels).")
    
    output_height = ( feature_map.shape[0] - pool_size ) // stride + 1
    output_width = ( feature_map.shape[1] - pool_size ) // stride + 1

    channels = feature_map.shape[2]

    ## For 3D Feature Map Implementation.
    output = np.zeros((output_height, output_width, channels))

    for i in range(output_height):
        for j in range(output_width):

            start_row = i * stride
            start_col = j * stride

            region = feature_map[
                start_row : start_row + pool_size,
                start_col : start_col + pool_size,
                :
            ]

            output[i, j, :] = np.max(region, axis=(0, 1))

    return output
