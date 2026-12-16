import numpy as np
from typing import List, Tuple

## MAX_POOLING OPERATION FOR 2D.
def max_pool_2d(feature_map, pool_size = 2,stride = 2):

    if feature_map.ndim != 2:
        raise ValueError("Expected a 2D feature map (height, width).")

    if pool_size < 1:
        raise ValueError("Pool size must be at least 1.")

    if stride < 1:
        raise ValueError("Stride must be at least 1.")

    if pool_size > feature_map.shape[0] or pool_size > feature_map.shape[1]:
        raise ValueError("Pool size cannot exceed the feature map dimensions.")


    output_height = ( feature_map.shape[0] - pool_size ) // stride + 1
    output_width = ( feature_map.shape[1] - pool_size ) // stride + 1

    # Max Position Array.
    max_positions = np.zeros(
        (output_height, output_width, 2),
        dtype=np.int32
    )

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

            local_flattened_max = np.argmax(region)

            local_max_position = np.unravel_index(local_flattened_max, region.shape)

            local_row, local_col = local_max_position

            global_row = start_row + local_row
            global_col = start_col + local_col

            max_positions[i, j] = global_row, global_col

    return output, max_positions

## MAX_POOLING OPERATION FOR 3D.
def max_pool(feature_map, pool_size = 2, stride = 1):

    if feature_map.ndim != 3:
        raise ValueError("Expected a 3D feature map (height, width, channels).")

    if pool_size < 1:
        raise ValueError("Pool size must be at least 1.")

    if stride < 1:
        raise ValueError("Stride must be at least 1.")

    if pool_size > feature_map.shape[0] or pool_size > feature_map.shape[1]:
        raise ValueError("Pool size cannot exceed the feature map dimensions.")
    
    output_height = ( feature_map.shape[0] - pool_size ) // stride + 1
    output_width = ( feature_map.shape[1] - pool_size ) // stride + 1

    channels = feature_map.shape[2]

    # Max-Position Array.
    max_positions = np.zeros(
        (output_height, output_width, channels, 2),
        dtype=np.int32
    )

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

            ## Now we also return the max_positions too.
            # we have to iterate over channels seperaytely here.
            for channel in range(channels):

                channel_region = region[
                    :,
                    :,
                    channel
                ]

                flattened_local_channel_region = np.argmax(channel_region)

                max_local_channel_region = np.unravel_index(flattened_local_channel_region, channel_region.shape)

                local_row, local_col = max_local_channel_region

                global_row = start_row + local_row
                global_col = start_col + local_col

                max_positions[i, j, channel] = global_row, global_col


    return output, max_positions

## [ FORWARD_CACHE ==> BACKWARD-GRADIENT ] 2D WORKFLOW.
def max_pool_2d_backward(dL_doutput, max_positions, input_shape) -> List[int]:

    gradient_array = np.zeros(input_shape)

    output_height = (dL_doutput.shape[0])
    output_width = (dL_doutput.shape[1])

    for i in range(output_height):
        for j in range(output_width):
            # [ += ] -> for the overlapping cases where Gradiuent will be added if the input position is same.

            # gradient_array[tuple(max_positions[i, j])] += dL_doutput[i, j]

            global_row, global_col = max_positions[i, j]
            gradient_array[global_row, global_col] += dL_doutput[i, j]

    return gradient_array


## Check If the 2D pooling working correctly as i added the 
feature_map = np.array([
    [1, 3, 2],
    [5, 6, 7],
    [9, 2, 1]
])

pooled_output, max_positions = max_pool_2d(
    feature_map,
    pool_size=2,
    stride=1
)

print("Pooled output:\n", pooled_output)
print("Global max positions:\n", max_positions)

## ## [ FORWARD_CACHE ==> BACKWARD-GRADIENT ] 3D WORKFLOW.
def max_pool_3d_backward(dL_doutput, max_positions, input_shape) -> List[int]:

    gradient_array = np.zeros(input_shape)

    output_height = (dL_doutput.shape[0])
    output_width = (dL_doutput.shape[1])
    channels = (dL_doutput.shape[2])

    for i in range(output_height):
        for j in range(output_width):
            for channel in range(channels):
                # [ += ] -> for the overlapping cases where Gradiuent will be added if the input position is same.

                # gradient_array[tuple(max_positions[i, j])] += dL_doutput[i, j]

                global_row, global_col = max_positions[i, j, channel]
                gradient_array[global_row, global_col, channel] += dL_doutput[i, j, channel]

    return gradient_array
