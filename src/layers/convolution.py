"""
import numpy as np

2D convolution layer implementation.

def convolution(image, kernel, stride=1, padding=0):
    
    Perform 2D valid cross-correlation.

    Parameters:
        image: 2D grayscale NumPy array
        kernel: 2D filter NumPy array

    Returns:
        2D output feature map


    image_height, image_width, image_channels = image.shape
    kernel_height, kernel_width, kernel_channels = kernel.shape

    if image_channels != kernel_channels:
        raise ValueError("Image and kernel must have same number of channels.")

    if stride < 1:
        raise ValueError("Stride must be at least 1.")

    if padding < 0:
        raise ValueError("Padding cannot be negative.")

    padded_image = np.pad(
        image,
        ((padding, padding), (padding, padding), (0, 0)),
        mode="constant"
    )

    if kernel_height > padded_image.shape[0] or kernel_width > padded_image.shape[1]:
        raise ValueError("Kernel size must be smaller than or equal to the image size.")

    output_height = (padded_image.shape[0] - kernel_height ) // stride + 1
    output_width = (padded_image.shape[1] - kernel_width ) // stride + 1
    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):

            start_row = i * stride
            start_col = j * stride

            region = padded_image[
                start_row : start_row + kernel.shape[0],
                start_col : start_col + kernel.shape[1],
                :
            ]

            # Perform element-wise multipliction and summation of results.
            result = np.sum(region * kernel)
            output[i, j] = result

    return output
"""

# Implementing the Convolution Lyer for multiplr filters and RGB channels. 
# The convolution function is designed to handle 3D inputs (height, width, channels),
# and 3D kernels (height, width, channels). 
# It performs a valid cross-correlation operation,
# which means that the kernel is slid over the input image without padding, 
# and the output feature map is generated based on the overlapping regions. 

import numpy as np

def convolution(image, filters, biases, stride=1, padding=0):
    """
    Perform 2D convolution on a multi-channel image with multiple filters.

    Parameters:
        image: 3D NumPy array (height, width, channels)
        filters: 4D NumPy array (num_filters, filter_height, filter_width, channels)
        stride: int, the step size for sliding the filter
        padding: int, the number of pixels to pad around the image

    Returns:
        3D output feature map (output_height, output_width, num_filters)
    """

    image_height, image_width, image_channels = image.shape
    number_of_filters, filter_height, filter_width, filter_channels = filters.shape

    if biases.shape != (number_of_filters,):
        raise ValueError("Biases must contain one value per filter.")

    if image_channels != filter_channels:
        raise ValueError("Image and filters must have same number of channels.")

    if stride < 1:
        raise ValueError("Stride must be at least 1.")

    if padding < 0:
        raise ValueError("Padding cannot be negative.")

    if filter_height > image_height + 2 * padding or filter_width > image_width + 2 * padding:
        raise ValueError("Kernel size must be smaller than or equal to the image size.")

    # Add padding to the image

    padded_image = np.pad(
        image,
        ((padding, padding), (padding, padding), (0, 0)),
        mode="constant"
    )

    output_height = ( padded_image.shape[0] - filter_height ) // stride + 1
    output_width = ( padded_image.shape[1] - filter_width ) // stride + 1
    output = np.zeros((output_height, output_width, number_of_filters))

    for filterIndex in range(number_of_filters):

        # Select filter and bias once per filter.
        current_filter = filters[filterIndex]
        current_bias = biases[filterIndex]

        for i in range(output_height):
            for j in range(output_width):

                start_row = i * stride
                start_col = j * stride

                region = padded_image[
                    start_row : start_row + filter_height,
                    start_col : start_col + filter_width,
                    : 
                ]

                result = np.sum(region * current_filter) + current_bias
                output[i, j, filterIndex] = result

    return output
