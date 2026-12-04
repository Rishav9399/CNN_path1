import numpy as np

# Creating a 5X5 grayscale image using numpy array
image = np.array([
    [10, 20, 30, 40, 50],
    [10, 20, 30, 40, 50],
    [10, 20, 30, 40, 50],
    [10, 20, 30, 40, 50],
    [10, 20, 30, 40, 50]
])

image2 = np.array([
    [10, 10, 10, 200, 200],
    [10, 10, 10, 200, 200],
    [10, 10, 10, 200, 200],
    [10, 10, 10, 200, 200],
    [10, 10, 10, 200, 200]
])

print(f"Input image: {image}")
print(f"Image shape: {image.shape}")
print(f"Input image 2: {image2}")
print(f"Image 2 shape: {image2.shape}")

# Creating a Kernel (Filter) --> Sobel X Kernel. [Horizontal Intensity Variation]
# Specifically moves from let to right moving across columns.
# It detects edge perpendicular anvd gets a vertical edge.
kernel = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

print(f"Kernel: {kernel}")

def convolution(image, kernel):

    output_height = image.shape[0] - kernel.shape[0] + 1
    output_width = image.shape[1] - kernel.shape[1] + 1
    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):
            # We clip the region wheere the kernel is currntly sliding over the image.
            region = image[
                i : i + kernel.shape[0],
                j : j + kernel.shape[1]
            ]
            # We keep the element-wise multiplication and then summation of that region.
            result = np.sum(region * kernel)
            # Store the results inside the output array at the corrsponding location.
            output[i][j] = result

    return output


output1 = convolution(image, kernel)
print(f"Output1: {output1}")


output2 = convolution(image2, kernel)
print(f"Output2: {output2}")


## We can just implement ReLu just on small piece of this array here. 
# Then see whether its working or not and then we can just see and check its implementation:

values = np.array([
    [-760, 0, 80, 760, -20]
])

relu_values = np.maximum(0, values)
print(f"ReLU_ Values: {relu_values}")

