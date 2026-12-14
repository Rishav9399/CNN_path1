import numpy as np

print(f"Our CNN project has started!")

image  = np.array([
    [10, 20, 30, 40],
    [50, 60, 70, 80],
    [90, 100, 110, 120],
    [130, 140, 150, 160]
])

print("Image:")
print(image)

print(f"\nImage Shape: {image.shape}")
print(f"Numpy Version: {np.__version__}")
print(f"Dimentions: {image.ndim}")
print(f"Data Type: {image.dtype}")
print(f"Total Pixels: {image.size}")


image2 = np.zeros((2, 2, 3), dtype=np.uint8)
# np.zeros creates an array filled with zeros.
# uint8 : {0 <= pixels <= 255 } --> RANGE OF PIXELS

print(f"Image2:\n{image2}")
print(f"Shape: {image2.shape}")


# Now lets Modify the image2 array with actual channels.
image2[0, 0] = [255, 0, 0]     # Red
image2[0, 1] = [0, 255, 0]     # Green
image2[1, 0] = [0, 0, 255]     # Blue
image2[1, 1] = [255, 255, 255] # White

print(f"\nModified Image2:\n{image2}")

print("Complete pixel:", image2[0, 0])
print("Red channel:", image2[0, 0, 0])
print("Green channel:", image2[0, 0, 1])
print("Blue channel:", image2[0, 0, 2])


image3 = np.zeros((5, 5, 3))

pixel = image3[2, 3]  # Accessing the pixel at row 2, column 3
print(pixel)
print(pixel.shape)
