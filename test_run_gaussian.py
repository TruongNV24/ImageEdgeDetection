
import cv2
import matplotlib.pyplot as plt
import numpy as np

from algorithms.preprocessing import read_image, to_grayscale
from algorithms.gaussian import process_gaussian

IMAGE_PATH = "original/test_city.png"
D0 = 30

# Đọc và chuyển ảnh sang grayscale
image = read_image(IMAGE_PATH)
gray = to_grayscale(image)

# Chạy Gaussian High-Pass Filter
results = process_gaussian(gray, D0)

mask = results["gaussian_mask"]
filtered_spectrum = results["filtered_spectrum"]
result = results["result_image"]

# Hiển thị kết quả
plt.figure(figsize=(15, 9))

plt.subplot(2, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("1. Original Grayscale")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(mask, cmap="gray")
plt.title(f"2. Gaussian High-Pass Mask (D0={D0})")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(np.log1p(np.abs(filtered_spectrum)), cmap="gray")
plt.title("3. Filtered Frequency Spectrum")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(result, cmap="gray")
plt.title("4. Gaussian High-Pass Result")
plt.axis("off")

plt.tight_layout()
plt.show()
