
import cv2
import matplotlib.pyplot as plt

from algorithms.preprocessing import read_image, to_grayscale
from algorithms.fourier import process_fourier

# Đọc ảnh
image = read_image("original/test_city.png")

# Chuyển sang ảnh xám
gray = to_grayscale(image)

# Thực hiện Fourier 2D
results = process_fourier(gray)

# Lấy kết quả
magnitude = results["magnitude_spectrum"]
reconstructed = results["reconstructed_image"]

# Hiển thị kết quả
plt.figure(figsize=(12, 8))

plt.subplot(1, 3, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Grayscale")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(magnitude, cmap="gray")
plt.title("Fourier Magnitude Spectrum")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(reconstructed, cmap="gray")
plt.title("Reconstructed Image")
plt.axis("off")

plt.tight_layout()
plt.show()
