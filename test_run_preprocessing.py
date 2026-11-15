
import cv2
import matplotlib.pyplot as plt

from algorithms.preprocessing import (
    read_image,
    rotate_image,
    flip_image,
    resize_with_padding,
    adjust_brightness,
    adjust_contrast,
    to_grayscale,
    median_filter,
    gaussian_blur,
    bilateral_filter,
)

IMAGE_PATH = "original/test_city.png"

# Đọc ảnh gốc
original = read_image(IMAGE_PATH)

# Thực hiện các thao tác tiền xử lý
rotated = rotate_image(original, 90)
flipped = flip_image(original, "horizontal")
resized = resize_with_padding(original)

brighter = adjust_brightness(original, 40)
higher_contrast = adjust_contrast(original, 1.5)

grayscale = to_grayscale(original)

median = median_filter(original)
gaussian = gaussian_blur(original)
bilateral = bilateral_filter(original)

# Hàm chuyển ảnh BGR sang RGB để Matplotlib hiển thị đúng màu
def display_image(image):
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image

# Danh sách kết quả
images = [
    ("1. Original Image", original),
    ("2. Rotate 90", rotated),
    ("3. Flip Horizontal", flipped),
    ("4. Resize 512x512", resized),
    ("5. Increase Brightness", brighter),
    ("6. Increase Contrast", higher_contrast),
    ("7. Grayscale", grayscale),
    ("8. Median Filter", median),
    ("9. Gaussian Blur", gaussian),
    ("10. Bilateral Filter", bilateral),
]

# Hiển thị kết quả
plt.figure(figsize=(16, 12))

for index, (title, image) in enumerate(images):
    plt.subplot(3, 4, index + 1)

    if image.ndim == 2:
        plt.imshow(image, cmap="gray")
    else:
        plt.imshow(display_image(image))

    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()
