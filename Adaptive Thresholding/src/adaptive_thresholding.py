import cv2 as cv
import os
import matplotlib.pyplot as plt

script_dir = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.join(script_dir, "..", "img", "car.jpg")

img = cv.imread(img_path)

if img is None:
    raise FileNotFoundError("Resim yüklenemedi!")

print("ORJİNAL:", img.shape)

scale_percent = 10   # TEST İÇİN %10 YAPIYORUZ

width = int(img.shape[1] * scale_percent / 100)
height = int(img.shape[0] * scale_percent / 100)
dim = (width, height)

img_resized = cv.resize(img, dim, interpolation=cv.INTER_AREA)
gray_image = cv.cvtColor(img_resized, cv.COLOR_BGR2GRAY)

def show_image(img, title):
    plt.imshow(img, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()

show_image(gray_image, "Original Grayscale Image")

thresh_mean = cv.adaptiveThreshold(
    gray_image, 255,
    cv.ADAPTIVE_THRESH_MEAN_C,
    cv.THRESH_BINARY,
    199, 5
)
show_image(thresh_mean, "Adaptive Mean Thresholding")

thresh_gauss = cv.adaptiveThreshold(
    gray_image, 255,
    cv.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv.THRESH_BINARY,
    199, 5
)
show_image(thresh_gauss, "Adaptive Gaussian Thresholding")