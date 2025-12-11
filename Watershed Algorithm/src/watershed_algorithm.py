import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
import os

# Dosya yolunu belirleme
script_dir = os.path.dirname(os.path.abspath(__file__))
# Resmin script dosyasına göre konumu (img klasöründe olduğunu varsayarak)
img_path = os.path.join(script_dir, "..", "img", "water_coins.jpg")

# 1. Resmi yükle
img = cv.imread(img_path)

# Hata kontrolü
if img is None:
    print(f"HATA: Resim bulunamadı! Lütfen şu yolu kontrol et: {img_path}")
    # Scripti burada durdurmak yerine örnek bir hata fırlatalım
    raise FileNotFoundError(f"Resim okunamadı: {img_path}")

# Orijinal resmin kopyasını alalım (En sonda göstermek için, çünkü img üzerine çizim yapacağız)
img_original = img.copy()

# Griye çevirme
img_gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# 2. Thresholding (Eşikleme) - Otsu Yöntemi
ret, thresh = cv.threshold(img_gray, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)

# 3. Gürültü Temizleme (Morphological Opening)
kernel = np.ones((3,3), np.uint8)
opening = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel, iterations=2)

# 4. Kesin Arka Planı Bulma (Sure Background)
sure_bg = cv.dilate(opening, kernel, iterations=3)

# 5. Kesin Ön Planı Bulma (Sure Foreground) - MESAFE DÖNÜŞÜMÜ
dist_transform = cv.distanceTransform(opening, cv.DIST_L2, 5)

# Eşikleme ile tepe noktaları (Merkezler)
ret, sure_fg = cv.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)

# 6. Bilinmeyen Bölgeyi Bulma
sure_fg = np.uint8(sure_fg)
unknown = cv.subtract(sure_bg, sure_fg)

# 7. Etiketleme (Marker Labeling)
ret, markers = cv.connectedComponents(sure_fg)

# Arka planı 1 yapalım
markers = markers + 1

# Bilinmeyen bölgeleri 0 yapalım
markers[unknown == 255] = 0

# 8. Watershed Algoritmasını Çalıştır
markers = cv.watershed(img, markers)

# Sınırları Kırmızı ile çiz
img[markers == -1] = [0, 0, 255]

# --- Görselleştirme ---
plt.figure(figsize=(15, 10))

titles = ['Orijinal', 'Binary (Eşiklenmiş)', 'Mesafe Dönüşümü', 'Sonuç (Ayrıştırılmış)']

# DÜZELTME BURADA YAPILDI:
# 1. Orijinal resmi diskten tekrar okumak yerine hafızadaki kopyayı (img_original) kullandık.
# 2. Renk dönüşümlerini düzelttik.
images = [
    cv.cvtColor(img_original, cv.COLOR_BGR2RGB), 
    thresh, 
    dist_transform, 
    cv.cvtColor(img, cv.COLOR_BGR2RGB)
]

for i in range(4):
    plt.subplot(2, 2, i+1)
    # DÜZELTME: 'img_gray' geçerli bir colormap değil, 'gray' olmalı.
    plt.imshow(images[i], cmap='gray' if i==1 or i==2 else None)
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()