import numpy as np
import cv2
import matplotlib.pyplot as plt

# 1. Resmi Yükle ve Hazırla
resim = cv2.imread("ornek_resim.jpg")
# OpenCV renkleri BGR okur, biz RGB'ye ve Gri'ye çevirelim
resim_rgb = cv2.cvtColor(resim, cv2.COLOR_BGR2RGB)
resim_gri = cv2.cvtColor(resim, cv2.COLOR_BGR2GRAY)

# 2. Matematiksel Filtreyi Tanımla (Kenar Bulucu - Laplacian)
filtre = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])

# Resim boyutlarını al
yukseklik, genislik = resim_gri.shape

# Sonuçları saklayacağımız boş matrisler (Kenarlar kırpılacağı için -2 yaptık)
konvolusyon_sonucu = np.zeros((yukseklik - 2, genislik - 2))

# 3. Konvolüsyon İşlemi (Matris Çarpımı) - HAM MATEMATİK
for i in range(yukseklik - 2):
    for j in range(genislik - 2):
        bolge = resim_gri[i : i + 3, j : j + 3]
        carpim = bolge * filtre
        konvolusyon_sonucu[i, j] = np.sum(carpim)

# Negatif değerleri pozitife çevir (Görselleştirmek için)
mutlak_sonuc = np.abs(konvolusyon_sonucu)

# 4. Renklendirme ve Maskeleme İşlemi
esik_degeri = 150  # Hangi şiddetteki kenarları boyayalım?
maske = mutlak_sonuc > esik_degeri

# Orijinal resmin boyutunu konvolüsyon sonucuna eşitlemek için kırpıyoruz
sonuc_gorseli = resim_rgb[1:-1, 1:-1].copy()

# Maskenin denk geldiği yerleri PEMBE (R:255, G:0, B:255) yap
sonuc_gorseli[maske] = [255, 0, 255]

# 5. Görselleştirme (Yan Yana Çizim)
plt.figure(figsize=(14, 7))

# SOL TARAF: Ham Konvolüsyon Çıktısı
plt.subplot(1, 2, 1)
plt.imshow(mutlak_sonuc, cmap="gray")  # cmap='gray' ile gri tonlamalı gösteriyoruz
plt.title("1. Adım: Ham Konvolüsyon Çıktısı\n(Bilgisayarın Gördüğü Matematik)")
plt.axis("off")  # Eksen sayılarını gizle

# SAĞ TARAF: Renklendirilmiş Sonuç
plt.subplot(1, 2, 2)
plt.imshow(sonuc_gorseli)
plt.title("2. Adım: Eşikleme ve Renklendirme\n(Bizim Gördüğümüz Sonuç)")
plt.axis("off")

plt.show()
