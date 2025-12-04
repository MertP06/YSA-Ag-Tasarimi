import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_turev(a):
    return a * (1 - a)

X = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
], dtype=float)

Y = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

ogrenme_hizi = 0.1
tekrar = 5000

try:
    giris = input("Gizli katmandaki nöron sayısı (örnek: 7): ").strip()
    gizli = int(giris) if giris != "" else 7
    if gizli <= 0:
        gizli = 7
except:
    gizli = 7

ornek_sayisi, giris_sayisi = X.shape
cikis_sayisi = Y.shape[1]

rng = np.random.default_rng()
W1 = rng.normal(0, 0.5, size=(giris_sayisi, gizli)) * 0.1
W2 = rng.normal(0, 0.5, size=(gizli, cikis_sayisi)) * 0.1

for _ in range(tekrar):
    toplam_hata = 0
    for i in range(ornek_sayisi):
        x = X[i]
        hedef = Y[i]

        z1 = x @ W1
        a1 = sigmoid(z1)
        z2 = a1 @ W2
        y = sigmoid(z2)

        hata = hedef - y
        toplam_hata += 0.5 * np.sum(hata ** 2)

        delta2 = hata * sigmoid_turev(y)
        delta1 = (W2 @ delta2) * sigmoid_turev(a1)

        W2 += np.outer(a1, delta2) * ogrenme_hizi
        W1 += np.outer(x, delta1) * ogrenme_hizi

print(f"\nToplam Hata: {toplam_hata:.6f}")
print(f"Gizli Nöron Sayısı: {gizli}\n")

def tahmin_et(x):
    a1 = sigmoid(x @ W1)
    y = sigmoid(a1 @ W2)
    return y

print("Girdi | Hedef | Çıktı (≈) | Tahmin")
print("-" * 48)
for i in range(ornek_sayisi):
    y_tahmin = tahmin_et(X[i])
    tahmin = (y_tahmin >= 0.5).astype(int)
    print(f"{X[i]} -> {Y[i]} -> {np.round(y_tahmin, 3)} -> {tahmin}")

def ag_ciz(girdi, gizli, cikti):
    plt.figure(figsize=(5, 4))
    plt.title("Ağ Yapısı")
    plt.axis("off")

    x1, x2, x3 = 0.2, 0.5, 0.8
    y1 = np.linspace(0.2, 0.8, girdi)
    y2 = np.linspace(0.2, 0.8, gizli)
    y3 = np.linspace(0.2, 0.8, cikti)

    for yi in y1:
        for yh in y2:
            plt.plot([x1, x2], [yi, yh], color="blue", linewidth=0.6)
    for yh in y2:
        for yo in y3:
            plt.plot([x2, x3], [yh, yo], color="blue", linewidth=0.6)

    plt.scatter([x1]*girdi, y1, s=120, color="blue")
    plt.scatter([x2]*gizli, y2, s=120, color="blue")
    plt.scatter([x3]*cikti, y3, s=120, color="blue")

    plt.show()

print("\nAğ yapısı çiziliyor...")
ag_ciz(giris_sayisi, gizli, cikis_sayisi)
