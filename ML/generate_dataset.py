"""
generate_dataset.py — ButaWarna.AI
Dataset berbasis distribusi prevalensi real (Birch, 2012):
  - Normal      : 91% populasi
  - Protanopia  : 1%  populasi  
  - Deuteranopia: 5%  populasi
  - Tritanopia  : 0.5% populasi

Referensi:
  Birch J. (2012). Worldwide prevalence of red-green color deficiency.
  Journal of the Optical Society of America A, 29(3), 313-320.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# Distribusi real berdasarkan Birch (2012)
TOTAL   = 5000
DIST    = {0: 0.91, 1: 0.01, 2: 0.05, 3: 0.005}
SAMPLES = {k: max(50, int(v * TOTAL)) for k, v in DIST.items()}

print("Distribusi sampel (berbasis Birch 2012):")
for k, v in SAMPLES.items():
    labels = ["Normal", "Protanopia", "Deuteranopia", "Tritanopia"]
    print(f"  {labels[k]}: {v} sampel ({DIST[k]*100:.1f}%)")

def generate_responses(label, n):
    """
    Simulasi pola jawaban 25 soal berdasarkan karakteristik
    defisiensi warna secara klinis.
    
    Soal 0-9  : plate merah (sensitif protanopia)
    Soal 10-19: plate hijau (sensitif deuteranopia)
    Soal 20-24: plate biru-kuning (sensitif tritanopia)
    """
    data = []
    for _ in range(n):
        responses = np.ones(25, dtype=int)

        if label == 0:  # Normal - error acak sangat sedikit
            n_err = np.random.choice([0,0,0,1,1,2], p=[0.4,0.3,0.1,0.1,0.05,0.05])
            if n_err > 0:
                responses[np.random.choice(25, n_err, replace=False)] = 0

        elif label == 1:  # Protanopia - gagal di soal merah
            # Soal merah: gagal 6-10 dari 10
            err_red = np.random.choice(range(0,10), np.random.randint(6,10), replace=False)
            responses[err_red] = 0
            # Soal lain: sedikit error
            err_other = np.random.choice(range(10,25), np.random.randint(0,2), replace=False)
            responses[err_other] = 0

        elif label == 2:  # Deuteranopia - gagal di soal hijau
            # Soal hijau: gagal 6-10 dari 10
            err_grn = np.random.choice(range(10,20), np.random.randint(6,10), replace=False)
            responses[err_grn] = 0
            # Soal lain: sedikit error
            err_other = np.random.choice(list(range(0,10))+list(range(20,25)),
                                          np.random.randint(0,2), replace=False)
            responses[err_other] = 0

        elif label == 3:  # Tritanopia - gagal di soal biru-kuning
            # Soal biru-kuning: gagal 3-5 dari 5
            err_blu = np.random.choice(range(20,25), np.random.randint(3,5), replace=False)
            responses[err_blu] = 0
            # Soal lain: sedikit error
            err_other = np.random.choice(range(0,20), np.random.randint(0,2), replace=False)
            responses[err_other] = 0

        data.append(responses)
    return np.array(data)


rows = []
for label, n in SAMPLES.items():
    responses = generate_responses(label, n)
    for r in responses:
        rows.append(list(r) + [label])

columns = [f"soal_{i+1}" for i in range(25)] + ["label"]
df = pd.DataFrame(rows, columns=columns)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

import os
os.makedirs("dataset", exist_ok=True)
df.to_csv("dataset/colorblind_dataset.csv", index=False)

print(f"\nTotal dataset: {len(df)} baris")
print("\nDistribusi final:")
labels = ["Normal", "Protanopia", "Deuteranopia", "Tritanopia"]
for i, label in enumerate(labels):
    count = (df["label"] == i).sum()
    print(f"  {label}: {count} ({count/len(df)*100:.1f}%)")