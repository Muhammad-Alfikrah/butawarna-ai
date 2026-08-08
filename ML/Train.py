"""
train.py
Melatih model klasifikasi buta warna dari dataset Ishihara.
Output: model.pkl (siap dipakai di backend FastAPI)
"""

import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)


# 1. Load Dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "colorblind_dataset.csv"
)

df = pd.read_csv(DATASET_PATH)

X = df.drop("label", axis=1).values
y = df["label"].values

LABEL_NAMES = {
    0: "Normal",
    1: "Protanopia (Buta Warna Merah)",
    2: "Deuteranopia (Buta Warna Hijau)",
    3: "Tritanopia (Buta Warna Biru-Kuning)"
}

print(f"Dataset berhasil dimuat: {len(df)} data")


# 2. Split Data


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Train: {len(X_train)}")
print(f"Test : {len(X_test)}")


# 3. Training Model


model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

print("Model selesai dilatih!")


# 4. Evaluasi


y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)

print(f"\nAkurasi: {acc * 100:.2f}%\n")

print("Classification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=list(LABEL_NAMES.values())
    )
)

# 5. Confusion Matrix


cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=list(LABEL_NAMES.values()),
    yticklabels=list(LABEL_NAMES.values())
)

plt.title("Confusion Matrix — ButaWarna.AI")
plt.ylabel("Aktual")
plt.xlabel("Prediksi")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

CM_PATH = os.path.join(
    BASE_DIR,
    "confusion_matrix.png"
)

plt.savefig(CM_PATH, dpi=150)

print(f"Confusion matrix disimpan: {CM_PATH}")


# 6. Simpan Model

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model.pkl"
)

LABEL_PATH = os.path.join(
    BASE_DIR,
    "label_names.pkl"
)

joblib.dump(model, MODEL_PATH)
joblib.dump(LABEL_NAMES, LABEL_PATH)

print(f"Model disimpan: {MODEL_PATH}")
print(f"Label disimpan: {LABEL_PATH}")