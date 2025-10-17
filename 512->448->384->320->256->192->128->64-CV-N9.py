"""
aug_model_cv.py

Cross walidacja (Stratified K Fold) dla modelu trenowanego na augmentowanych cechach AHD.

1. Wczytujemy ahd_features_aug.npy i labels_aug.npy.
2. Dzielimy na K foldów ze stratifikacją.
3. Dla każdego folda:
   a) Oversampling tylko na zbiorze treningowym,
   b) Skalowanie (StandardScaler) tren test oddzielnie,
   c) Budowa i trenowanie modelu Keras z EarlyStopping,
   d) Ewaluacja na foldzie walidacyjnym.
4. Wyświetlamy accuracy i inne metryki dla każdego folda oraz średnią i odchylenie.
"""

import numpy as np
from collections import Counter
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# --- Funkcja do budowy modelu ---
def build_model(input_dim, num_classes):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(512, activation='relu'),
        Dropout(0.1),
        Dense(448, activation='relu'),
        Dropout(0.1),
        Dense(384, activation='relu'),
        Dropout(0.1),
        Dense(320, activation='relu'),
        Dropout(0.1),
        Dense(256, activation='relu'),
        Dropout(0.1),
        Dense(192, activation='relu'),
        Dropout(0.1),
        Dense(128, activation='relu'),
        Dropout(0.1),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# --- Oversampling (jak w aug_preprocessing) ---
def augment_one(x):
    """Prosta funkcja augmentacji – jitter, scaling, shift."""
    funcs = [
        lambda v: v + np.random.normal(0, 0.01*np.std(v), size=v.shape),
        lambda v: v * np.random.normal(1.0, 0.1),
        lambda v: np.roll(v, np.random.randint(-len(v)//10, len(v)//10))
    ]
    np.random.shuffle(funcs)
    y = x.copy()
    for f in funcs[:np.random.randint(1,4)]:
        y = f(y)
    return y

def oversample_fold(X_fold, y_fold):
    """Oversampling tren test: dopasuj do max klasy w X_fold."""
    by_label = {}
    for x, y in zip(X_fold, y_fold):
        by_label.setdefault(y, []).append(x)
    max_n = max(len(v) for v in by_label.values())
    X_aug, y_aug = [], []
    for lbl, group in by_label.items():
        X_aug.extend(group)
        y_aug.extend([lbl]*len(group))
        for _ in range(max_n - len(group)):
            orig = group[np.random.randint(len(group))]
            X_aug.append(augment_one(orig))
            y_aug.append(lbl)
    return np.stack(X_aug), np.array(y_aug)

def main():
    # 1) Wczytanie danych
    X = np.load("data/ahd_features_aug_N9.npy")
    raw_labels = np.load("data/labels_aug.npy")
    y = LabelEncoder().fit_transform(raw_labels)
    n_classes = len(np.unique(y))

    # 2) Przygotowanie K fold
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accs = []

    all_y_true = []
    all_y_pred = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
        print(f"\n--- Fold {fold} ---")
        X_train_raw, X_val_raw = X[train_idx], X[val_idx]
        y_train,      y_val      = y[train_idx], y[val_idx]
        
        # 3a) Oversampling tylko na zbiorze treningowym
        X_train_aug, y_train_aug = oversample_fold(X_train_raw, y_train)
        print("Po augmentacji – rozkład klas:", Counter(y_train_aug))
        
        # 3b) Skalowanie
        scaler = StandardScaler().fit(X_train_aug)
        X_tr = scaler.transform(X_train_aug)
        X_va = scaler.transform(X_val_raw)
        
        # 3c) Budowa i trenowanie modelu
        model = build_model(X_tr.shape[1], n_classes)
        es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        model.fit(
            X_tr, y_train_aug,
            validation_data=(X_va, y_val),
            epochs=100,
            batch_size=32,
            callbacks=[es],
            verbose=1
        )
        # Save the trained model and scaler for this fold
        model.save(f"saved_metrics/saved_models/aug_model-N9-dropout01-512->448->384->320->256->192->128->64-fold{fold}.keras")
        joblib.dump(scaler, f"saved_metrics/saved_scalers/aug_scaler-N9-dropout01-512->448->384->320->256->192->128->64-fold{fold}.save")
        print(f"Saved model and scaler for fold {fold}")
        
        # 3d) Ewaluacja
        y_pred = np.argmax(model.predict(X_va), axis=1)
        acc = accuracy_score(y_val, y_pred)
        print(f"  Fold {fold} accuracy: {acc:.4f}")
        print(classification_report(y_val, y_pred, target_names=LabelEncoder().fit(raw_labels).classes_))
        all_y_true.extend(y_val.tolist())
        all_y_pred.extend(y_pred.tolist())
        fold_accs.append(acc)
    
    # 4) Podsumowanie
    mean_acc = np.mean(fold_accs)
    std_acc  = np.std(fold_accs)
    print(f"\nŚrednia accuracy: {mean_acc:.4f} ± {std_acc:.4f}")

    # Confusion matrix aggregated over all folds
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=np.unique(raw_labels),
                yticklabels=np.unique(raw_labels))
    plt.xlabel("Predykowana etykieta")
    plt.ylabel("Prawdziwa etykieta")
    plt.title("Macierz pomyłek (agregowana z 5 foldów)")
    cm_path = "results/confusion_matrix_N9-dropout01-512->448->384->320->256->192->128->64-CV.png"
    plt.savefig(cm_path)
    plt.close()

if __name__ == "__main__":
    main()
