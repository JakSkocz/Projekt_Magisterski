import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
import joblib
from sklearn.model_selection import StratifiedKFold
from collections import Counter

# List of N values and corresponding feature file paths
def load_features(N_values, feature_template="data/ahd_features_aug_N{N}.npy"):
    data = {}
    for N in N_values:
        features = np.load(feature_template.format(N=N))
        data[N] = features
    return data

# --- Oversampling functions from neural network CV script ---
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
        y_aug.extend([lbl] * len(group))
        for _ in range(max_n - len(group)):
            orig = group[np.random.randint(len(group))]
            X_aug.append(augment_one(orig))
            y_aug.append(lbl)
    return np.stack(X_aug), np.array(y_aug)

# Load labels
labels = np.load("data/labels_aug.npy")

# Define ML models to evaluate
models = {
    'LogisticRegression': LogisticRegression(max_iter=1000),
    'SVM_RBF': SVC(kernel='rbf', probability=True),
    'RandomForest': RandomForestClassifier(),
    #'XGBoost': xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

# Create output directory
os.makedirs("results/confusion_matrices", exist_ok=True)
os.makedirs("results/predictions", exist_ok=True)
os.makedirs("results/models", exist_ok=True)

# Experiment settings
N_values = [3, 5, 7]
results = []

# Load features for all N
feature_sets = load_features(N_values)

from sklearn.preprocessing import LabelEncoder
labels_raw = np.load("data/labels_aug.npy")
le = LabelEncoder().fit(labels_raw)
label_names = le.classes_

for N, X in feature_sets.items():
    print(f"\n### Eksperyment dla N={N} z 5-fold Stratified CV ###")
    # Prepare storage for aggregated confusion matrices
    agg_preds = {model_name: {'y_true': [], 'y_pred': []} for model_name in models}
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_idx, test_idx) in enumerate(kf.split(X, labels), 1):
        print(f"\n--- Fold {fold} ---")
        X_train_raw, X_test_raw = X[train_idx], X[test_idx]
        y_train_raw, y_test_raw = labels[train_idx], labels[test_idx]

        # Oversampling tylko na zbiorze treningowym
        X_train_aug, y_train_aug = oversample_fold(X_train_raw, y_train_raw)
        print("Po augmentacji – rozkład klas:", Counter(y_train_aug))

        # Skalowanie
        scaler = StandardScaler().fit(X_train_aug)
        X_train_scaled = scaler.transform(X_train_aug)
        X_test_scaled  = scaler.transform(X_test_raw)

        for model_name, model in models.items():
            print(f"Trening modelu: {model_name}")
            model.fit(X_train_scaled, y_train_aug)
            y_pred = model.predict(X_test_scaled)

            # Collect for aggregated confusion matrix
            agg_preds[model_name]['y_true'].extend(y_test_raw.tolist())
            agg_preds[model_name]['y_pred'].extend(y_pred.tolist())

            # Metryki
            acc = accuracy_score(y_test_raw, y_pred)
            print(f"  Fold {fold} accuracy: {acc:.4f}")
            print(classification_report(y_test_raw, y_pred, target_names=label_names))

            # Zapisywanie wyników i modeli
            np.save(f"results/predictions/y_pred_N{N}_{model_name}_fold{fold}.npy", y_pred)
            np.save(f"results/predictions/y_test_N{N}_{model_name}_fold{fold}.npy", y_test_raw)
            joblib.dump(model, f"results/models/model_N{N}_{model_name}_fold{fold}.pkl")

            results.append({
                'N': N,
                'Model': model_name,
                'Fold': fold,
                'Accuracy': acc,
                'F1_macro': f1_score(y_test_raw, y_pred, average='macro')
            })
    # Generate and save aggregated confusion matrices across all folds
    for model_name in models:
        y_true_all = agg_preds[model_name]['y_true']
        y_pred_all = agg_preds[model_name]['y_pred']
        cm = confusion_matrix(y_true_all, y_pred_all)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=label_names, yticklabels=label_names)
        plt.title(f"Macierz pomyłek (agregowana z 5 foldów) - N={N} - {model_name}")
        plt.xlabel("Predykowana etykieta")
        plt.ylabel("Prawdziwa etykieta")
        cm_path = f"results/confusion_matrices/cm_agg_N{N}_{model_name}.png"
        plt.savefig(cm_path)
        plt.close()

    # Summary metrics for each model
    for model_name in models:
        accs = [r['Accuracy'] for r in results if r['N']==N and r['Model']==model_name]
        mean_acc = np.mean(accs)
        std_acc  = np.std(accs)
        print(f"\nŚrednia accuracy dla {model_name}: {mean_acc:.4f} ± {std_acc:.4f}")

# Save results to CSV
df_results = pd.DataFrame(results)
df_results.to_csv('ml_experiment_results.csv', index=False)
print("\nEksperyment zakończony. Wyniki zapisane do ml_experiment_results.csv.")