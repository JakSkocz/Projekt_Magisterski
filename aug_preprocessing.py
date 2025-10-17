"""
aug_preprocessing.py

Pipeline do wstępnego przetwarzania sygnału MIT‑BIH z augmentacją danych.

1. Wczytuje segmenty i etykiety (używając wfdb i oryginalnego preprocessingu).
2. Definiuje funkcje augmentacyjne (jitter, scaling, time_shift).
3. Nadpisuje klasy mniejsze do rozmiaru klasy największej (oversampling).
4. Zapisuje wyniki: segments_aug.npy, labels_aug.npy.

Użycie:
    python3 aug_preprocessing.py --data_dir path/to/data --output_dir path/to/data
"""

import os
import numpy as np
import wfdb
from collections import Counter
import argparse

def extract_labeled_segments(signal, annotation, fs=360, window_ms=250, valid_labels=None):
    """Wyciąga okna wokół każdego załamka z zadanymi etykietami."""
    half_w = int((window_ms / 1000) * fs // 2)
    segs, labs = [], []
    for sym, samp in zip(annotation.symbol, annotation.sample):
        if valid_labels and sym not in valid_labels:
            continue
        if samp - half_w < 0 or samp + half_w >= len(signal):
            continue
        segs.append(signal[samp-half_w : samp+half_w+1])
        labs.append(sym)
    return np.array(segs), labs

# --- Augmentacje sygnału ---
def jitter(x, sigma=0.01):
    """Dodaje biały szum o odchyleniu sigma * std(x)."""
    return x + np.random.normal(0, sigma * np.std(x), size=x.shape)

def scaling(x, sigma=0.1):
    """Losowe skalowanie amplitudy sygnału."""
    factor = np.random.normal(1.0, sigma)
    return x * factor

def time_shift(x, shift_max=0.1):
    """Cykliczne przesunięcie sygnału o ± shift_max * długość segmentu."""
    max_shift = int(shift_max * len(x))
    shift = np.random.randint(-max_shift, max_shift)
    return np.roll(x, shift)

def augment_one(x):
    """Zastosuj losowo 1–3 transformacje augmentacyjne."""
    funcs = [jitter, scaling, time_shift]
    np.random.shuffle(funcs)
    y = x.copy()
    for f in funcs[: np.random.randint(1,4)]:
        y = f(y)
    return y

def oversample_segments(segments, labels, target_per_class):
    """
    Oversampling: dla każdej klasy generuje dodatkowe próbki
    aż do target_per_class, używając augment_one().
    """
    by_label = {}
    for x, y in zip(segments, labels):
        by_label.setdefault(y, []).append(x)
    
    out_segs, out_labs = [], []
    for lbl, group in by_label.items():
        n = len(group)
        out_segs.extend(group)
        out_labs.extend([lbl]*n)
        # ile wygenerować
        to_create = max(0, target_per_class - n)
        for _ in range(to_create):
            orig = group[np.random.randint(n)]
            out_segs.append(augment_one(orig))
            out_labs.append(lbl)
    return np.stack(out_segs), out_labs

def load_all_records(data_dir, valid_labels):
    """Wczytuje wszystkie rekordy MIT‑BIH z katalogu data_dir."""
    all_segs, all_labs = [], []
    for f in os.listdir(data_dir):
        if not f.endswith(".hea"): continue
        rec = f[:-4]
        try:
            r = wfdb.rdrecord(os.path.join(data_dir, rec))
            a = wfdb.rdann(os.path.join(data_dir, rec), 'atr')
        except Exception as e:
            print(f"  ! Błąd wczytania {rec}: {e}")
            continue
        segs, labs = extract_labeled_segments(r.p_signal[:,0], a, fs=r.fs, valid_labels=valid_labels)
        all_segs.append(segs)
        all_labs.extend(labs)
        print(f"Przetworzono {rec}: {segs.shape[0]} próbek")
    if not all_segs:
        raise RuntimeError("Brak segmentów!")
    return np.concatenate(all_segs, axis=0), all_labs

def main(args):
    valid = ["N","L","R","V","A"]
    # 1) Wczytaj i zbierz oryginalne segmenty
    segs, labs = load_all_records(args.data_dir, valid)
    cnt = Counter(labs)
    maxcnt = max(cnt.values())
    print("Rozkład oryginalny:", cnt)
    print("Cel oversamplingu:", maxcnt, "na klasę")
    # 2) Oversample
    segs_aug, labs_aug = oversample_segments(segs, labs, maxcnt)
    cnt2 = Counter(labs_aug)
    print("Rozkład po augmentacji:", cnt2)
    # 3) Zapisz pliki
    os.makedirs(args.output_dir, exist_ok=True)
    np.save(os.path.join(args.output_dir, "segments_aug.npy"), segs_aug)
    np.save(os.path.join(args.output_dir, "labels_aug.npy"), np.array(labs_aug))
    print("Zapisano segments_aug.npy i labels_aug.npy w", args.output_dir)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",    type=str, required=True, help="Ścieżka do katalogu z plikami MIT‑BIH")
    p.add_argument("--output_dir",  type=str, required=True, help="Gdzie zapisać wyniki augmentacji")
    main(p.parse_args())