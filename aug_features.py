"""
aug_features.py

Ekstrakcja cech Adaptive Hermite Decomposition (AHD) z uprzednio
augumentowanych segmentów.

1. Wczytuje segments_aug.npy (katalog data/).
2. Dopasowuje model AHD do każdego segmentu.
3. Zapisuje cechy w ahd_features_aug.npy.
"""

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import hermite
import argparse
import time

def adaptive_hermite_model(t, a, t0, *coeffs):
    N = len(coeffs)
    res = np.zeros_like(t)
    for n in range(N):
        Hn = hermite(n)
        x = a * (t - t0)
        res += coeffs[n] * Hn(x) * np.exp(-x**2 / 2)
    return res

def adaptive_hermite_decomposition(segment, t, N=5):
    """Zwraca parametry [a, t0, c0...c_{N-1}] dla jednego segmentu."""
    init = [1.0, np.mean(t)] + [0.5]*N
    bnds = ([0.1, t[0]] + [-10]*N, [10.0, t[-1]] + [10]*N)
    popt, _ = curve_fit(adaptive_hermite_model, t, segment,
                        p0=init, bounds=bnds, maxfev=5000)
    return popt

def extract_ahd_features(segments, N=5):
    num, L = segments.shape
    t = np.linspace(0,1,L)
    feats = np.zeros((num, 2+N))
    for i, seg in enumerate(segments):
        try:
            feats[i] = adaptive_hermite_decomposition(seg, t, N=N)
        except Exception as e:
            print(f"  ! Błąd dekompozycji segmentu {i}: {e}")
            feats[i] = np.zeros(2+N)
    return feats

def main(args):
    start_time = time.time()
    segments = np.load(args.input)
    print("Wczytano odstępy:", segments.shape)
    feats = extract_ahd_features(segments, N=args.N)
    print("Wyekstrahowano cechy:", feats.shape)
    np.save(args.output, feats)
    print("Zapisano cechy w", args.output)
    elapsed = time.time() - start_time
    print(f"Czas przetwarzania: {elapsed:.2f} sekundy")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input",  type=str, default="data/segments_aug.npy",
                   help="Plik .npy z augmentowanymi segmentami")
    p.add_argument("--output", type=str, default="data/ahd_features_aug.npy",
                   help="Gdzie zapisać wyekstrahowane cechy")
    p.add_argument("--N",      type=int, default=None,
                   help="Liczba funkcji Hermite’a (jeśli nie podano lub <= 0, wykonaj batch)")

    args = p.parse_args()

    if args.N is not None and args.N > 0:
        main(args)
    else:
        Ns = [9]
        for N in Ns:
            print(f"\n>>> Ekstrakcja dla N={N}")
            args_N = argparse.Namespace(
                input=args.input,
                output=f"data/ahd_features_aug_N{N}.npy",
                N=N
            )
            main(args_N)