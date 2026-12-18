"""Analyse hoe 'onbekend' de testliganden zijn en hoe goed het model daar presteert.

Voor elk testligand wordt de maximale Tanimoto-similariteit met de trainingsset
berekend. Daarmee kun je (1) de strengheid van de split meten, (2) de fouten van
het model groeperen per similariteitsbin en (3) vergelijken met een eenvoudige
kNN-baseline.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import DataStructs
from sklearn.metrics import mean_squared_error
from model_gridsearch import binary_fingerprint_generator, smiles_list, Y, train_idx, test_idx, prediction


def max_sim_and_knn(fps, y, train_idx, test_idx, k=5):
    """Maximale similariteit met train en kNN-voorspelling per testligand.

    Parameters
    ----------
    fps : list of rdkit ExplicitBitVect
        Binaire fingerprints van ALLE liganden (zelfde volgorde als y).
    y : array-like
        Doelwaarden (bijv. koff) van alle liganden.
    train_idx, test_idx : array-like of int
        Indexen van de train- en testliganden.
    k : int
        Aantal buren voor de kNN-baseline.

    Returns
    -------
    max_sim : numpy.ndarray
        Hoogste Tanimoto-similariteit van elk testligand met een trainingsligand.
    knn_pred : numpy.ndarray
        Voorspelling van de kNN-baseline: gemiddelde van de k meest vergelijkbare
        trainingsliganden, gewogen met hun similariteit.
    """
    y = np.asarray(y, dtype=float)
    train_fps = [fps[i] for i in train_idx]
    y_train = y[np.asarray(train_idx)]

    max_sim, knn_pred = [], []
    for i in test_idx:
        sims = np.array(DataStructs.BulkTanimotoSimilarity(fps[i], train_fps))
        top = np.argsort(sims)[-k:]
        max_sim.append(sims.max())
        knn_pred.append(np.average(y_train[top], weights=sims[top] + 1e-8))
    return np.array(max_sim), np.array(knn_pred)


def similarity_summary(max_sim):
    """Samenvatting van de verdeling van de test-train-similariteit."""
    summary = {
        "n_test": len(max_sim),
        "mediaan": np.median(max_sim),
        "p05": np.percentile(max_sim, 5),
        "p95": np.percentile(max_sim, 95),
        "aandeel_boven_0.4": np.mean(max_sim > 0.4),
        "aandeel_boven_0.5": np.mean(max_sim > 0.5),
        "aandeel_boven_0.7": np.mean(max_sim > 0.7),
    }
    return pd.Series(summary).round(3)


def binned_performance(y_true, y_pred, max_sim, y_knn=None,
                       bins=(0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01), min_n=10):
    """RMSE per bin van de maximale similariteit met de trainingsset.

    Bins met minder dan `min_n` liganden krijgen NaN, omdat een RMSE op zo'n
    kleine groep weinig zegt.
    """
    y_true = np.asarray(y_true, dtype=float)
    df = pd.DataFrame({"y": y_true, "model": np.asarray(y_pred, dtype=float),
                       "sim": max_sim})
    if y_knn is not None:
        df["knn"] = y_knn
    df["bin"] = pd.cut(df["sim"], bins=list(bins), right=False)

    rows = []
    for b, g in df.groupby("bin", observed=False):
        row = {"similariteitsbin": str(b), "n": len(g)}
        enough = len(g) >= min_n
        row["rmse_model"] = (np.sqrt(mean_squared_error(g.y, g.model)) if enough else np.nan)
        if y_knn is not None:
            row["rmse_knn"] = (np.sqrt(mean_squared_error(g.y, g.knn)) if enough else np.nan)
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def plot_similarity_analysis(max_sim, table, out_png="similarity_analysis.png"):
    """Links: histogram van de similariteit. Rechts: RMSE per bin (model vs kNN)."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

    ax[0].hist(max_sim, bins=30, range=(0, 1), color="tab:blue")
    ax[0].axvline(np.median(max_sim), color="k", ls="--",
                  label=f"mediaan = {np.median(max_sim):.2f}")
    ax[0].set(xlabel="Max. Tanimoto-similariteit met trainingsset",
              ylabel="Aantal testliganden", title="Hoe onbekend zijn de testliganden?")
    ax[0].legend()

    x = np.arange(len(table))
    width = 0.38
    ax[1].bar(x - width / 2, table["rmse_model"], width, label="Model")
    if "rmse_knn" in table:
        ax[1].bar(x + width / 2, table["rmse_knn"], width, label="kNN-baseline")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([f"{b}\n(n={n})" for b, n in
                           zip(table["similariteitsbin"], table["n"])], fontsize=7)
    ax[1].set(ylabel="RMSE", title="Prestatie per similariteitsbin")
    ax[1].legend()

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    return out_png

fps = binary_fingerprint_generator(smiles_list)          # jouw bestaande functie
max_sim, knn_pred = max_sim_and_knn(fps, Y, train_idx, test_idx)

print(similarity_summary(max_sim))
table = binned_performance(Y[test_idx], prediction, max_sim, y_knn=knn_pred)
print(table.to_string(index=False))
plot_similarity_analysis(max_sim, table, f"similarity_seed{j}.png")
