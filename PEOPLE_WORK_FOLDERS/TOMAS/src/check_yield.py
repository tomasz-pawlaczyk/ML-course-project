"""
Eksploracyjna analiza danych (EDA) zbioru semiconductor_yield_forecasting_data.csv.

Uruchomienie (plik .py w tym samym folderze co .csv):
    python yield_eda.py

Wyniki:
    - raport tekstowy w konsoli i w pliku eda_output/eda_report.txt
    - wykresy w folderze eda_output/
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # zapis wykresów do plików, bez okien
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.feature_selection import mutual_info_regression
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "semiconductor_yield_forecasting_data.csv"
OUT_DIR = BASE_DIR / "eda_output"
OUT_DIR.mkdir(exist_ok=True)

TARGET = "yield"
ID_COLS = ["lot_id", "wafer_id"]
CAT_COLS = ["product_type", "technology_node", "etch_tool",
            "litho_tool", "deposition_tool", "implant_tool"]
PROCESS = ["etch_rate", "pressure", "temperature", "exposure_time",
           "focus_offset", "dose", "deposition_rate", "implant_energy",
           "tilt_angle"]
METROLOGY = ["thickness_uniformity", "critical_dimension",
             "oxide_thickness", "resistivity"]
DEFECTS = ["defect_count", "defect_density"]
ELECTRICAL = ["vth", "leakage_current", "resistance"]
NUM_COLS = PROCESS + METROLOGY + DEFECTS + ELECTRICAL


class Tee:
    """Wypisuje jednocześnie na konsolę i do pliku."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main():
    report = open(OUT_DIR / "eda_report.txt", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, report)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda v: f"{v:.4g}")

    df = pd.read_csv(CSV_PATH)

    # ------------------------------------------------------------------
    section("1. Podstawowe informacje")
    print("Kształt:", df.shape)
    print("\nTypy kolumn:")
    print(df.dtypes.to_string())
    missing = [c for c in [TARGET] + ID_COLS + CAT_COLS + NUM_COLS
               if c not in df.columns]
    extra = [c for c in df.columns
             if c not in [TARGET, "process_date"] + ID_COLS + CAT_COLS + NUM_COLS]
    print("\nOczekiwane kolumny, których brak:", missing or "brak")
    print("Nieoczekiwane kolumny:", extra or "brak")

    # ------------------------------------------------------------------
    section("2. Braki, duplikaty, zakresy")
    na = df.isna().sum()
    print("Braki danych (tylko kolumny z brakami):")
    print(na[na > 0].to_string() if na.sum() else "brak braków")
    print("\nPełne duplikaty wierszy:", df.duplicated().sum())
    print("Duplikaty (lot_id, wafer_id):",
          df.duplicated(subset=ID_COLS).sum())
    print("\nStatystyki opisowe zmiennych liczbowych:")
    print(df[NUM_COLS + [TARGET]].describe().T.to_string())
    neg = (df[NUM_COLS + [TARGET]] < 0).sum()
    print("\nKolumny z wartościami ujemnymi:",
          neg[neg > 0].to_dict() or "brak")
    print("Yield poza [0, 1]:",
          int(((df[TARGET] < 0) | (df[TARGET] > 1)).sum()))

    # ------------------------------------------------------------------
    section("3. Kształt rozkładów (skośność, kurtoza)")
    shape = pd.DataFrame({
        "skew": df[NUM_COLS + [TARGET]].skew(),
        "kurtosis": df[NUM_COLS + [TARGET]].kurt(),
    }).sort_values("skew", key=abs, ascending=False)
    print(shape.to_string())
    print("\n|skew| > 1 sugeruje transformację (np. log).")

    # ------------------------------------------------------------------
    section("4. Zmienne kategoryczne i struktura lotów")
    for c in CAT_COLS:
        print(f"\n{c}:")
        print(df[c].value_counts().to_string())
    print("\nLiczba lotów:", df["lot_id"].nunique())
    print("Wafle na lot:", df.groupby("lot_id").size().value_counts().to_dict())
    const_in_lot = {c: bool((df.groupby("lot_id")[c].nunique() == 1).all())
                    for c in CAT_COLS + ["process_date"] + NUM_COLS}
    print("\nKolumny stałe w obrębie każdego lotu:",
          [c for c, v in const_in_lot.items() if v])
    print("Kolumny zmienne w obrębie lotu:",
          [c for c, v in const_in_lot.items() if not v])
    combos = df.drop_duplicates("lot_id")[CAT_COLS].value_counts()
    print("\nUnikalne kombinacje kategorii (na poziomie lotów):", len(combos))

    # ------------------------------------------------------------------
    section("5. Jak dużą część zmienności yield wyjaśnia sam lot?")
    lot_mean = df.groupby("lot_id")[TARGET].transform("mean")
    eta2 = lot_mean.var() / df[TARGET].var()
    print(f"eta^2 (wariancja między lotami / całkowita) = {eta2:.3f}")
    print("Blisko 1: yield zależy głównie od lotu -> konieczny podział GroupKFold.")
    print("Blisko 0: yield zmienia się głównie między waflami w lotach.")
    for c in NUM_COLS:
        m = df.groupby("lot_id")[c].transform("mean")
        df[f"_eta_{c}"] = m
    eta_feats = {c: df[f"_eta_{c}"].var() / df[c].var() for c in NUM_COLS}
    df.drop(columns=[f"_eta_{c}" for c in NUM_COLS], inplace=True)
    print("\neta^2 dla cech (ile ich zmienności to różnice między lotami):")
    print(pd.Series(eta_feats).sort_values(ascending=False).to_string())

    # ------------------------------------------------------------------
    section("6. Yield wg kategorii")
    for c in CAT_COLS:
        g = df.groupby(c)[TARGET].agg(["count", "mean", "std", "min", "max"])
        print(f"\n{c}:")
        print(g.sort_values("mean").to_string())

    # ------------------------------------------------------------------
    section("7. Korelacje cech liczbowych z yield")
    pear = df[NUM_COLS].corrwith(df[TARGET], method="pearson")
    spear = df[NUM_COLS].corrwith(df[TARGET], method="spearman")
    mi = mutual_info_regression(df[NUM_COLS], df[TARGET], random_state=0)
    corr_tab = pd.DataFrame({"pearson": pear, "spearman": spear,
                             "mutual_info": mi}, index=NUM_COLS)
    corr_tab["grupa"] = (["process"] * len(PROCESS) + ["metrology"] * len(METROLOGY)
                         + ["defects"] * len(DEFECTS) + ["electrical"] * len(ELECTRICAL))
    print(corr_tab.sort_values("pearson", key=abs, ascending=False).to_string())
    print("\nPearson = zależność liniowa, Spearman = monotoniczna,"
          " mutual_info = dowolna (także nieliniowa).")

    # ------------------------------------------------------------------
    section("8. Silnie skorelowane pary cech (|r| > 0.7)")
    cm = df[NUM_COLS].corr()
    pairs = [(a, b, cm.loc[a, b]) for i, a in enumerate(NUM_COLS)
             for b in NUM_COLS[i + 1:] if abs(cm.loc[a, b]) > 0.7]
    if pairs:
        for a, b, r in sorted(pairs, key=lambda t: -abs(t[2])):
            print(f"{a:22s} {b:22s} r = {r:+.3f}")
    else:
        print("Brak par z |r| > 0.7")
    print("\nNajwiększe |r| poza przekątną:",
          f"{cm.where(~np.eye(len(cm), dtype=bool)).abs().max().max():.3f}")

    # ------------------------------------------------------------------
    section("9. Czy yield to prosty wzór z defektów (model Poissona)?")
    for c in DEFECTS:
        r_lin = np.corrcoef(df[c], df[TARGET])[0, 1]
        r_log = np.corrcoef(df[c], np.log(df[TARGET]))[0, 1]
        print(f"{c:16s} corr(x, yield) = {r_lin:+.3f}   "
              f"corr(x, log yield) = {r_log:+.3f}")
    print("|corr(x, log yield)| bliskie 1 -> yield ~ exp(-a*x), zadanie prawie trywialne.")

    # ------------------------------------------------------------------
    section("10. Trend w czasie")
    df["process_date"] = pd.to_datetime(df["process_date"])
    df["day_index"] = (df["process_date"] - df["process_date"].min()).dt.days
    r_t = np.corrcoef(df["day_index"], df[TARGET])[0, 1]
    print(f"corr(dzień produkcji, yield) = {r_t:+.3f}")
    by_day = df.groupby("day_index")[TARGET].mean()
    print("Średni yield w kolejnych dziesiątkach dni:")
    print(by_day.groupby(by_day.index // 10).mean().to_string())

    # ------------------------------------------------------------------
    section("11. critical_dimension i inne cechy wg technology_node")
    print(df.groupby("technology_node")[["critical_dimension", "oxide_thickness",
                                         "vth", TARGET]].mean().to_string())

    # ------------------------------------------------------------------
    section("12. Szybki test sygnału: R² w GroupKFold (5 foldów po lotach)")
    scenarios = {
        "A: kontekst + proces": (CAT_COLS, PROCESS),
        "B: A + metrologia": (CAT_COLS, PROCESS + METROLOGY),
        "C: B + defekty + elektryka": (CAT_COLS, NUM_COLS),
        "tylko defekty": ([], DEFECTS),
        "tylko kontekst (kategorie)": (CAT_COLS, []),
    }
    gkf = GroupKFold(n_splits=5)
    groups = df["lot_id"]
    y = df[TARGET]
    rows = []
    for name, (cats, nums) in scenarios.items():
        transformers = []
        if nums:
            transformers.append(("num", StandardScaler(), nums))
        if cats:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cats))
        pre = ColumnTransformer(transformers)
        for mname, model in [("LinReg", LinearRegression()),
                             ("RandomForest", RandomForestRegressor(
                                 n_estimators=200, random_state=0, n_jobs=-1))]:
            pipe = Pipeline([("pre", pre), ("model", model)])
            s = cross_val_score(pipe, df[cats + nums], y, groups=groups,
                                cv=gkf, scoring="r2")
            rows.append((name, mname, s.mean(), s.std()))
    res = pd.DataFrame(rows, columns=["scenariusz", "model", "R2_mean", "R2_std"])
    print(res.to_string(index=False))
    print("\nR² ~ 0 lub ujemne: brak przewidywalnego sygnału w tych cechach.")

    # ------------------------------------------------------------------
    section("13. Rozkład yield i możliwe progi klasyfikacji")
    q = df[TARGET].quantile([0.1, 0.25, 0.33, 0.5, 0.67, 0.75, 0.9])
    print("Kwantyle yield:")
    print(q.to_string())
    for thr in [0.3, 0.4, 0.5]:
        print(f"yield < {thr}: {(df[TARGET] < thr).mean():.1%} wafli")

    # ------------------------------------------------------------------
    section("14. Tendencja do skupień (K-Means, silhouette)")
    for name, cols in [("proces", PROCESS),
                       ("proces + metrologia", PROCESS + METROLOGY),
                       ("wszystkie liczbowe", NUM_COLS)]:
        X = StandardScaler().fit_transform(df[cols])
        sil = {}
        for k in range(2, 9):
            lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
            sil[k] = silhouette_score(X, lab)
        print(f"\n{name}: " + ", ".join(f"k={k}: {v:.3f}" for k, v in sil.items()))
    print("\nsilhouette < ~0.25: brak wyraźnych skupisk; > ~0.5: wyraźna struktura.")

    # ------------------------------------------------------------------
    section("15. Wykresy")
    # histogramy
    cols = NUM_COLS + [TARGET]
    ncol = 5
    nrow = int(np.ceil(len(cols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow))
    for ax, c in zip(axes.ravel(), cols):
        ax.hist(df[c], bins=30, color="#4C72B0", alpha=0.85)
        ax.set_title(c, fontsize=10)
    for ax in axes.ravel()[len(cols):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_histograms.png", dpi=120)
    plt.close(fig)

    # macierz korelacji
    full = df[NUM_COLS + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(full, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(full)))
    ax.set_xticklabels(full.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(full)))
    ax.set_yticklabels(full.columns, fontsize=8)
    for i in range(len(full)):
        for j in range(len(full)):
            ax.text(j, i, f"{full.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=6)
    fig.colorbar(im)
    ax.set_title("Macierz korelacji Pearsona")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_correlation_matrix.png", dpi=120)
    plt.close(fig)

    # yield vs każda cecha
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow))
    for ax, c in zip(axes.ravel(), NUM_COLS):
        ax.scatter(df[c], df[TARGET], s=4, alpha=0.4)
        ax.set_title(f"yield vs {c}", fontsize=9)
    for ax in axes.ravel()[len(NUM_COLS):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_yield_vs_features.png", dpi=120)
    plt.close(fig)

    # yield wg kategorii
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, c in zip(axes.ravel(), CAT_COLS):
        levels = sorted(df[c].unique())
        ax.boxplot([df.loc[df[c] == v, TARGET] for v in levels])
        ax.set_xticklabels(levels, rotation=30, fontsize=8)
        ax.set_title(f"yield wg {c}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04_yield_by_category.png", dpi=120)
    plt.close(fig)

    # yield w czasie
    fig, ax = plt.subplots(figsize=(10, 4))
    lot_stats = df.groupby("lot_id").agg(day=("day_index", "first"),
                                         y=(TARGET, "mean"),
                                         s=(TARGET, "std"))
    ax.errorbar(lot_stats["day"], lot_stats["y"], yerr=lot_stats["s"],
                fmt="o", ms=4, capsize=2)
    ax.set_xlabel("dzień produkcji")
    ax.set_ylabel("średni yield lotu ± std")
    ax.set_title("Yield lotów w czasie")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "05_yield_over_time.png", dpi=120)
    plt.close(fig)

    print("Zapisano wykresy w:", OUT_DIR)
    print("\nKoniec. Raport: eda_output/eda_report.txt")
    sys.stdout = sys.__stdout__
    report.close()


if __name__ == "__main__":
    main()