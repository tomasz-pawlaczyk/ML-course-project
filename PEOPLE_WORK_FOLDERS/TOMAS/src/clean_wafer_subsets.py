"""
Czyszczenie podzbiorów WM-811K i wspólny podział na foldy dla całego zespołu.

Wejście:   LSWMD_labeled_with_none.pkl   (z prepare_wafer_subsets.py)
Wyjście:   LSWMD_labeled_with_none_clean.pkl   - wafle z etykietą (8 wad + 'none'), oczyszczone
           LSWMD_patterns_only_clean.pkl       - tylko 8 typów wad, oczyszczone
           clean_wafer_subsets_report.txt      - raport z czyszczenia i kontroli

Kroki czyszczenia:
  1. Usunięcie map o krótszym boku < 15 (3 wafle 'none', np. 15x3).
  2. Usunięcie wszystkich wafli z grup identycznych map o sprzecznych etykietach.
  3. Deduplikacja: z każdej grupy identycznych map zostaje jeden wafel
     (te same mapy występują pod różnymi lotami, więc grożą wyciekiem train/test).

Podział (kolumna 'fold', wartości 0-4):
  - StratifiedGroupKFold: grupowanie po lotName, stratyfikacja po failureType (9 klas)
  - jeden podział dla obu plików: wafel ma ten sam fold w zadaniu binarnym i 8-klasowym
  - UMOWA ZESPOŁU: fold 0 = końcowy zbiór testowy (ok. 20%),
                   foldy 1-4 = trening i strojenie hiperparametrów (walidacja krzyżowa)

Uruchomienie:
    python clean_wafer_subsets.py
"""

import sys
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_DIR = Path(__file__).resolve().parents[1]
WAFER_DIR = PROJECT_DIR / "data" / "WM-811k Wafermap"

IN_FILE = WAFER_DIR / "LSWMD_labeled_with_none.pkl"
OUT_LABELED = WAFER_DIR / "LSWMD_labeled_with_none_clean.pkl"
OUT_PATTERNS = WAFER_DIR / "LSWMD_patterns_only_clean.pkl"
REPORT_FILE = WAFER_DIR / "clean_wafer_subsets_report.txt"

MIN_SIDE = 15
N_FOLDS = 5
RANDOM_STATE = 42
TEST_FOLD = 0


class Tee:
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


def map_hash(m):
    return hashlib.md5(m.tobytes() + str(m.shape).encode()).hexdigest()


def main():
    report = open(REPORT_FILE, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, report)

    df = pd.read_pickle(IN_FILE)
    n0 = len(df)
    counts_before = df["failureType"].value_counts()

    # -----------------------------------------------------------------
    section("1. Małe mapy")
    small = df[["mapHeight", "mapWidth"]].min(axis=1) < MIN_SIDE
    print(df.loc[small, ["origIndex", "lotName", "failureType",
                         "mapHeight", "mapWidth"]].to_string())
    df = df[~small]
    print(f"Usunięto: {int(small.sum())}")

    # -----------------------------------------------------------------
    section("2. Sprzeczne etykiety identycznych map")
    df = df.assign(mapHash=df["waferMap"].apply(map_hash))
    n_labels = df.groupby("mapHash")["failureType"].transform("nunique")
    conflict = n_labels > 1
    print("Pary etykiet w sprzecznych grupach:")
    pairs = (df[conflict].groupby("mapHash")["failureType"]
             .apply(lambda s: " / ".join(sorted(s.unique()))))
    print(pairs.value_counts().to_string())
    df = df[~conflict]
    print(f"Usunięto: {int(conflict.sum())} wafli z {pairs.size} grup")

    # -----------------------------------------------------------------
    section("3. Deduplikacja")
    dup = df["mapHash"].duplicated(keep="first")
    print("Usuwane duplikaty wg klasy:")
    print(df.loc[dup, "failureType"].value_counts().to_string())
    df = df[~dup].reset_index(drop=True)
    print(f"Usunięto: {int(dup.sum())}")

    # -----------------------------------------------------------------
    section("4. Podsumowanie czyszczenia")
    counts_after = df["failureType"].value_counts()
    summary = pd.DataFrame({"przed": counts_before, "po": counts_after})
    summary["usunięto"] = summary["przed"] - summary["po"]
    summary.loc["SUMA"] = summary.sum()
    print(summary.astype(int).to_string())
    print(f"\nRazem: {n0} -> {len(df)}")

    # -----------------------------------------------------------------
    section("5. Podział na foldy (StratifiedGroupKFold po lotName)")
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                                random_state=RANDOM_STATE)
    df["fold"] = -1
    for k, (_, idx) in enumerate(sgkf.split(df, df["failureType"], df["lotName"])):
        df.loc[idx, "fold"] = k
    assert (df["fold"] >= 0).all()

    tab = pd.crosstab(df["failureType"], df["fold"], margins=True)
    print("Liczności klas w foldach:")
    print(tab.to_string())
    share = pd.crosstab(df["failureType"], df["fold"], normalize="index")
    print("\nUdział klasy w każdym foldzie (idealnie ok. 0.20):")
    print(share.round(3).to_string())

    # -----------------------------------------------------------------
    section("6. Kontrole")
    lots_in_many = (df.groupby("lotName")["fold"].nunique() > 1).sum()
    print("Loty w więcej niż jednym foldzie:", int(lots_in_many))
    print("Pozostałe duplikaty map:", int(df["mapHash"].duplicated().sum()))
    print("Najmniejszy krótszy bok:", int(df[["mapHeight", "mapWidth"]].min(axis=1).min()))
    assert lots_in_many == 0
    assert not df["mapHash"].duplicated().any()

    # -----------------------------------------------------------------
    section("7. Zapis")
    cols = ["origIndex", "lotName", "waferIndex", "fold", "failureType",
            "isPattern", "dieSize", "mapHeight", "mapWidth", "nDefectDies",
            "defectRatio", "mapHash", "waferMap"]
    df = df[cols]
    patterns = df[df["isPattern"]].reset_index(drop=True)

    df.to_pickle(OUT_LABELED)
    patterns.to_pickle(OUT_PATTERNS)
    print(f"{OUT_LABELED.name}: {len(df)} wafli")
    print(f"{OUT_PATTERNS.name}: {len(patterns)} wafli")
    print(f"Fold testowy = {TEST_FOLD}: {int((df['fold'] == TEST_FOLD).sum())} wafli "
          f"({(df['fold'] == TEST_FOLD).mean():.1%})")

    check = pd.read_pickle(OUT_PATTERNS)
    assert len(check) == len(patterns) and "none" not in set(check["failureType"])
    print("Weryfikacja zapisu: OK")

    print("\nRaport:", REPORT_FILE)
    sys.stdout = sys.__stdout__
    report.close()


if __name__ == "__main__":
    main()
