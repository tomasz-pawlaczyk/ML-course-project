"""
Tworzy dwa podzbiory WM-811K z oryginalnego LSWMD.pkl:

  LSWMD_labeled_with_none.pkl  - wszystkie wafle z etykietą (8 typów wad + 'none'), ok. 172 950
  LSWMD_patterns_only.pkl      - tylko wafle z wzorcem wady (bez 'none'), ok. 25 519

Oryginalny plik nie jest modyfikowany.

Oprócz filtrowania skrypt porządkuje kolumny:
  - failureType i trainTestLabel: zagnieżdżone tablice -> zwykły tekst
  - poprawia literówkę w nazwie kolumny: trianTestLabel -> trainTestLabel
  - waferIndex: float -> int
  - waferMap: osobna kopia każdej mapy jako uint8 (0 = brak chipa, 1 = sprawny, 2 = wadliwy)
  - dodaje: origIndex, mapHeight, mapWidth, nDefectDies, defectRatio, isPattern

Na koniec wypisuje kontrole jakości i zapisuje je do prepare_wafer_subsets_report.txt.

Uruchomienie:
    python prepare_wafer_subsets.py
Ścieżkę do folderu z danymi ustaw w WAFER_DIR poniżej.
"""

import sys
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Ścieżki: zakładamy strukturę  Projekt ML/src/<ten plik>  oraz
# Projekt ML/data/WM-811k Wafermap/LSWMD.pkl
# Jeśli plik leży gdzie indziej, zmień WAFER_DIR.
# ---------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parents[1]
WAFER_DIR = PROJECT_DIR / "data" / "WM-811k Wafermap"

RAW_FILE = WAFER_DIR / "LSWMD.pkl"
LABELED_FILE = WAFER_DIR / "LSWMD_labeled_with_none.pkl"
PATTERNS_FILE = WAFER_DIR / "LSWMD_patterns_only.pkl"
REPORT_FILE = WAFER_DIR / "prepare_wafer_subsets_report.txt"

PATTERNS = ["Center", "Donut", "Edge-Loc", "Edge-Ring",
            "Loc", "Random", "Scratch", "Near-full"]
EXPECTED_COUNTS = {"Center": 4294, "Donut": 555, "Edge-Loc": 5189,
                   "Edge-Ring": 9680, "Loc": 3593, "Random": 866,
                   "Scratch": 1193, "Near-full": 149, "none": 147431}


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


def unwrap_label(value):
    """[['Center']] -> 'Center', [] lub [[]] -> None. Uwaga: 'none' to poprawna etykieta, nie brak."""
    while isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            return None
        value = value[0]
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def clean_map(m):
    """Osobna kopia mapy jako uint8 - chroni przed modyfikacją oryginału w miejscu."""
    return np.array(m, dtype=np.uint8, copy=True)


def map_hash(m):
    return hashlib.md5(m.tobytes() + str(m.shape).encode()).hexdigest()


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main():
    report = open(REPORT_FILE, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, report)

    # -----------------------------------------------------------------
    section("1. Wczytanie oryginału")
    df = pd.read_pickle(RAW_FILE)
    print("Plik:", RAW_FILE)
    print("Kształt:", df.shape)
    print("Kolumny:", list(df.columns))

    # -----------------------------------------------------------------
    section("2. Rozpakowanie etykiet")
    df = df.rename(columns={"trianTestLabel": "trainTestLabel"})
    df["failureType"] = df["failureType"].apply(unwrap_label)
    df["trainTestLabel"] = df["trainTestLabel"].apply(unwrap_label)
    df["origIndex"] = df.index  # pozwala wrócić do rekordu w oryginalnym pliku

    print("Rozkład failureType (None = brak etykiety):")
    print(df["failureType"].value_counts(dropna=False).to_string())
    print("\nRozkład trainTestLabel:")
    print(df["trainTestLabel"].value_counts(dropna=False).to_string())

    # -----------------------------------------------------------------
    section("3. Filtrowanie: tylko wafle z etykietą")
    labeled = df[df["failureType"].notna()].copy()
    del df  # zwolnienie pamięci, oryginał nie jest już potrzebny

    unknown = set(labeled["failureType"]) - set(PATTERNS) - {"none"}
    print("Nieoczekiwane etykiety:", unknown or "brak")

    # porządkowanie kolumn
    labeled["waferMap"] = labeled["waferMap"].apply(clean_map)
    labeled["waferIndex"] = labeled["waferIndex"].astype(int)
    labeled["mapHeight"] = labeled["waferMap"].apply(lambda m: m.shape[0])
    labeled["mapWidth"] = labeled["waferMap"].apply(lambda m: m.shape[1])
    labeled["nDefectDies"] = labeled["waferMap"].apply(lambda m: int((m == 2).sum()))
    n_dies = labeled["waferMap"].apply(lambda m: int((m > 0).sum()))
    labeled["defectRatio"] = labeled["nDefectDies"] / n_dies.replace(0, np.nan)
    labeled["isPattern"] = labeled["failureType"] != "none"

    labeled = labeled[["origIndex", "lotName", "waferIndex", "trainTestLabel",
                       "failureType", "isPattern", "dieSize", "mapHeight",
                       "mapWidth", "nDefectDies", "defectRatio", "waferMap"]]
    labeled = labeled.reset_index(drop=True)

    counts = labeled["failureType"].value_counts()
    print("Liczba wafli z etykietą:", len(labeled))
    print("\nLiczności klas (oczekiwane w nawiasie):")
    for cls, exp in EXPECTED_COUNTS.items():
        got = int(counts.get(cls, 0))
        mark = "OK" if got == exp else "RÓŻNICA"
        print(f"  {cls:10s} {got:7d}  ({exp})  {mark}")

    # -----------------------------------------------------------------
    section("4. Kontrole jakości")
    bad_values = labeled["waferMap"].apply(lambda m: m.max() > 2).sum()
    print("Mapy z wartościami spoza {0,1,2}:", int(bad_values))
    print("Mapy bez żadnego chipa:", int((n_dies.values == 0).sum()))

    zero_def = labeled[labeled["isPattern"] & (labeled["nDefectDies"] == 0)]
    print("Wafle z etykietą wady, ale bez wadliwych chipów:", len(zero_def))

    print("\nOdsetek wadliwych chipów (defectRatio) wg klasy:")
    print(labeled.groupby("failureType")["defectRatio"]
          .describe()[["mean", "50%", "min", "max"]].to_string())

    small = labeled[labeled[["mapHeight", "mapWidth"]].min(axis=1) < 15]
    print("\nMałe mapy (krótszy bok < 15) wg klasy:")
    print(small["failureType"].value_counts().to_string() if len(small) else "brak")
    print("Rozmiar map: min", labeled[["mapHeight", "mapWidth"]].min().to_dict(),
          " max", labeled[["mapHeight", "mapWidth"]].max().to_dict())

    hashes = labeled["waferMap"].apply(map_hash)
    dup_mask = hashes.duplicated(keep=False)
    print("\nWafle z identyczną mapą jak inny wafel:", int(dup_mask.sum()))
    if dup_mask.any():
        conflict = (labeled[dup_mask].assign(h=hashes[dup_mask])
                    .groupby("h")["failureType"].nunique())
        print("Grupy identycznych map z różnymi etykietami:", int((conflict > 1).sum()))

    lots_split = labeled.groupby("lotName")["trainTestLabel"].nunique()
    print("\nLoty z waflami jednocześnie w Training i Test (oryginalny podział):",
          int((lots_split > 1).sum()), "z", len(lots_split))

    # -----------------------------------------------------------------
    section("5. Zapis")
    patterns = labeled[labeled["isPattern"]].reset_index(drop=True)

    labeled.to_pickle(LABELED_FILE)
    patterns.to_pickle(PATTERNS_FILE)
    print(f"{LABELED_FILE.name}: {len(labeled)} wafli")
    print(f"{PATTERNS_FILE.name}: {len(patterns)} wafli")

    # weryfikacja: wczytanie z powrotem
    check = pd.read_pickle(PATTERNS_FILE)
    assert len(check) == len(patterns)
    assert set(check["failureType"]) <= set(PATTERNS)
    print("Weryfikacja zapisu: OK")

    print("\nRaport zapisany w:", REPORT_FILE)
    sys.stdout = sys.__stdout__
    report.close()


if __name__ == "__main__":
    main()
