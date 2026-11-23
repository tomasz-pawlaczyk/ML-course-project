import hashlib
from pathlib import Path
import pandas as pd

WAFER_DIR = Path(__file__).resolve().parents[1] / "data" / "WM-811k Wafermap"
df = pd.read_pickle(WAFER_DIR / "LSWMD_labeled_with_none.pkl")

df["mapHash"] = df["waferMap"].apply(
    lambda m: hashlib.md5(m.tobytes() + str(m.shape).encode()).hexdigest())
dup = df[df["mapHash"].duplicated(keep=False)]

print("=== Duplikaty wg klasy ===")
print(dup["failureType"].value_counts().to_string())
print("\nLiczba wadliwych chipów w duplikatach (opis):")
print(dup["nDefectDies"].describe().to_string())
print("\nDuplikaty z 0 wadliwych chipów:", int((dup["nDefectDies"] == 0).sum()))

same_lot = dup.groupby("mapHash")["lotName"].nunique()
print("Grupy duplikatów w obrębie jednego lotu:", int((same_lot == 1).sum()),
      "| rozrzucone po różnych lotach:", int((same_lot > 1).sum()))

print("\n=== Duplikaty tylko wśród wafli z wadą ===")
dup_pat = df[df["isPattern"] & df["mapHash"].duplicated(keep=False)]
print("Liczba:", len(dup_pat))
print(dup_pat["failureType"].value_counts().to_string())

print("\n=== 14 grup sprzecznych etykiet ===")
conflict = dup.groupby("mapHash")["failureType"].nunique()
conflict_hashes = conflict[conflict > 1].index
conf = df[df["mapHash"].isin(conflict_hashes)]
print("Wafli w sprzecznych grupach:", len(conf))
print(conf.groupby("mapHash")["failureType"].apply(lambda s: dict(s.value_counts()))
      .to_string())

print("\n=== Oryginalny podział: klasy w Training i Test ===")
print(pd.crosstab(df["failureType"], df["trainTestLabel"], margins=True).to_string())

print("\n=== Najmniejsze mapy ===")
print(df.loc[df[["mapHeight", "mapWidth"]].min(axis=1) < 15,
             ["origIndex", "lotName", "failureType", "mapHeight", "mapWidth",
              "nDefectDies"]].to_string())