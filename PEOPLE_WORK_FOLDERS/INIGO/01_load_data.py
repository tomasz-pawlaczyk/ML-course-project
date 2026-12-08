from pathlib import Path

import pandas as pd
from sklearn.model_selection import KFold, train_test_split


work_folder = Path(__file__).resolve().parent
project_root = work_folder.parent.parent
csv_path = project_root / "data" / "semiconductor_yield_forecasting_data.csv"

wafers = pd.read_csv(csv_path)

print("Shape:", wafers.shape)
print("Missing values:", wafers.isna().sum().sum())
print("Duplicate rows:", wafers.duplicated().sum())

# Split the lot IDs so all wafers from a lot stay together
lot_ids = wafers["lot_id"].drop_duplicates().sort_values().to_numpy()
development_lots, test_lots = train_test_split(
    lot_ids, test_size=0.20, random_state=42
)

print("Development lots:", len(development_lots))
print("Final test lots:", len(test_lots))
print("Shared lots:", len(set(development_lots) & set(test_lots)))

# Record the validation fold of each development lot
cv = KFold(n_splits=4, shuffle=True, random_state=42)
lot_rows = []

for fold_number, (_, val_idx) in enumerate(cv.split(development_lots), start=1):
    for lot in development_lots[val_idx]:
        lot_rows.append({
            "lot_id": lot,
            "split": "development",
            "validation_fold": fold_number,
        })

for lot in test_lots:
    lot_rows.append({
        "lot_id": lot,
        "split": "test",
        "validation_fold": None,
    })

lot_splits = pd.DataFrame(lot_rows).sort_values("lot_id")
lot_splits["validation_fold"] = lot_splits["validation_fold"].astype("Int64")

results_folder = work_folder / "results"
results_folder.mkdir(exist_ok=True)
lot_splits.to_csv(results_folder / "lot_splits.csv", index=False)

print("Saved: results/lot_splits.csv")