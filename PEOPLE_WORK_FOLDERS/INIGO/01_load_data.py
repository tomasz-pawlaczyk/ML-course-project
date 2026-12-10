import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from wafer_yield import RANDOM_STATE, load_data


def main():
    development, test = load_data()
    wafers = pd.concat([development, test]).drop(columns=["split", "validation_fold"])
    print("Dataset shape:", wafers.shape)
    print("Missing values:", wafers.isna().sum().sum())
    print("Duplicate rows:", wafers.duplicated().sum())

    # Reconstruct the original split in memory to check the saved assignments.
    lot_ids = wafers["lot_id"].drop_duplicates().sort_values().to_numpy()
    development_lots, test_lots = train_test_split(
        lot_ids, test_size=0.20, random_state=RANDOM_STATE
    )
    if set(test_lots) != set(test["lot_id"]):
        raise ValueError("The test lots differ from the original split.")

    folds = KFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    for fold, (_, val_index) in enumerate(folds.split(development_lots), start=1):
        saved = development.loc[development["validation_fold"] == fold, "lot_id"]
        if set(development_lots[val_index]) != set(saved):
            raise ValueError(f"The lots in validation fold {fold} differ from the original split.")
        print(f"Validation fold {fold}: {saved.nunique()} lots, {len(saved)} wafers")

    print(f"Development: {len(development_lots)} lots, {len(development)} wafers")
    print(f"Test: {len(test_lots)} lots, {len(test)} wafers")
    print("Verified results/lot_splits.csv")


if __name__ == "__main__":
    main()
