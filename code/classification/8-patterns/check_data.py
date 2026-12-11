import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(ROOT / "code" / "data-preprocessing"))

from wafer_load_and_scale import load_split


def main():
    split = load_split(task="patterns")

    print("Training shape:", split.X_train.shape)
    print("Test shape:", split.X_test.shape)
    print("CV folds:", split.cv.get_n_splits())

    print("\nClass distribution:")
    print(split.y_train.value_counts())

    print("\nClass percentages:")
    print(split.y_train.value_counts(normalize=True) * 100)


if __name__ == "__main__":
    main()