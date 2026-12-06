import sys
from pathlib import Path

from sklearn.naive_bayes import GaussianNB

ROOT = Path(__file__).resolve().parents[3]
TRAIN_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "code" / "data_preprocessing"))
sys.path.insert(0, str(TRAIN_DIR))

from train import evaluate_cv
from wafer_load_and_scale import load_split, make_pipeline


def main():
    split = load_split(task="patterns")

    gaussian_nb = GaussianNB()
    model = make_pipeline(gaussian_nb, scaler=None)

    evaluate_cv(model, split)


if __name__ == "__main__":
    main()
