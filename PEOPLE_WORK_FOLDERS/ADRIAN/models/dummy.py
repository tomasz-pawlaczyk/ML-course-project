import sys
from pathlib import Path
from pprint import pprint

from sklearn.dummy import DummyClassifier

ROOT = Path(__file__).resolve().parents[3]
TRAIN_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "code" / "data_preprocessing"))
sys.path.insert(0, str(TRAIN_DIR))

from train import cross_validation
from wafer_load_and_scale import load_split, make_pipeline


def main():
    split = load_split(task="patterns")

    models = {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "dummy_stratified": DummyClassifier(strategy="stratified", random_state=42)
    }

    for name, dummy in models.items():

        model = make_pipeline(dummy, scaler=None)
        results = cross_validation(model, split.X_train, split.y_train, split.cv)

        print("\n", name)
        pprint(results)


if __name__ == "__main__":
    main()