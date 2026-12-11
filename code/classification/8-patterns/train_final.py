from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib

from models import cart, dummy, naive_bayes, random_forest, svm
from evaluation.metrics import CLASSES, evaluate_predictions
from evaluation.save_results import load_result, save_result
from train import HERE, load_split, train_model, training_signature


SELECTION_PATH = HERE / "output" / "training" / "summary" / "selection.json"
MODEL_PATH = HERE / "output" / "trained_models" / "best_pattern_classifier.joblib"


def selected_pipeline(experiment_id, signature):
    for family in (dummy, naive_bayes, cart, random_forest, svm):
        for pipeline in family.configurations():
            if joblib.hash((signature, pipeline)) == experiment_id:
                return pipeline
    raise ValueError("The selected configuration is no longer available. Run train.py again.")


def main():
    selection = load_result(SELECTION_PATH)
    if selection is None:
        raise FileNotFoundError("Run train.py to generate selection.json.")

    split = load_split(task="patterns")
    signature = training_signature(split)
    if signature != selection["training_signature"]:
        raise ValueError("The training data or environment has changed. Run train.py again.")

    pipeline = selected_pipeline(selection["experiment_id"], signature)
    final = train_model(pipeline, split.X_train, split.y_train)
    final.refit_rows_ = len(split.y_train)
    final.experiment_id_ = selection["experiment_id"]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=MODEL_PATH.parent, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        joblib.dump(final, temp_path, compress=3)
        temp_path.replace(MODEL_PATH)
    finally:
        temp_path.unlink(missing_ok=True)

    predictions = final.predict(split.X_test)
    evaluation = evaluate_predictions(split.y_test, predictions)
    test_path = HERE / "output" / "testing" / "test_results.json"
    save_result(test_path, {
        "experiment_id": selection["experiment_id"],
        "model": selection["model"],
        "train_folds": selection["folds"],
        "test_fold": 0,
        "train_rows": len(split.y_train),
        "test_rows": len(split.y_test),
        "classes": CLASSES,
        **evaluation,
    })
    print(f"Test macro F1: {evaluation['metrics']['f1_macro']:.4f}")
    print("Test results saved to", test_path)
    print(f"Final model trained on {final.refit_rows_} wafers and saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
