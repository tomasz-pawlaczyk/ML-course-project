import sys
from pathlib import Path

from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import QuantileTransformer

ROOT = Path(__file__).resolve().parents[3]
TRAIN_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "code" / "data_preprocessing"))
sys.path.insert(0, str(TRAIN_DIR))

from metrics import CLASSES
from train import run_family
from wafer_load_and_scale import make_pipeline


def configurations():
    uniform = [1 / len(CLASSES)] * len(CLASSES)
    for scaler in (None, QuantileTransformer(
            n_quantiles=256, output_distribution="normal", subsample=None, random_state=42)):
        grid = {"var_smoothing": [1e-9, 1e-7, 1e-3, 0.01, 0.1], "priors": [None, uniform]}
        for params in ParameterGrid(grid):
            yield make_pipeline(GaussianNB(**params), scaler=scaler)

    for components in (12, 30, 61):
        scaler = PCA(n_components=components, whiten=True, svd_solver="full")
        for smoothing in (1e-9, 0.01):
            yield make_pipeline(GaussianNB(var_smoothing=smoothing), scaler=scaler)

    for components in (6, 8, 10, 16, 20):
        scaler = PCA(n_components=components, whiten=True, svd_solver="full")
        for prior in (None, uniform):
            yield make_pipeline(GaussianNB(priors=prior), scaler=scaler)


def main():
    run_family(configurations())


if __name__ == "__main__":
    main()
