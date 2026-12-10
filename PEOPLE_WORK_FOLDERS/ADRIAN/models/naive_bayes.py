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
    for smoothing in (1e-9, 0.01):
        yield make_pipeline(GaussianNB(var_smoothing=smoothing), scaler=None)
    for count in (12, 16, 61):
        scaler = PCA(n_components=count, whiten=True, svd_solver="full")
        yield make_pipeline(GaussianNB(), scaler=scaler)

def main():
    run_family(configurations())


if __name__ == "__main__":
    main()
