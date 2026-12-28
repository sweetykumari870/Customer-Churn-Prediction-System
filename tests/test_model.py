import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_model_exists():
    model_path = ROOT / "models" / "best_churn_model.pkl"
    assert model_path.exists()


def test_preprocessor_exists():
    path = ROOT / "models" / "preprocessor.pkl"
    assert path.exists()


def test_model_loads():
    model = joblib.load(
        ROOT / "models" / "best_churn_model.pkl"
    )

    assert hasattr(model, "predict_proba")


def test_preprocessor_loads():
    preprocessor = joblib.load(
        ROOT / "models" / "preprocessor.pkl"
    )

    assert hasattr(preprocessor, "transform")