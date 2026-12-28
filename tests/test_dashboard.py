from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_exists():
    path = ROOT / "dashboard" / "app.py"
    assert path.exists()


def test_customer_data_exists():
    path = (
        ROOT / "data" / "processed"
        / "customer_retention_recommendations.csv"
    )

    assert path.exists()


def test_dashboard_data_columns():
    import pandas as pd

    path = (
        ROOT / "data" / "processed"
        / "customer_retention_recommendations.csv"
    )

    df = pd.read_csv(path)

    required_columns = [
        "customerID",
        "Churn",
        "Risk_Level",
        "Churn_Probability",
        "Recommendations"
    ]

    for column in required_columns:
        assert column in df.columns