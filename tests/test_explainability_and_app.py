from pathlib import Path
from app.streamlit_app import classify_who_risk


def test_who_risk_classification_tiers() -> None:
    assert "Good" in classify_who_risk(10.0)[0]
    assert "Moderate" in classify_who_risk(25.0)[0]
    assert "Unhealthy" in classify_who_risk(55.0)[0]
    assert "Hazardous" in classify_who_risk(110.0)[0]


def test_day6_artifacts_generated() -> None:
    assert Path("docs/model_comparison.md").exists()
    assert Path("docs/figures/shap_summary_h1.png").exists()
    assert Path("docs/figures/conformal_forecast_sample.png").exists()