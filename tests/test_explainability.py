import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.explainability.lime_explainer import explain_patient_lime
from src.explainability.shap_explainer import explain_patient_shap


def test_explain_patient_shap_and_lime() -> None:
    # 1. Arrange synthetic background dataset and preprocessed patient row
    cols = ["feature_1", "feature_2", "feature_3", "feature_4"]
    X_bg = pd.DataFrame(np.random.randn(20, 4), columns=cols)
    y_bg = np.random.choice([0, 1], size=20)

    patient_df = pd.DataFrame([[0.5, -0.2, 1.1, 0.0]], columns=cols)

    # Train simple LogisticRegression baseline model
    model = LogisticRegression()
    model.fit(X_bg, y_bg)

    # 2. Act: SHAP explanation
    shap_dict, base_val = explain_patient_shap(model, X_bg, patient_df)

    # 3. Assert SHAP outputs
    assert isinstance(shap_dict, dict)
    assert len(shap_dict) == 4
    assert all(col in shap_dict for col in cols)
    assert isinstance(base_val, float)

    # 4. Act: LIME explanation
    lime_html = explain_patient_lime(model, X_bg, patient_df)

    # 5. Assert LIME output
    assert isinstance(lime_html, str)
    assert len(lime_html) > 0
