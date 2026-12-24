import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

pipeline = joblib.load("C:/Users/karth_bet6yd4/Desktop/telco-churn-prediction/models/churn_pipeline.joblib")
X_test, y_test = joblib.load("C:/Users/karth_bet6yd4/Desktop/telco-churn-prediction/models/test_data.joblib")

y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]


fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Stayed (0)", "Churned (1)"],
    cmap="Blues",
    ax=ax,
)
plt.title("Confusion Matrix (Test Set)")
plt.tight_layout()
plt.savefig("reports/confusion_matrix.png")
plt.close()

fig, ax = plt.subplots(figsize=(6, 5))
roc_display = RocCurveDisplay.from_predictions(
    y_test,
    y_proba,
    ax=ax
)

roc_display.line_.set_color("darkorange")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.title("ROC Curve (Test Set)")
plt.tight_layout()
plt.savefig("reports/roc_curve.png")
plt.close()

fig, ax = plt.subplots(figsize=(6, 5))
PrecisionRecallDisplay.from_predictions(y_test, y_proba, ax=ax, color="teal")
plt.title("Precision-Recall Curve (Test Set)")
plt.tight_layout()
plt.savefig("reports/precision_recall_curve.png")
plt.close()

preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]

X_test_transformed = preprocessor.transform(X_test)
if hasattr(X_test_transformed, "toarray"):
  X_test_transformed = X_test_transformed.toarray()
feature_names = preprocessor.get_feature_names_out()

if hasattr(model, "coef_"):
  explainer = shap.LinearExplainer(model, X_test_transformed)
else:
  explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_test_transformed)

if isinstance(shap_values, list):
  shap_values = shap_values[1]
elif len(shap_values.shape) == 3:
  shap_values = shap_values[:, :, 1]

plt.figure(figsize=(10, 6))
shap.summary_plot(
    shap_values,
    X_test_transformed,
    feature_names=feature_names,
    max_display=12,
    show=False,
)
plt.title("Top Churn Drivers (SHAP Summary Plot)")
plt.tight_layout()
plt.savefig("reports/shap_summary.png", bbox_inches="tight")
plt.close()

print("Evaluation & SHAP plots saved successfully to 'reports/'!")