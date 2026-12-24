import joblib
import numpy as np
from data_prep import load_and_clean_data
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

df = load_and_clean_data("C:/Users/karth_bet6yd4/Desktop/telco-churn-prediction/data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical_cols = [col for col in X.columns if col not in numeric_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        (
            "cat",
            OneHotEncoder(drop="first", handle_unknown="ignore"),
            categorical_cols,
        ),
    ]
)

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ),
}


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
best_model_name = None
best_cv_auc = 0
best_pipeline = None

print("=== Stratified 5-Fold CV Results (ROC-AUC) ===")
for name, model in models.items():
  pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
  cv_scores = cross_val_score(
      pipeline, X_train, y_train, cv=cv, scoring="roc_auc"
  )
  mean_auc = cv_scores.mean()
  print(f"{name:22s} | Mean ROC-AUC: {mean_auc:.4f} (+/- {cv_scores.std():.4f})")

  if mean_auc > best_cv_auc:
    best_cv_auc = mean_auc
    best_model_name = name
    best_pipeline = pipeline

print(f"\n>>> Best Model Selected: {best_model_name} <<<")
best_pipeline.fit(X_train, y_train)

y_pred = best_pipeline.predict(X_test)
y_proba = best_pipeline.predict_proba(X_test)[:, 1]

print("\nTest Set Performance ")
print(classification_report(y_test, y_pred, target_names=["Stayed", "Churned"]))
print(f"Recall (Churn) : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score       : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC        : {roc_auc_score(y_test, y_proba):.4f}")
print(f"PR-AUC         : {average_precision_score(y_test, y_proba):.4f}")

joblib.dump(best_pipeline, "C:/Users/karth_bet6yd4/Desktop/telco-churn-prediction/models/churn_pipeline.joblib")
joblib.dump((X_test, y_test), "C:/Users/karth_bet6yd4/Desktop/telco-churn-prediction/models/test_data.joblib")
print("\nSaved best pipeline to 'C:/Users/karth_bet6yd4/Desktop/telco-churn-prediction/models/churn_pipeline.joblib'!")