import os
import json
import time
import tkinter as tk
from tkinter import filedialog
 
import numpy as np
import pandas as pd
 
from catboost import CatBoostClassifier
 
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    brier_score_loss
)
 
 
# ============================================================
# 1. CONFIGURATION
# ============================================================
 
OUTPUT_DIR = r"C:\Users\Administrator\CarePredictAI\catboost_results"
 
# Options: "admission" or "discharge"
PREDICTION_STAGE = "discharge"
 
RANDOM_STATE = 42
 
os.makedirs(OUTPUT_DIR, exist_ok=True)
 
 
# ============================================================
# 2. SELECT DATASET
# ============================================================
 
print("\n==========================================")
print("       CAREPREDICTAI - CATBOOST")
print("==========================================")
 
print("\nPlease select your Excel or CSV dataset...")
 
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
 
DATA_PATH = filedialog.askopenfilename(
    title="Select Diabetes Readmission Dataset",
    filetypes=[
        ("Excel Files", "*.xlsx *.xls"),
        ("CSV Files", "*.csv"),
        ("All Files", "*.*")
    ]
)
 
root.destroy()
 
if not DATA_PATH:
    raise SystemExit("No dataset selected. Program cancelled.")
 
print("\nSelected file:", DATA_PATH)
 
 
# ============================================================
# 3. LOAD DATASET
# ============================================================
 
print("\nLoading dataset...")
 
extension = os.path.splitext(DATA_PATH)[1].lower()
 
if extension == ".csv":
    df = pd.read_csv(DATA_PATH, low_memory=False)
 
elif extension in [".xlsx", ".xls"]:
    df = pd.read_excel(DATA_PATH)
 
else:
    raise ValueError("Unsupported dataset format.")
 
df.columns = df.columns.astype(str).str.strip()
 
print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)
 
 
# ============================================================
# 4. VALIDATE DATASET
# ============================================================
 
required_columns = [
    "readmitted",
    "patient_nbr",
    "encounter_id"
]
 
for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Required column missing: {column}"
        )
 
if PREDICTION_STAGE not in ["admission", "discharge"]:
    raise ValueError(
        "PREDICTION_STAGE must be admission or discharge."
    )
 
print("\nRequired columns verified!")
 
 
# ============================================================
# 5. CLEAN DATASET
# ============================================================
 
print("\nCleaning dataset...")
 
df = df.copy()
 
df.replace(
    ["?", "None", "nan", ""],
    np.nan,
    inplace=True
)
 
df.dropna(
    subset=["readmitted", "patient_nbr"],
    inplace=True
)
 
df["readmitted"] = (
    df["readmitted"]
    .astype(str)
    .str.strip()
)
 
valid_values = ["<30", ">30", "NO"]
 
unexpected = set(df["readmitted"].unique()) - set(valid_values)
 
if unexpected:
    raise ValueError(
        f"Unexpected target values: {unexpected}"
    )
 
# Binary classification:
# 1 = Readmitted within 30 days
# 0 = Not readmitted within 30 days
 
y = (
    df["readmitted"] == "<30"
).astype(int).reset_index(drop=True)
 
groups = df["patient_nbr"].reset_index(drop=True)
 
print("\nDATASET SUMMARY")
 
print("Total records:", len(df))
print("Unique patients:", groups.nunique())
 
print("Positive cases:", int(y.sum()))
print("Negative cases:", int((y == 0).sum()))
 
print(
    "Readmission rate:",
    round(y.mean() * 100, 2),
    "%"
)
 
 
# ============================================================
# 6. FEATURE SELECTION
# ============================================================
 
print("\nSelecting model features...")
 
excluded_columns = [
    "readmitted",
    "patient_nbr",
    "encounter_id"
]
 
X = df.drop(
    columns=[
        column
        for column in excluded_columns
        if column in df.columns
    ]
).reset_index(drop=True)
 
 
# Admission-stage features:
# Intended to represent information available at admission.
# Historical utilization counts are included.
 
if PREDICTION_STAGE == "admission":
 
    admission_features = [
        "race",
        "gender",
        "age",
        "admission_type_id",
        "admission_source_id",
        "payer_code",
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "diag_1"
    ]
 
    available_features = [
        column
        for column in admission_features
        if column in X.columns
    ]
 
    if not available_features:
        raise ValueError(
            "No admission features were found."
        )
 
    X = X[available_features].copy()
 
 
# Remove completely empty columns.
 
X.dropna(
    axis=1,
    how="all",
    inplace=True
)
 
if X.shape[1] == 0:
    raise ValueError("No usable model features found.")
 
 
# ============================================================
# 7. CATEGORICAL FEATURE PROCESSING
# ============================================================
 
print("\nProcessing categorical features...")
 
categorical_features = []
 
nominal_columns = [
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id"
]
 
for column in X.columns:
 
    if (
        X[column].dtype == "object"
        or column in nominal_columns
    ):
 
        X[column] = (
            X[column]
            .fillna("__MISSING__")
            .astype(str)
            .str.strip()
        )
 
        X[column] = X[column].replace(
            ["nan", "None", "?", ""],
            "__MISSING__"
        )
 
        categorical_features.append(column)
 
    else:
 
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )
 
print("Total features:", len(X.columns))
print("Categorical features:", len(categorical_features))
 
print("\nFeatures selected:")
print(X.columns.tolist())
 
 
# ============================================================
# 8. PATIENT-LEVEL DATA SPLITTING
# ============================================================
 
print("\nSplitting patient data...")
 
# 60% training
# 20% validation
# 20% testing
#
# GroupShuffleSplit ensures that encounters belonging
# to the same patient do not appear in multiple splits.
 
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)
 
trainval_idx, test_idx = next(
    split1.split(X, y, groups)
)
 
split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=RANDOM_STATE + 1
)
 
train_rel, val_rel = next(
    split2.split(
        X.iloc[trainval_idx],
        y.iloc[trainval_idx],
        groups.iloc[trainval_idx]
    )
)
 
train_idx = trainval_idx[train_rel]
val_idx = trainval_idx[val_rel]
 
X_train = X.iloc[train_idx]
X_val = X.iloc[val_idx]
X_test = X.iloc[test_idx]
 
y_train = y.iloc[train_idx]
y_val = y.iloc[val_idx]
y_test = y.iloc[test_idx]
 
print("\nDATA SPLIT SUMMARY")
 
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))
 
if any(
    part.nunique() < 2
    for part in [y_train, y_val, y_test]
):
    raise ValueError(
        "A split contains only one target class. "
        "Try changing RANDOM_STATE."
    )
 
 
# Verify patient separation.
 
assert set(groups.iloc[train_idx]).isdisjoint(
    set(groups.iloc[val_idx])
)
 
assert set(groups.iloc[train_idx]).isdisjoint(
    set(groups.iloc[test_idx])
)
 
assert set(groups.iloc[val_idx]).isdisjoint(
    set(groups.iloc[test_idx])
)
 
print("\nPatient-level separation verified!")
 
 
# ============================================================
# 9. CATBOOST MODEL TRAINING
# ============================================================
 
print("\n==========================================")
print("          TRAINING CATBOOST")
print("==========================================")
 
model = CatBoostClassifier(
 
    iterations=1500,
 
    depth=7,
 
    learning_rate=0.03,
 
    loss_function="Logloss",
 
    eval_metric="AUC",
 
    l2_leaf_reg=5,
 
    auto_class_weights="Balanced",
 
    random_seed=RANDOM_STATE,
 
    verbose=100,
 
    allow_writing_files=False,
 
    thread_count=-1
)
 
start_time = time.time()
 
model.fit(
 
    X_train,
 
    y_train,
 
    cat_features=categorical_features,
 
    eval_set=(X_val, y_val),
 
    early_stopping_rounds=100,
 
    use_best_model=True
)
 
training_time = time.time() - start_time
 
print("\nCatBoost training completed!")
 
print("Best iteration:", model.best_iteration_)
 
print(
    "Training time:",
    round(training_time, 2),
    "seconds"
)
 
 
# ============================================================
# 10. SELECT CLASSIFICATION THRESHOLD
# ============================================================
 
print("\nSelecting threshold using validation data...")
 
val_probabilities = model.predict_proba(
    X_val
)[:, 1]
 
thresholds = np.arange(
    0.05,
    0.81,
    0.01
)
 
threshold_scores = []
 
for threshold in thresholds:
 
    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)
 
    score = f1_score(
        y_val,
        val_predictions,
        zero_division=0
    )
 
    threshold_scores.append(score)
 
best_position = int(np.argmax(threshold_scores))
 
best_threshold = float(
    thresholds[best_position]
)
 
print("Selected threshold:", best_threshold)
 
print(
    "Validation F1 score:",
    round(threshold_scores[best_position], 4)
)
 
 
# ============================================================
# 11. TEST DATA PREDICTIONS
# ============================================================
 
print("\nGenerating test predictions...")
 
test_probabilities = model.predict_proba(
    X_test
)[:, 1]
 
test_predictions = (
    test_probabilities >= best_threshold
).astype(int)
 
 
# ============================================================
# 12. MODEL EVALUATION
# ============================================================
 
print("\nCalculating evaluation metrics...")
 
accuracy = accuracy_score(
    y_test,
    test_predictions
)
 
precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)
 
recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)
 
f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)
 
roc_auc = roc_auc_score(
    y_test,
    test_probabilities
)
 
pr_auc = average_precision_score(
    y_test,
    test_probabilities
)
 
brier = brier_score_loss(
    y_test,
    test_probabilities
)
 
cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
)
 
tn, fp, fn, tp = cm.ravel()
 
specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0
)
 
sensitivity = recall
 
report = classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=[
        "Not readmitted within 30 days",
        "Readmitted within 30 days"
    ],
    output_dict=True,
    zero_division=0
)
 
 
# ============================================================
# 13. PRINT FINAL RESULTS
# ============================================================
 
print("\n==========================================")
print("            FINAL TEST RESULTS")
print("==========================================")
 
print(f"Accuracy:     {accuracy:.4f}")
print(f"Precision:    {precision:.4f}")
print(f"Recall:       {recall:.4f}")
print(f"Sensitivity:  {sensitivity:.4f}")
print(f"Specificity:  {specificity:.4f}")
print(f"F1 Score:     {f1:.4f}")
print(f"ROC-AUC:      {roc_auc:.4f}")
print(f"PR-AUC:       {pr_auc:.4f}")
print(f"Brier Score:  {brier:.4f}")
 
print("\nCONFUSION MATRIX")
 
print(cm)
 
print("\nConfusion matrix interpretation:")
 
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)
 
print("\nCLASSIFICATION REPORT")
 
print(
    classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=[
            "Not readmitted within 30 days",
            "Readmitted within 30 days"
        ],
        zero_division=0
    )
)
 
 
# ============================================================
# 14. FEATURE IMPORTANCE
# ============================================================
 
print("\nCalculating feature importance...")
 
importance = pd.DataFrame({
 
    "Feature": X.columns,
 
    "Importance": model.get_feature_importance()
 
}).sort_values(
    by="Importance",
    ascending=False
)
 
print("\nTOP 20 IMPORTANT FEATURES")
 
print(
    importance.head(20).to_string(index=False)
)
 
importance.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "feature_importance.csv"
    ),
    index=False
)
 
 
# ============================================================
# 15. SAVE TRAINED MODEL
# ============================================================
 
print("\nSaving CatBoost model...")
 
model_path = os.path.join(
    OUTPUT_DIR,
    "catboost_readmission.cbm"
)
 
model.save_model(model_path)
 
 
# ============================================================
# 16. SAVE MODEL CONFIGURATION
# ============================================================
 
configuration = {
 
    "model": "CatBoostClassifier",
 
    "target": "readmitted",
 
    "positive_class": "<30",
 
    "negative_classes": [">30", "NO"],
 
    "prediction_stage": PREDICTION_STAGE,
 
    "threshold": best_threshold,
 
    "features": list(X.columns),
 
    "categorical_features": categorical_features
 
}
 
with open(
    os.path.join(OUTPUT_DIR, "config.json"),
    "w"
) as file:
 
    json.dump(
        configuration,
        file,
        indent=4
    )
 
 
# ============================================================
# 17. SAVE EVALUATION METRICS
# ============================================================
 
metrics = {
 
    "model": "CatBoost",
 
    "prediction_stage": PREDICTION_STAGE,
 
    "total_records": int(len(df)),
 
    "unique_patients": int(groups.nunique()),
 
    "training_records": int(len(X_train)),
 
    "validation_records": int(len(X_val)),
 
    "testing_records": int(len(X_test)),
 
    "best_iteration": int(model.best_iteration_),
 
    "threshold": best_threshold,
 
    "accuracy": float(accuracy),
 
    "precision": float(precision),
 
    "recall": float(recall),
 
    "sensitivity": float(sensitivity),
 
    "specificity": float(specificity),
 
    "f1_score": float(f1),
 
    "roc_auc": float(roc_auc),
 
    "pr_auc": float(pr_auc),
 
    "brier_score": float(brier),
 
    "confusion_matrix": cm.tolist(),
 
    "classification_report": report,
 
    "training_time_seconds": round(training_time, 2)
 
}
 
with open(
    os.path.join(OUTPUT_DIR, "metrics.json"),
    "w"
) as file:
 
    json.dump(
        metrics,
        file,
        indent=4
    )
 
 
# ============================================================
# 18. SAVE TEST PREDICTIONS
# ============================================================
 
results = pd.DataFrame({
 
    "Patient_ID": groups.iloc[test_idx].values,
 
    "Encounter_ID": df["encounter_id"].iloc[test_idx].values,
 
    "Actual_Readmission": y_test.values,
 
    "Predicted_Readmission": test_predictions,
 
    "Readmission_Probability": test_probabilities,
 
    "Risk_Level": np.where(
        test_probabilities >= 0.30,
        "HIGH",
        np.where(
            test_probabilities >= 0.15,
            "MEDIUM",
            "LOW"
        )
    )
 
})
 
results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "test_predictions.csv"
    ),
    index=False
)
 
 
# ============================================================
# 19. SAVE EXCEL REPORT
# ============================================================
 
print("\nCreating Excel evaluation report...")
 
with pd.ExcelWriter(
    os.path.join(OUTPUT_DIR, "catboost_evaluation.xlsx"),
    engine="openpyxl"
) as writer:
 
    pd.DataFrame([metrics]).to_excel(
        writer,
        sheet_name="Metrics",
        index=False
    )
 
    importance.to_excel(
        writer,
        sheet_name="Feature Importance",
        index=False
    )
 
    results.to_excel(
        writer,
        sheet_name="Test Predictions",
        index=False
    )
 
    pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    ).to_excel(
        writer,
        sheet_name="Confusion Matrix"
    )
 
 
# ============================================================
# 20. COMPLETION
# ============================================================
 
print("\n==========================================")
print("       CATBOOST TRAINING COMPLETED")
print("==========================================")
 
print("\nGenerated files:")
 
for filename in os.listdir(OUTPUT_DIR):
    print(" -", filename)
 
print("\nOutput folder:")
print(os.path.abspath(OUTPUT_DIR))
 
print("\nTrained model:")
print(model_path)
 
print("\nExcel evaluation report:")
print(
    os.path.join(
        OUTPUT_DIR,
        "catboost_evaluation.xlsx"
    )
)
 
print("\nYour model is ready for further validation.")