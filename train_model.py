import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

os.makedirs("static", exist_ok=True)

df = pd.read_csv("gta6_streams_hourly.csv")

CHANNEL_COL = "channel_slug"
TIME_COL = "snapshot_utc"
VIEWERS_COL = "viewers"

df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
df[VIEWERS_COL] = pd.to_numeric(df[VIEWERS_COL], errors="coerce")

df = df.dropna(subset=[CHANNEL_COL, TIME_COL, VIEWERS_COL]).copy()
df = df.drop_duplicates(subset=[CHANNEL_COL, TIME_COL]).sort_values([CHANNEL_COL, TIME_COL])

min_time = df[TIME_COL].min()
max_time = df[TIME_COL].max()
total_duration_hours = (max_time - min_time).total_seconds() / 3600.0

obs_hours = max(1, int(total_duration_hours // 2))
cutoff_time = min_time + pd.Timedelta(hours=obs_hours)

obs_df = df[df[TIME_COL] <= cutoff_time].copy()
future_df = df[df[TIME_COL] > cutoff_time].copy()

active_channels = set(obs_df[CHANNEL_COL].unique())
continued_channels = set(future_df[CHANNEL_COL].unique())

labels = pd.Series(
    {ch: int(ch not in continued_channels) for ch in active_channels},
    name="churn",
)

obs_df["first_viewers"] = obs_df.groupby(CHANNEL_COL)[VIEWERS_COL].transform("first")
obs_df["last_viewers"] = obs_df.groupby(CHANNEL_COL)[VIEWERS_COL].transform("last")
obs_df["start_hour"] = obs_df[TIME_COL].dt.hour

features = obs_df.groupby(CHANNEL_COL).agg(
    streaming_hours=(TIME_COL, "count"),
    avg_viewers=(VIEWERS_COL, "mean"),
    max_viewers=(VIEWERS_COL, "max"),
    std_viewers=(VIEWERS_COL, "std"),
    first_viewers=("first_viewers", "first"),
    last_viewers=("last_viewers", "first"),
    start_hour=("start_hour", "first"),
)

features["std_viewers"] = features["std_viewers"].fillna(0.0)
features["viewer_diff"] = features["last_viewers"] - features["first_viewers"]
features["viewer_growth_ratio"] = (features["last_viewers"] + 1.0) / (features["first_viewers"] + 1.0)

dataset = features.join(labels).dropna(subset=["churn"]).copy()
dataset["churn"] = dataset["churn"].astype(int)

plt.figure(figsize=(6, 4))
sns.countplot(data=dataset, x="churn", palette=["#00f5d4", "#ff2a85"])
plt.title("Distribusi Streamer Churn (0 = Bertahan, 1 = Berhenti)")
plt.xlabel("Status Churn")
plt.ylabel("Jumlah Streamer")
plt.tight_layout()
plt.savefig("static/eda_churn_dist.png", dpi=150)
plt.close()

feature_cols = [
    "streaming_hours",
    "avg_viewers",
    "max_viewers",
    "std_viewers",
    "first_viewers",
    "last_viewers",
    "start_hour",
    "viewer_diff",
    "viewer_growth_ratio",
]

X = dataset[feature_cols].copy()
y = dataset["churn"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

viewer_outlier_cols = ["avg_viewers", "max_viewers", "std_viewers", "first_viewers", "last_viewers"]
for col in viewer_outlier_cols:
    upper_cap = X_train[col].quantile(0.99)
    X_train[col] = np.clip(X_train[col], 0, upper_cap)
    X_test[col] = np.clip(X_test[col], 0, upper_cap)

preprocess_scaled = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), feature_cols)
    ]
)

preprocess_tree = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), feature_cols)
    ]
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

search_spaces = {
    "Logistic Regression": (
        Pipeline([
            ("prep", preprocess_scaled),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        {
            "clf__C": [0.01, 0.1, 1.0, 10.0],
            "clf__solver": ["lbfgs", "liblinear"],
        },
    ),
    "Random Forest": (
        Pipeline([
            ("prep", preprocess_tree),
            ("clf", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)),
        ]),
        {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [6, 10, None],
            "clf__min_samples_leaf": [2, 5],
        },
    ),
    "SVM": (
        Pipeline([
            ("prep", preprocess_scaled),
            ("clf", SVC(class_weight="balanced", probability=True, random_state=42)),
        ]),
        {
            "clf__C": [0.5, 1.0, 5.0],
            "clf__kernel": ["rbf", "linear"],
            "clf__gamma": ["scale", "auto"],
        },
    ),
}

best_models = {}
eval_results = []
fig_roc, ax_roc = plt.subplots(figsize=(7, 5))

for name, (pipe, params) in search_spaces.items():
    grid = GridSearchCV(
        estimator=pipe,
        param_grid=params,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=0,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    best_models[name] = best_model

    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    roc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)

    eval_results.append({
        "Model": name,
        "Best_Params": str(grid.best_params_),
        "CV_ROC_AUC": round(grid.best_score_, 4),
        "Test_ROC_AUC": round(roc, 4),
        "F1_Score": round(f1, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
    })

    RocCurveDisplay.from_estimator(best_model, X_test, y_test, ax=ax_roc, name=f"{name} (AUC={roc:.3f})")

ax_roc.plot([0, 1], [0, 1], "k--", label="Random Guess")
ax_roc.set_title("Perbandingan ROC Curve - 3 Algoritma Churn")
ax_roc.legend(loc="lower right")
plt.tight_layout()
plt.savefig("static/roc_comparison.png", dpi=150)
plt.close()

results_df = pd.DataFrame(eval_results).sort_values(by="Test_ROC_AUC", ascending=False)
best_model_name = results_df.iloc[0]["Model"]
final_best_model = best_models[best_model_name]

cm = confusion_matrix(y_test, final_best_model.predict(X_test))
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="RdPu", xticklabels=["Bertahan (0)", "Churn (1)"], yticklabels=["Bertahan (0)", "Churn (1)"])
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.tight_layout()
plt.savefig("static/best_confusion_matrix.png", dpi=150)
plt.close()

artifact = {
    "model": final_best_model,
    "model_name": best_model_name,
    "feature_cols": feature_cols,
    "metrics_table": results_df.to_dict(orient="records"),
}
joblib.dump(artifact, "model_churn.pkl")
print("Selesai! model_churn.pkl dan grafik berhasil dibuat.")
