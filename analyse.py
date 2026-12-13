# =============================================================================
# analyse.py
# Part 3: Exploratory Data Analysis,Machine Learning and Evaluation
#
# Prerequisites:
#   run.py --gathering   must be run first  (creates collisions.db)
#   run.py               must be run second (populates analytical_table)
#
# Usage:
#   python analyse.py
# =============================================================================

import os
import sqlite3
import json
import pathlib
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend -- no blocking plt.show()
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="whitegrid", palette="muted")
from datetime import datetime

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, accuracy_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.preprocessing import label_binarize
import joblib

warnings.filterwarnings("ignore")

matplotlib.rcParams["figure.dpi"] = 120

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
folder      = os.path.dirname(os.path.abspath(__file__))
DB_PATH     = pathlib.Path(folder) / "collisions.db"
FIG_DIR     = pathlib.Path(folder) / "outputs" / "figures"
RES_DIR     = pathlib.Path(folder) / "outputs" / "results"


# ===========================================================================
# SECTION 3: Exploratory Analysis, Machine Learning and Evaluation
# ===========================================================================

def analysis():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. "
            "Run 'python note_1.py' then 'python note_2.py' first."
        )

    conn = sqlite3.connect(DB_PATH)
    print(f"Connected to: {DB_PATH}")

    # -----------------------------------------------------------------------
    # Load analytical_table
    # -----------------------------------------------------------------------
    df = pd.read_sql("SELECT * FROM analytical_table", conn)
    print(f"analytical_table shape: {df.shape}")

    nulls = df.isnull().sum()
    print("\nNull counts (columns with nulls only):")
    print(nulls[nulls > 0].to_string())

    sev_counts = df["collision_severity"].value_counts().sort_index()
    sev_pcts   = (df["collision_severity"].value_counts(normalize=True) * 100).sort_index().round(2)
    sev_labels = {1: "Fatal", 2: "Serious", 3: "Slight"}
    print("\nSeverity distribution:")
    for k in [1, 2, 3]:
        print(f"  {k} ({sev_labels[k]}): {sev_counts.get(k, 0):,} ({sev_pcts.get(k, 0.0)}%)")

    # -----------------------------------------------------------------------
    # Figure 1 -- Severity distribution bar chart
    # -----------------------------------------------------------------------
    colors = ["#d62728", "#ff7f0e", "#2ca02c"]
    labels = ["Fatal (1)", "Serious (2)", "Slight (3)"]
    counts = [sev_counts.get(k, 0) for k in [1, 2, 3]]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=labels, y=counts, palette=colors, edgecolor="black", linewidth=0.5, ax=ax)
    for i, count in enumerate(counts):
        ax.text(i, count + 200,
                f"{count:,}\n({count / sum(counts) * 100:.1f}%)",
                ha="center", va="bottom", fontsize=10)
    ax.set_title("Distribution of Collision Severity in UK Road Accidents 2024", fontsize=13, pad=12)
    ax.set_xlabel("Collision Severity", fontsize=11)
    ax.set_ylabel("Number of Collisions", fontsize=11)
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_severity_distribution.png", bbox_inches="tight")
    plt.close()
    print("Figure 1 saved: 01_severity_distribution.png")

    # -----------------------------------------------------------------------
    # Figure 2 -- Hour x Day-of-week collision frequency heatmap
    # -----------------------------------------------------------------------
    df_hm = df.dropna(subset=["hour", "day_of_week"]).copy()
    df_hm["hour"]        = df_hm["hour"].astype(int)
    df_hm["day_of_week"] = df_hm["day_of_week"].astype(int)
    pivot = df_hm.groupby(["day_of_week", "hour"]).size().unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=(14, 5))
    day_labels_list = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    pivot.index = [day_labels_list[d - 1] if 1 <= d <= 7 else str(d) for d in pivot.index]
    sns.heatmap(pivot, cmap="YlOrRd", linewidths=0.3, ax=ax,
                cbar_kws={"label": "Number of Collisions"})
    ax.set_xticklabels([f"{h:02d}:00" if h % 2 == 0 else "" for h in pivot.columns], rotation=45)
    ax.set_title("Collision Frequency by Hour of Day and Day of Week", fontsize=13, pad=12)
    ax.set_xlabel("Hour of Day", fontsize=11)
    ax.set_ylabel("Day of Week", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_hourday_heatmap.png", bbox_inches="tight")
    plt.close()
    print("Figure 2 saved: 02_hourday_heatmap.png")

    # -----------------------------------------------------------------------
    # Figure 3 -- Severity by speed limit (count + proportion)
    # -----------------------------------------------------------------------
    df_sp = df.dropna(subset=["speed_limit", "collision_severity"]).copy()
    df_sp["speed_limit"] = df_sp["speed_limit"].astype(int)
    valid_speeds = [20, 30, 40, 50, 60, 70]
    df_sp = df_sp[df_sp["speed_limit"].isin(valid_speeds)]

    pivot_sp     = df_sp.groupby(["speed_limit", "collision_severity"]).size().unstack(fill_value=0)
    pivot_sp_pct = pivot_sp.div(pivot_sp.sum(axis=1), axis=0) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    sev_colors = ["#d62728", "#ff7f0e", "#2ca02c"]
    pivot_sp_long = pivot_sp.reset_index().melt(id_vars="speed_limit",
                                                var_name="severity", value_name="count")
    pivot_sp_long["severity"] = pivot_sp_long["severity"].map({1: "Fatal", 2: "Serious", 3: "Slight"})
    sns.barplot(data=pivot_sp_long, x="speed_limit", y="count", hue="severity",
                palette={"Fatal": "#d62728", "Serious": "#ff7f0e", "Slight": "#2ca02c"},
                edgecolor="black", linewidth=0.5, ax=ax1)
    ax1.set_title("Collision Count by Speed Limit and Severity", fontsize=12)
    ax1.set_xlabel("Speed Limit (mph)", fontsize=11)
    ax1.set_ylabel("Number of Collisions", fontsize=11)
    ax1.legend(title="Severity")

    pivot_sp_pct_long = pivot_sp_pct.reset_index().melt(id_vars="speed_limit",
                                                        var_name="severity", value_name="pct")
    pivot_sp_pct_long["severity"] = pivot_sp_pct_long["severity"].map(
        {1: "Fatal", 2: "Serious", 3: "Slight"})
    bottom = np.zeros(len(pivot_sp_pct))
    for sev, color in zip(["Fatal", "Serious", "Slight"], sev_colors):
        vals = pivot_sp_pct_long[pivot_sp_pct_long["severity"] == sev]["pct"].values
        ax2.bar(pivot_sp_pct.index.astype(str), vals, bottom=bottom,
                color=color, edgecolor="black", linewidth=0.5, label=sev)
        bottom += vals
    ax2.set_title("Severity Proportion by Speed Limit", fontsize=12)
    ax2.set_xlabel("Speed Limit (mph)", fontsize=11)
    ax2.set_ylabel("Percentage (%)", fontsize=11)
    ax2.legend(title="Severity")
    plt.suptitle("Collision Severity vs Speed Limit", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_severity_by_speed.png", bbox_inches="tight")
    plt.close()
    print("Figure 3 saved: 03_severity_by_speed.png")

    # -----------------------------------------------------------------------
    # Figure 4 -- Severity by light conditions
    # -----------------------------------------------------------------------
    light_labels_map = {
        1: "Daylight", 4: "Dark (lit)", 5: "Dark (unlit)",
        6: "Dark (no light)", 7: "Dark (lighting unknown)",
    }
    df_lt = df.dropna(subset=["light_conditions", "collision_severity"]).copy()
    df_lt["light_label"] = df_lt["light_conditions"].map(light_labels_map).fillna("Other")
    pivot_lt     = df_lt.groupby(["light_label", "collision_severity"]).size().unstack(fill_value=0)
    pivot_lt_pct = pivot_lt.div(pivot_lt.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(12, 5))
    bottom = np.zeros(len(pivot_lt_pct))
    for sev, color, label in zip([1, 2, 3], ["#d62728", "#ff7f0e", "#2ca02c"],
                                  ["Fatal", "Serious", "Slight"]):
        if sev in pivot_lt_pct.columns:
            vals = pivot_lt_pct[sev].values
            ax.bar(pivot_lt_pct.index, vals, bottom=bottom,
                   color=color, edgecolor="black", linewidth=0.5, label=label)
            bottom += vals
    ax.set_title("Collision Severity Distribution by Light Conditions", fontsize=13, pad=12)
    ax.set_xlabel("Light Conditions", fontsize=11)
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.legend(title="Severity", loc="upper right")
    ax.tick_params(axis="x", rotation=30)
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_severity_by_light.png", bbox_inches="tight")
    plt.close()
    print("Figure 4 saved: 04_severity_by_light.png")

    # -----------------------------------------------------------------------
    # Figure 5 -- Severity by road surface conditions
    # -----------------------------------------------------------------------
    surface_labels_map = {
        1: "Dry", 2: "Wet/Damp", 3: "Snow", 4: "Frost/Ice",
        5: "Flood", 6: "Oil/Diesel", 7: "Mud",
    }
    df_rs = df.dropna(subset=["road_surface_conditions", "collision_severity"]).copy()
    df_rs["surface_label"] = df_rs["road_surface_conditions"].map(surface_labels_map).fillna("Other")
    pivot_rs     = df_rs.groupby(["surface_label", "collision_severity"]).size().unstack(fill_value=0)
    pivot_rs_pct = pivot_rs.div(pivot_rs.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(11, 5))
    bottom = np.zeros(len(pivot_rs_pct))
    for sev, color, label in zip([1, 2, 3], ["#d62728", "#ff7f0e", "#2ca02c"],
                                  ["Fatal", "Serious", "Slight"]):
        if sev in pivot_rs_pct.columns:
            vals = pivot_rs_pct[sev].values
            ax.bar(pivot_rs_pct.index, vals, bottom=bottom,
                   color=color, edgecolor="black", linewidth=0.5, label=label)
            bottom += vals
    ax.set_title("Collision Severity Distribution by Road Surface Conditions", fontsize=13, pad=12)
    ax.set_xlabel("Road Surface Condition", fontsize=11)
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.legend(title="Severity", loc="upper right")
    ax.tick_params(axis="x", rotation=30)
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_severity_by_surface.png", bbox_inches="tight")
    plt.close()
    print("Figure 5 saved: 05_severity_by_surface.png")

    # -----------------------------------------------------------------------
    # Figure 6 -- Severity by Open-Meteo weather code
    # -----------------------------------------------------------------------
    def weathercode_to_label(code):
        code = int(code)
        if code == 0:                return "Clear"
        elif code in range(1, 4):    return "Partly Cloudy"
        elif code in range(45, 50):  return "Foggy"
        elif code in range(51, 68):  return "Rainy"
        elif code in range(71, 78):  return "Snow"
        elif code in range(80, 83):  return "Rain Showers"
        elif code in range(95, 100): return "Thunderstorm"
        else:                        return "Overcast/Other"

    df_wc = df.dropna(subset=["weathercode", "collision_severity"]).copy()
    df_wc["weather_label"] = df_wc["weathercode"].apply(weathercode_to_label)
    pivot_wc     = df_wc.groupby(["weather_label", "collision_severity"]).size().unstack(fill_value=0)
    pivot_wc_pct = pivot_wc.div(pivot_wc.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(12, 5))
    bottom = np.zeros(len(pivot_wc_pct))
    for sev, color, label in zip([1, 2, 3], ["#d62728", "#ff7f0e", "#2ca02c"],
                                  ["Fatal", "Serious", "Slight"]):
        if sev in pivot_wc_pct.columns:
            vals = pivot_wc_pct[sev].values
            ax.bar(pivot_wc_pct.index, vals, bottom=bottom,
                   color=color, edgecolor="black", linewidth=0.5, label=label)
            bottom += vals
    ax.set_title("Collision Severity by Weather Conditions (Open-Meteo Sample)", fontsize=13, pad=12)
    ax.set_xlabel("Weather Condition", fontsize=11)
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.legend(title="Severity", loc="upper right")
    ax.tick_params(axis="x", rotation=30)
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_weather_vs_severity.png", bbox_inches="tight")
    plt.close()
    print("Figure 6 saved: 06_weather_vs_severity.png")

    # -----------------------------------------------------------------------
    # Figure 7 -- Driver age KDE by severity
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    colors_sev = {1: "#d62728", 2: "#ff7f0e", 3: "#2ca02c"}
    labels_sev = {1: "Fatal", 2: "Serious", 3: "Slight"}
    for sev in [1, 2, 3]:
        subset = df[(df["collision_severity"] == sev) & df["mean_driver_age"].notnull()]["mean_driver_age"]
        if len(subset) > 10:
            sns.kdeplot(subset, ax=ax, color=colors_sev[sev],
                        label=labels_sev[sev], linewidth=2, fill=False)
    ax.set_title("Driver Age Distribution by Collision Severity", fontsize=13, pad=12)
    ax.set_xlabel("Mean Driver Age (years)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_xlim(16, 90)
    ax.legend(title="Severity")
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_driver_age_severity.png", bbox_inches="tight")
    plt.close()
    print("Figure 7 saved: 07_driver_age_severity.png")

    # -----------------------------------------------------------------------
    # Feature setup and train/test split
    # -----------------------------------------------------------------------
    numerical_features = [
        "speed_limit", "number_of_vehicles", "number_of_casualties",
        "hour", "day_of_week", "mean_driver_age", "casualty_count",
        "temperature_2m", "precipitation", "windspeed_10m",
    ]
    categorical_features = [
        "road_type", "light_conditions", "weather_conditions",
        "road_surface_conditions", "urban_or_rural_area",
        "hour_bucket", "is_weekend", "season", "road_class_simplified", "is_urban",
        "pedestrian_flag", "hgv_flag", "dominant_vehicle_type",
    ]

    numerical_features   = [f for f in numerical_features   if f in df.columns]
    categorical_features = [f for f in categorical_features if f in df.columns]

    print(f"\nNumerical features   ({len(numerical_features)}): {numerical_features}")
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

    feature_cols = numerical_features + categorical_features
    X = df[feature_cols].copy()
    y = df["collision_severity"].astype(int).copy()

    for col in categorical_features:
        X[col] = X[col].astype(str)

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts().sort_index()}")

    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_transformer,   numerical_features),
        ("cat", categorical_transformer, categorical_features),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain set: {X_train.shape[0]:,} rows")
    print(f"Test set:  {X_test.shape[0]:,} rows")
    print(f"Train severity distribution:\n{y_train.value_counts().sort_index()}")
    print(f"Test severity distribution:\n{y_test.value_counts().sort_index()}")

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    # -----------------------------------------------------------------------
    # Model 1: Logistic Regression (baseline)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("MODEL 1: Logistic Regression (Baseline)")
    print("=" * 60)

    lr_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier",   LogisticRegression(
            max_iter=1000, class_weight="balanced",
            random_state=42, solver="lbfgs",
        )),
    ])
    lr_pipeline.fit(X_train, y_train)
    y_pred_lr = lr_pipeline.predict(X_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_lr, target_names=["Fatal", "Serious", "Slight"]))

    f1_per_class_lr = f1_score(y_test, y_pred_lr, average=None, labels=[1, 2, 3])
    lr_metrics = {
        "model_name":         "Logistic Regression",
        "accuracy":           float(accuracy_score(y_test, y_pred_lr)),
        "f1_weighted":        float(f1_score(y_test, y_pred_lr, average="weighted")),
        "f1_fatal":           float(f1_per_class_lr[0]),
        "f1_serious":         float(f1_per_class_lr[1]),
        "f1_slight":          float(f1_per_class_lr[2]),
        "precision_weighted": float(precision_score(y_test, y_pred_lr, average="weighted")),
        "recall_weighted":    float(recall_score(y_test, y_pred_lr, average="weighted")),
        "best_params":        "default",
        "run_at":             datetime.now().isoformat(),
    }
    with open(RES_DIR / "lr_metrics.json", "w") as f:
        json.dump(lr_metrics, f, indent=2)
    print("Metrics saved: lr_metrics.json")

    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred_lr)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Fatal", "Serious", "Slight"],
                yticklabels=["Fatal", "Serious", "Slight"], ax=ax)
    ax.set_title("Logistic Regression -- Confusion Matrix", fontsize=12)
    ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cm_logistic_regression.png", bbox_inches="tight")
    plt.close()

    joblib.dump(lr_pipeline, RES_DIR / "model_lr.joblib")
    print("Model saved: model_lr.joblib")

    # -----------------------------------------------------------------------
    # Model 2: Random Forest (main model) with GridSearchCV
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("MODEL 2: Random Forest (Main Model)")
    print("=" * 60)

    rf_base = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier",   RandomForestClassifier(
            class_weight="balanced", random_state=42, n_jobs=-1,
        )),
    ])
    param_grid_rf = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth":    [10, 20, None],
    }
    rf_grid = GridSearchCV(rf_base, param_grid_rf, cv=cv,
                           scoring="f1_weighted", n_jobs=-1, verbose=1)
    rf_grid.fit(X_train, y_train)

    print(f"\nBest parameters: {rf_grid.best_params_}")
    print(f"Best CV F1 (weighted): {rf_grid.best_score_:.4f}")

    y_pred_rf = rf_grid.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_rf, target_names=["Fatal", "Serious", "Slight"]))

    f1_per_class_rf = f1_score(y_test, y_pred_rf, average=None, labels=[1, 2, 3])
    rf_metrics = {
        "model_name":         "Random Forest",
        "accuracy":           float(accuracy_score(y_test, y_pred_rf)),
        "f1_weighted":        float(f1_score(y_test, y_pred_rf, average="weighted")),
        "f1_fatal":           float(f1_per_class_rf[0]),
        "f1_serious":         float(f1_per_class_rf[1]),
        "f1_slight":          float(f1_per_class_rf[2]),
        "precision_weighted": float(precision_score(y_test, y_pred_rf, average="weighted")),
        "recall_weighted":    float(recall_score(y_test, y_pred_rf, average="weighted")),
        "best_params":        str(rf_grid.best_params_),
        "run_at":             datetime.now().isoformat(),
    }
    with open(RES_DIR / "rf_metrics.json", "w") as f:
        json.dump(rf_metrics, f, indent=2)
    print("Metrics saved: rf_metrics.json")

    fig, ax = plt.subplots(figsize=(6, 5))
    cm_rf = confusion_matrix(y_test, y_pred_rf)
    sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Fatal", "Serious", "Slight"],
                yticklabels=["Fatal", "Serious", "Slight"], ax=ax)
    ax.set_title("Random Forest -- Confusion Matrix", fontsize=12)
    ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cm_random_forest.png", bbox_inches="tight")
    plt.close()

    # Feature importance plot
    best_rf     = rf_grid.best_estimator_
    rf_clf      = best_rf.named_steps["classifier"]
    ohe_cols    = (best_rf.named_steps["preprocessor"]
                   .named_transformers_["cat"]
                   .named_steps["encoder"]
                   .get_feature_names_out(categorical_features).tolist())
    all_feat    = numerical_features + ohe_cols
    importances = rf_clf.feature_importances_
    feat_imp_df = pd.DataFrame({"feature": all_feat, "importance": importances})
    feat_imp_df = feat_imp_df.sort_values("importance", ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=feat_imp_df, x="importance", y="feature",
                color="steelblue", edgecolor="black", linewidth=0.5, ax=ax)
    ax.set_title("Top 20 Feature Importances (Random Forest)", fontsize=13, pad=12)
    ax.set_xlabel("Feature Importance", fontsize=11)
    ax.set_ylabel("")
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_feature_importance.png", bbox_inches="tight")
    plt.close()
    print("Figure 8 saved: 08_feature_importance.png")

    joblib.dump(rf_grid.best_estimator_, RES_DIR / "model_rf.joblib")
    print("Model saved: model_rf.joblib")

    # -----------------------------------------------------------------------
    # Model 3: Gradient Boosting with GridSearchCV
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("MODEL 3: Gradient Boosting")
    print("=" * 60)

    gb_base = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier",   GradientBoostingClassifier(random_state=42)),
    ])
    param_grid_gb = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth":    [3, 5],
    }
    gb_grid = GridSearchCV(gb_base, param_grid_gb, cv=cv,
                           scoring="f1_weighted", n_jobs=-1, verbose=1)
    gb_grid.fit(X_train, y_train)

    print(f"\nBest parameters: {gb_grid.best_params_}")
    y_pred_gb = gb_grid.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_gb, target_names=["Fatal", "Serious", "Slight"]))

    f1_per_class_gb = f1_score(y_test, y_pred_gb, average=None, labels=[1, 2, 3])
    gb_metrics = {
        "model_name":         "Gradient Boosting",
        "accuracy":           float(accuracy_score(y_test, y_pred_gb)),
        "f1_weighted":        float(f1_score(y_test, y_pred_gb, average="weighted")),
        "f1_fatal":           float(f1_per_class_gb[0]),
        "f1_serious":         float(f1_per_class_gb[1]),
        "f1_slight":          float(f1_per_class_gb[2]),
        "precision_weighted": float(precision_score(y_test, y_pred_gb, average="weighted")),
        "recall_weighted":    float(recall_score(y_test, y_pred_gb, average="weighted")),
        "best_params":        str(gb_grid.best_params_),
        "run_at":             datetime.now().isoformat(),
    }
    with open(RES_DIR / "gb_metrics.json", "w") as f:
        json.dump(gb_metrics, f, indent=2)

    fig, ax = plt.subplots(figsize=(6, 5))
    cm_gb = confusion_matrix(y_test, y_pred_gb)
    sns.heatmap(cm_gb, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Fatal", "Serious", "Slight"],
                yticklabels=["Fatal", "Serious", "Slight"], ax=ax)
    ax.set_title("Gradient Boosting -- Confusion Matrix", fontsize=12)
    ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cm_gradient_boosting.png", bbox_inches="tight")
    plt.close()

    joblib.dump(gb_grid.best_estimator_, RES_DIR / "model_gb.joblib")
    print("Model saved: model_gb.joblib")

    # -----------------------------------------------------------------------
    # Model comparison table
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    comparison = pd.DataFrame([lr_metrics, rf_metrics, gb_metrics])
    display_cols = ["model_name", "accuracy", "f1_weighted", "f1_fatal", "f1_serious", "f1_slight"]
    comparison_display = comparison[display_cols].round(4)
    comparison_display.columns = ["Model", "Accuracy", "F1 (Weighted)",
                                   "F1 (Fatal)", "F1 (Serious)", "F1 (Slight)"]
    print(comparison_display.to_string(index=False))

    # -----------------------------------------------------------------------
    # Figure 9 -- ROC curves (one-vs-rest) for all three models
    # -----------------------------------------------------------------------
    y_test_bin  = label_binarize(y_test, classes=[1, 2, 3])
    class_names = ["Fatal", "Serious", "Slight"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    model_info = [
        ("Logistic Regression", lr_pipeline),
        ("Random Forest",       rf_grid.best_estimator_),
        ("Gradient Boosting",   gb_grid.best_estimator_),
    ]
    for ax, (model_name, model) in zip(axes, model_info):
        y_score = model.predict_proba(X_test)
        for i, cls_name in enumerate(class_names):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            auc = roc_auc_score(y_test_bin[:, i], y_score[:, i])
            ax.plot(fpr, tpr, label=f"{cls_name} (AUC={auc:.2f})", linewidth=1.5)
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        ax.set_title(model_name, fontsize=11)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.suptitle("ROC Curves (One-vs-Rest) for All Models", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "09_roc_curves.png", bbox_inches="tight")
    plt.close()
    print("Figure 9 saved: 09_roc_curves.png")

    # -----------------------------------------------------------------------
    # Error analysis and subgroup analysis (Random Forest)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("ERROR ANALYSIS")
    print("=" * 60)

    test_df = X_test.copy()
    test_df["true_severity"]      = y_test.values
    test_df["predicted_severity"] = y_pred_rf

    fatal_true  = test_df[test_df["true_severity"] == 1]
    fatal_wrong = fatal_true[fatal_true["predicted_severity"] != 1]
    print(f"Fatal collisions in test set:    {len(fatal_true)}")
    print(f"Fatal collisions misclassified:  {len(fatal_wrong)} "
          f"({len(fatal_wrong) / max(len(fatal_true), 1) * 100:.1f}%)")
    print(f"Misclassified as:\n{fatal_wrong['predicted_severity'].value_counts()}")

    print("\nSubgroup Analysis: Urban vs Rural")
    if "is_urban" in test_df.columns:
        for val, label in [(1, "Urban"), (0, "Rural")]:
            mask = test_df["is_urban"] == str(val)
            if mask.sum() > 0:
                f1 = f1_score(test_df.loc[mask, "true_severity"],
                              test_df.loc[mask, "predicted_severity"],
                              average="weighted", zero_division=0)
                print(f"  {label}: n={mask.sum():,}, weighted F1={f1:.4f}")

    print("\nSubgroup Analysis: Speed Limit")
    if "speed_limit" in test_df.columns:
        for speed in [30, 60, 70]:
            mask = test_df["speed_limit"] == speed
            if mask.sum() > 50:
                f1 = f1_score(test_df.loc[mask, "true_severity"],
                              test_df.loc[mask, "predicted_severity"],
                              average="weighted", zero_division=0)
                print(f"  Speed {speed}mph: n={mask.sum():,}, weighted F1={f1:.4f}")

    # -----------------------------------------------------------------------
    # Weather-enriched subgroup analysis
    # Compares model performance on the ~3,000 weather-enriched records vs the 
    # full dataset,checking whether weather features add predictive value.
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("WEATHER-ENRICHED SUBGROUP ANALYSIS")
    print("=" * 60)

    weather_cols = ["temperature_2m", "precipitation", "windspeed_10m", "weathercode"]
    enriched_mask = X_test[weather_cols].notna().all(axis=1)
    not_enriched_mask = ~enriched_mask

    print(f"\nTest set breakdown:")
    print(f"  Weather-enriched records : {enriched_mask.sum():,}")
    print(f"  Non-enriched records     : {not_enriched_mask.sum():,}")

    for label, mask in [("Weather-enriched", enriched_mask),
                         ("Non-enriched",     not_enriched_mask)]:
        if mask.sum() > 50:
            f1 = f1_score(y_test[mask], y_pred_rf[mask],
                          average="weighted", zero_division=0)
            f1_fatal = f1_score(y_test[mask], y_pred_rf[mask],
                                average=None, labels=[1, 2, 3],
                                zero_division=0)[0]
            print(f"\n  {label} (n={mask.sum():,}):")
            print(f"    Weighted F1 : {f1:.4f}")
            print(f"    Fatal F1    : {f1_fatal:.4f}")


    # -----------------------------------------------------------------------
    # Key quantitative findings for the research question
    # Which factors contribute most to fatal and serious outcomes...
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("KEY QUANTITATIVE FINDINGS")
    print("=" * 60)

    # Fatal rate by speed limit
    if "speed_limit" in df.columns and "collision_severity" in df.columns:
        print("\nFatal collision rate by speed limit:")
        df_sp_fatal = df.dropna(subset=["speed_limit", "collision_severity"]).copy()
        df_sp_fatal["speed_limit"] = df_sp_fatal["speed_limit"].astype(int)
        for speed in [30, 60, 70]:
            group = df_sp_fatal[df_sp_fatal["speed_limit"] == speed]
            if len(group) > 0:
                fatal_rate = (group["collision_severity"] == 1).sum() / len(group) * 100
                print(f"  {speed}mph: {fatal_rate:.2f}%  (n={len(group):,})")

    # Fatal rate by light conditions
    if "light_conditions" in df.columns:
        print("\nFatal collision rate by light conditions:")
        light_map = {1: "Daylight", 4: "Dark (lit)", 5: "Dark (unlit)", 6: "Dark (no light)"}
        df_lt_fatal = df.dropna(subset=["light_conditions", "collision_severity"]).copy()
        for code, label in light_map.items():
            group = df_lt_fatal[df_lt_fatal["light_conditions"] == code]
            if len(group) > 0:
                fatal_rate = (group["collision_severity"] == 1).sum() / len(group) * 100
                print(f"  {label}: {fatal_rate:.2f}%  (n={len(group):,})")

    # Model comparison - best vs baseline
    print("\nModel performance summary (test set):")
    print(f"  Baseline  - Logistic Regression  weighted F1: {lr_metrics['f1_weighted']:.4f}")
    print(f"  Main      - Random Forest        weighted F1: {rf_metrics['f1_weighted']:.4f}")
    print(f"  Alternate - Gradient Boosting    weighted F1: {gb_metrics['f1_weighted']:.4f}")
    best_model = max([lr_metrics, rf_metrics, gb_metrics], key=lambda x: x["f1_weighted"])
    improvement = (best_model["f1_weighted"] - lr_metrics["f1_weighted"]) / lr_metrics["f1_weighted"] * 100
    print(f"  Best model ({best_model['model_name']}) improves over baseline by {improvement:.1f}%")
    print(f"  Fatal F1  - LR: {lr_metrics['f1_fatal']:.4f} | "
          f"RF: {rf_metrics['f1_fatal']:.4f} | "
          f"GB: {gb_metrics['f1_fatal']:.4f}")

    
    # -----------------------------------------------------------------------
    # Store all model metrics in model_results table
    # -----------------------------------------------------------------------
    all_metrics = [lr_metrics, rf_metrics, gb_metrics]
    metrics_df  = pd.DataFrame(all_metrics)
    metrics_df.to_sql("model_results", conn, if_exists="replace", index=False)

    stored = pd.read_sql("SELECT model_name, accuracy, f1_weighted FROM model_results", conn)
    print("\nmodel_results table stored:")
    print(stored.to_string(index=False))

    assert len(stored) == 3, f"Expected 3 model results, got {len(stored)}"
    print("Validation passed: 3 model results stored.")
    
    # -----------------------------------------------------------------------
    # Prediction demo - decision support demonstration
    # Shows the best model predicting severity for 3 hypothetical collisions
    # Features with no value (e.g. weather enrichment) are set to NaN so the
    # pipeline's SimpleImputer handles them exactly as it does for real records.
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PREDICTION DEMO - DECISION SUPPORT")
    print("=" * 60)

    severity_labels = {1: "FATAL", 2: "SERIOUS", 3: "SLIGHT"}

    scenarios = [
        {
            "description": "Scenario A: 70mph rural road, dark unlit, wet surface, Friday evening",
            "speed_limit": 70, "number_of_vehicles": 2, "number_of_casualties": 1,
            "hour": 22, "day_of_week": 6, "mean_driver_age": 28.0, "casualty_count": 1,
            "temperature_2m": np.nan, "precipitation": np.nan, "windspeed_10m": np.nan,
            "road_type": 2, "light_conditions": 5, "weather_conditions": 2,
            "road_surface_conditions": 2, "urban_or_rural_area": 2,
            "hour_bucket": "Evening", "is_weekend": 0, "season": "Autumn",
            "road_class_simplified": "A", "is_urban": 0,
            "pedestrian_flag": 0, "hgv_flag": 0, "dominant_vehicle_type": 9,
        },
        {
            "description": "Scenario B: 30mph urban road, daylight, dry surface, Monday morning",
            "speed_limit": 30, "number_of_vehicles": 2, "number_of_casualties": 1,
            "hour": 9, "day_of_week": 2, "mean_driver_age": 42.0, "casualty_count": 1,
            "temperature_2m": np.nan, "precipitation": np.nan, "windspeed_10m": np.nan,
            "road_type": 6, "light_conditions": 1, "weather_conditions": 1,
            "road_surface_conditions": 1, "urban_or_rural_area": 1,
            "hour_bucket": "Morning", "is_weekend": 0, "season": "Spring",
            "road_class_simplified": "B", "is_urban": 1,
            "pedestrian_flag": 0, "hgv_flag": 0, "dominant_vehicle_type": 9,
        },
        {
            "description": "Scenario C: 60mph rural road, dark lit, icy surface, HGV involved",
            "speed_limit": 60, "number_of_vehicles": 2, "number_of_casualties": 2,
            "hour": 3, "day_of_week": 7, "mean_driver_age": 51.0, "casualty_count": 2,
            "temperature_2m": np.nan, "precipitation": np.nan, "windspeed_10m": np.nan,
            "road_type": 2, "light_conditions": 4, "weather_conditions": 5,
            "road_surface_conditions": 4, "urban_or_rural_area": 2,
            "hour_bucket": "Night", "is_weekend": 1, "season": "Winter",
            "road_class_simplified": "A", "is_urban": 0,
            "pedestrian_flag": 0, "hgv_flag": 1, "dominant_vehicle_type": 20,
        },
    ]

    best_pipeline = rf_grid.best_estimator_
    for scenario in scenarios:
        desc = scenario.pop("description")
        scenario_df = pd.DataFrame([scenario])
        for col in categorical_features:
            if col in scenario_df.columns:
                scenario_df[col] = scenario_df[col].astype(str)
        # Align columns to what the pipeline expects
        for col in feature_cols:
            if col not in scenario_df.columns:
                scenario_df[col] = np.nan
        scenario_df = scenario_df[feature_cols]
        pred = best_pipeline.predict(scenario_df)[0]
        proba = best_pipeline.predict_proba(scenario_df)[0]
        print(f"\n{desc}")
        print(f"  Predicted severity: {pred} — {severity_labels[pred]}")
        print(f"  Probabilities - Fatal: {proba[0]:.3f} | Serious: {proba[1]:.3f} | Slight: {proba[2]:.3f}")

    
    conn.commit()
    conn.close()
    print("\nSection 3 complete. All figures in outputs/figures/, "
          "metrics in outputs/results/, models serialised to outputs/results/.")


# analysis() is called from run.py via: python run.py --analyse
# Do not run this file directly.