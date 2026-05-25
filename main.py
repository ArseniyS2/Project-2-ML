import matplotlib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

matplotlib.use("Agg")
import warnings

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

# ==============================================================
# 1. LOAD DATA
# ==============================================================

train_url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt"
test_url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"

columns = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "class",
    "level",
]

print("=" * 60)
print("NETWORK INTRUSION DETECTION — Experiment Pipeline")
print("=" * 60)

print("\nLoading data...")
df_train = pd.read_csv(train_url, names=columns)
df_test = pd.read_csv(test_url, names=columns)

df_train.drop(columns=["level"], inplace=True)
df_test.drop(columns=["level"], inplace=True)

print(f"  Training set: {df_train.shape[0]} records, {df_train.shape[1]} columns")
print(f"  Test set:     {df_test.shape[0]} records, {df_test.shape[1]} columns")

# ==============================================================
# 2. ENCODE CATEGORICAL FEATURES
# ==============================================================

print("\nEncoding categorical features...")
df_full = pd.concat([df_train, df_test])

cat_cols = ["protocol_type", "service", "flag"]
label_encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    df_full[col] = le.fit_transform(df_full[col])
    label_encoders[col] = le

# ==============================================================
# 3. MAP ATTACKS TO 5 CATEGORIES
# ==============================================================

category_map = {
    "normal": "Normal",
    # DoS
    "neptune": "DoS",
    "back": "DoS",
    "land": "DoS",
    "pod": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "mailbomb": "DoS",
    "apache2": "DoS",
    "processtable": "DoS",
    "udpstorm": "DoS",
    "worm": "DoS",
    # Probe
    "satan": "Probe",
    "ipsweep": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "mscan": "Probe",
    "saint": "Probe",
    # R2L
    "warezclient": "R2L",
    "guess_passwd": "R2L",
    "ftp_write": "R2L",
    "imap": "R2L",
    "phf": "R2L",
    "multihop": "R2L",
    "warezmaster": "R2L",
    "spy": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",
    "snmpguess": "R2L",
    "snmpgetattack": "R2L",
    "httptunnel": "R2L",
    "sendmail": "R2L",
    "named": "R2L",
    # U2R
    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "rootkit": "U2R",
    "perl": "U2R",
    "sqlattack": "U2R",
    "xterm": "U2R",
    "ps": "U2R",
}

df_full["category"] = df_full["class"].map(category_map).fillna("Other")

# ==============================================================
# 4. PREPARE FEATURES AND LABELS
# ==============================================================

df_full.drop(columns=["num_outbound_cmds", "class"], inplace=True)

train_len = len(df_train)
df_train_processed = df_full.iloc[:train_len].copy()
df_test_processed = df_full.iloc[train_len:].copy()

X_train = df_train_processed.drop(columns=["category"])
y_train = df_train_processed["category"]
X_test = df_test_processed.drop(columns=["category"])
y_test = df_test_processed["category"]

print(f"  Features: {X_train.shape[1]}")
print(f"\n  Training class distribution:")
for cls, cnt in y_train.value_counts().items():
    print(f"    {cls:8s}: {cnt:6d}")
print(f"\n  Test class distribution:")
for cls, cnt in y_test.value_counts().items():
    print(f"    {cls:8s}: {cnt:6d}")


# ██████████████████████████████████████████████████████████████
#
#  EXPERIMENT 1: Baseline Random Forest (default parameters)
#
# ██████████████████████████████████████████████████████████████

print("\n")
print("=" * 60)
print("EXPERIMENT 1: Baseline Random Forest (default parameters)")
print("=" * 60)

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
)

print("\nTraining Random Forest...")
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
macro_f1_rf = f1_score(y_test, y_pred_rf, average="macro")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf, digits=4))
print(f">>> Experiment 1 — Macro F1: {macro_f1_rf:.4f} <<<")


# ██████████████████████████████████████████████████████████████
#
#  EXPERIMENT 2: XGBoost + SMOTE + Sample Weights + Features
#
# ██████████████████████████████████████████████████████████████

print("\n")
print("=" * 60)
print("EXPERIMENT 2: XGBoost + SMOTE + Sample Weights + Features")
print("=" * 60)

# --- 2a. Feature Engineering ---
print("\nEngineering features...")


def add_features(df):
    """Create new features that help distinguish R2L/U2R from Normal."""
    df = df.copy()
    # Byte ratio — R2L attacks often have unusual src/dst byte patterns
    df["bytes_ratio"] = df["src_bytes"] / (df["dst_bytes"] + 1)
    # Log-transformed bytes — reduces skew from large DoS packet counts
    df["log_src_bytes"] = np.log1p(df["src_bytes"])
    df["log_dst_bytes"] = np.log1p(df["dst_bytes"])
    # Service rate ratio
    df["srv_count_ratio"] = df["srv_count"] / (df["count"] + 1)
    # Rate difference — captures asymmetric connection patterns
    df["same_diff_rate"] = df["same_srv_rate"] - df["diff_srv_rate"]
    # Host-level error indicator
    df["host_error_sum"] = df["dst_host_serror_rate"] + df["dst_host_rerror_rate"]
    return df


X_train_feat = add_features(X_train)
X_test_feat = add_features(X_test)

print(f"  Features after engineering: {X_train_feat.shape[1]}")

# --- 2b. SMOTE ---
print("\nApplying SMOTE (k=3) to balance classes...")

smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=3)
X_train_res, y_train_res = smote.fit_resample(X_train_feat, y_train)

print("  After SMOTE:")
for cls, cnt in y_train_res.value_counts().items():
    print(f"    {cls:8s}: {cnt:6d}")

# --- 2c. Train XGBoost ---
print("\nTraining XGBoost with sample weights...")

le_target = LabelEncoder()
y_train_encoded = le_target.fit_transform(y_train_res)
y_test_encoded = le_target.transform(y_test)

# Extra weight for rare classes on top of SMOTE
weight_map = {"Normal": 1, "DoS": 1, "Probe": 3, "R2L": 10, "U2R": 20}
sample_weights = np.array([weight_map[c] for c in y_train_res])

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    gamma=0.1,
    random_state=RANDOM_STATE,
    eval_metric="mlogloss",
    tree_method="hist",  # fast on all platforms including Apple Silicon
    verbosity=0,
)

xgb_model.fit(X_train_res, y_train_encoded, sample_weight=sample_weights)

# --- 2d. Evaluate ---
y_pred_xgb_encoded = xgb_model.predict(X_test_feat)
y_pred_xgb = le_target.inverse_transform(y_pred_xgb_encoded)

macro_f1_xgb = f1_score(y_test, y_pred_xgb, average="macro")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_xgb, digits=4))
print(f">>> Experiment 2 — Macro F1: {macro_f1_xgb:.4f} <<<")


# ██████████████████████████████████████████████████████████████
#
#  EXPERIMENT 3: Decision Tree (Tuned parameters)

# ██████████████████████████████████████████████████████████████


print("\n")
print("=" * 60)
print("EXPERIMENT 3: Decision Tree (Tuned parameters)")
print("=" * 60)

tree_model = DecisionTreeClassifier(
    random_state=RANDOM_STATE,
    class_weight="balanced",
    max_depth=20,
    min_samples_split=20,
    min_samples_leaf=20,
)

print("\nTraining Decision Tree...")
tree_model.fit(X_train, y_train)

# --- Predict ---
y_pred_tree = tree_model.predict(X_test)

# --- Evaluate ---
macro_f1_tree = f1_score(y_test, y_pred_tree, average="macro")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_tree, digits=4))
print(f">>> Experiment 3 — Macro F1: {macro_f1_tree:.4f} <<<")

# ██████████████████████████████████████████████████████████████

#  EXPERIMENT 4: Neural Network (MLPClassifier)

# ██████████████████████████████████████████████████████████████

print("\n")
print("=" * 60)
print("EXPERIMENT 4: Neural Network (MLPClassifier)")
print("=" * 60)

mlp_model = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "mlp",
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                batch_size=256,
                learning_rate_init=1e-3,
                early_stopping=False,
                validation_fraction=0.1,
                n_iter_no_change=15,
                max_iter=300,
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

print("\nTraining MLPClassifier...")
mlp_model.fit(X_train, y_train)

# --- Predict ---
y_pred_mlp = mlp_model.predict(X_test)

# --- Evaluate ---
macro_f1_mlp = f1_score(y_test, y_pred_mlp, average="macro")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_mlp, digits=4))
print(f">>> Experiment 4 — Macro F1: {macro_f1_mlp:.4f} <<<")

# ██████████████████████████████████████████████████████████████
#
#  CROSS-VALIDATION (for final model — Experiment 2)
#
# ██████████████████████████████████████████████████████████████

print("\n")
print("=" * 60)
print("CROSS-VALIDATION (5-fold, on training data)")
print("=" * 60)

print("\nRunning 5-fold CV (this may take a few minutes)...")

y_train_cv = le_target.transform(y_train)

cv_pipeline = ImbPipeline(
    [
        ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
        (
            "model",
            XGBClassifier(
                n_estimators=300,
                max_depth=8,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=3,
                gamma=0.1,
                random_state=RANDOM_STATE,
                eval_metric="mlogloss",
                tree_method="hist",
                verbosity=0,
            ),
        ),
    ]
)

cv_scores = cross_val_score(
    cv_pipeline, X_train_feat, y_train_cv, cv=5, scoring="f1_macro"
)

print(f"  CV Macro F1:   {cv_scores.mean():.4f} (± {cv_scores.std():.4f})")
print(f"  Test Macro F1: {macro_f1_xgb:.4f}")
print(f"  Gap (CV - Test): {cv_scores.mean() - macro_f1_xgb:+.4f}")


# ██████████████████████████████████████████████████████████████
#
#  CONFUSION MATRIX (for final model — Experiment 2)
#
# ██████████████████████████████████████████████████████████████

print("\nGenerating confusion matrix...")

labels = ["DoS", "Normal", "Probe", "R2L", "U2R"]
cm = confusion_matrix(y_test, y_pred_xgb, labels=labels)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix — XGBoost + SMOTE (Experiment 2)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("  Saved: confusion_matrix.png")


# ██████████████████████████████████████████████████████████████
#
#  FINAL SUMMARY
#
# ██████████████████████████████████████████████████████████████

print("\n")
print("=" * 60)
print("EXPERIMENTS SUMMARY")
print("=" * 60)
print(f"{'#':<4} {'Description':<45} {'Macro F1 (test)':<16}")
print("-" * 65)
print(f"{'1':<4} {'Random Forest (default)':<45} {macro_f1_rf:<16.4f}")
print(f"{'2':<4} {'XGBoost + SMOTE + weights + features':<45} {macro_f1_xgb:<16.4f}")
print(f"{'3':<4} {'Decision Tree':<45} {macro_f1_tree:<16.4f}")
print(f"{'4':<4} {'MLPClassifier':<45} {macro_f1_mlp:<16.4f}")
print("-" * 65)
print(f"\nBaseline to beat: 0.4700")
print(
    f"Best result:      {macro_f1_xgb:.4f} (+{macro_f1_xgb - 0.47:.4f} over baseline)"
)
print(f"\nCV Macro F1:      {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"Test Macro F1:    {macro_f1_xgb:.4f}")
print("=" * 60)
