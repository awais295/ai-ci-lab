
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

# Original 3 features
ORIGINAL_FEATURES = [
    "files_changed",
    "lines_changed",
    "deps_updated"
]

# Enhanced 5 features
ENHANCED_FEATURES = ORIGINAL_FEATURES + [
    "test_duration_trend",
    "author_recent_commits"
]

df = pd.read_csv("ml/build_history.csv")

# Same train/test split for fair comparison
train_idx, test_idx = train_test_split(
    df.index,
    test_size=0.25,
    stratify=df["failed"],
    random_state=42
)

y_train = df.loc[train_idx, "failed"]
y_test = df.loc[test_idx, "failed"]

models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Random Forest": RandomForestClassifier(
        random_state=42,
        n_estimators=200
    )
}

results = {}

for feature_name, features in [
    ("Original 3 features", ORIGINAL_FEATURES),
    ("Enhanced 5 features", ENHANCED_FEATURES)
]:
    print(f"\n===== {feature_name} =====")

    X_train = df.loc[train_idx, features]
    X_test = df.loc[test_idx, features]

    for model_name, model_class in models.items():
        model = model_class
        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        tn, fp, fn, tp = confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).ravel()

        far = fp / (fp + tn) if (fp + tn) else 0.0
        precision = precision_score(
            y_test, pred, zero_division=0
        )
        recall = recall_score(
            y_test, pred, zero_division=0
        )

        results[(feature_name, model_name)] = (
            precision, recall, far
        )

        print(
            f"{model_name}: "
            f"precision={precision:.3f}, "
            f"recall={recall:.3f}, "
            f"false_alarm_rate={far:.3f}"
        )

# Save the enhanced Logistic Regression model
final_model = LogisticRegression(max_iter=5000)
final_model.fit(
    df[ENHANCED_FEATURES],
    df["failed"]
)

joblib.dump(final_model, "ml/model.joblib")
print("\nSaved enhanced model to ml/model.joblib")
