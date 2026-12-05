
import joblib
import pandas as pd

features = [
    "files_changed",
    "lines_changed",
    "deps_updated",
    "test_duration_trend",
    "author_recent_commits",
]

# Controlled synthetic HIGH-risk scenario
values = [[30, 1200, 8, 0.30, 5]]

model = joblib.load("ml/model.joblib")
X = pd.DataFrame(values, columns=features)

prob = float(model.predict_proba(X)[0][1])
level = "LOW" if prob < 0.30 else "MEDIUM" if prob < 0.60 else "HIGH"

print(f"Controlled demo risk: {level} ({prob:.3f})")

body = (
    "## Controlled HIGH-risk demonstration\n\n"
    "**Note:** This is a synthetic test scenario, not the actual PR risk.\n\n"
    f"- Predicted risk: **{level} ({prob:.3f})**\n"
    f"- Files changed: {values[0][0]}\n"
    f"- Lines changed: {values[0][1]}\n"
    f"- Dependencies updated: {values[0][2]}\n"
)

with open("high_risk_demo_comment.md", "w", encoding="utf-8") as f:
    f.write(body)
