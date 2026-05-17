from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "loan_eligibility_data.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"
TARGET_COLUMN = "loan_eligible"
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    """Load the student dataset and perform simple validation."""
    data = pd.read_csv(DATA_PATH)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset must contain the target column: {TARGET_COLUMN}")
    return data


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric_features = features.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = features.select_dtypes(include=["object"]).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )


def build_models(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE)),
            ]
        ),
    }


def plot_model_scores(results: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    plt.bar(results["model"], results["f1_score"], color=["#005f73", "#0a9396", "#ee9b00"])
    plt.title("Loan Eligibility Model F1-Score Comparison")
    plt.xlabel("Model")
    plt.ylabel("F1-Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png")
    plt.close()


def train() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_data()

    x = data.drop(columns=[TARGET_COLUMN])
    y = data[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor = build_preprocessor(x)
    models = build_models(preprocessor)

    rows = []
    trained_models = {}

    for model_name, pipeline in models.items():
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)

        rows.append(
            {
                "model": model_name,
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, pos_label="Yes"),
                "recall": recall_score(y_test, predictions, pos_label="Yes"),
                "f1_score": f1_score(y_test, predictions, pos_label="Yes"),
            }
        )
        trained_models[model_name] = pipeline

    results = pd.DataFrame(rows).sort_values(by="f1_score", ascending=False)
    best_model_name = results.iloc[0]["model"]
    best_model = trained_models[best_model_name]
    best_predictions = best_model.predict(x_test)

    joblib.dump(best_model, OUTPUT_DIR / "loan_eligibility_model.joblib")
    results.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    plot_model_scores(results)

    report_text = []
    report_text.append("Loan Eligibility Prediction - Training Report")
    report_text.append("=" * 52)
    report_text.append(f"Dataset rows: {len(data)}")
    report_text.append(f"Training rows: {len(x_train)}")
    report_text.append(f"Testing rows: {len(x_test)}")
    report_text.append("")
    report_text.append("Model Comparison")
    report_text.append(results.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    report_text.append("")
    report_text.append(f"Best model: {best_model_name}")
    report_text.append("")
    report_text.append("Confusion Matrix")
    report_text.append(str(confusion_matrix(y_test, best_predictions, labels=["No", "Yes"])))
    report_text.append("")
    report_text.append("Classification Report")
    report_text.append(classification_report(y_test, best_predictions))

    (OUTPUT_DIR / "training_report.txt").write_text("\n".join(report_text), encoding="utf-8")

    print("\n".join(report_text))
    print(f"\nSaved model: {OUTPUT_DIR / 'loan_eligibility_model.joblib'}")
    print(f"Saved metrics: {OUTPUT_DIR / 'model_metrics.csv'}")
    print(f"Saved chart: {OUTPUT_DIR / 'model_comparison.png'}")


if __name__ == "__main__":
    train()

