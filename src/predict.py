import argparse
from pathlib import Path

import joblib
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "outputs" / "loan_eligibility_model.joblib"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict loan eligibility for one applicant.")
    parser.add_argument("--applicant_income", type=float, required=True)
    parser.add_argument("--coapplicant_income", type=float, required=True)
    parser.add_argument("--credit_score", type=float, required=True)
    parser.add_argument("--existing_debt", type=float, required=True)
    parser.add_argument("--loan_amount", type=float, required=True)
    parser.add_argument("--loan_term_months", type=float, required=True)
    parser.add_argument("--employment_years", type=float, required=True)
    parser.add_argument("--dependents", type=int, required=True)
    parser.add_argument("--married", choices=["Yes", "No"], required=True)
    parser.add_argument("--self_employed", choices=["Yes", "No"], required=True)
    parser.add_argument("--education", choices=["Graduate", "Not Graduate"], required=True)
    parser.add_argument("--property_area", choices=["Urban", "Semiurban", "Rural"], required=True)
    return parser


def predict(args: argparse.Namespace) -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run this first: python src/train_model.py"
        )

    model = joblib.load(MODEL_PATH)
    applicant = pd.DataFrame(
        [
            {
                "applicant_income": args.applicant_income,
                "coapplicant_income": args.coapplicant_income,
                "credit_score": args.credit_score,
                "existing_debt": args.existing_debt,
                "loan_amount": args.loan_amount,
                "loan_term_months": args.loan_term_months,
                "employment_years": args.employment_years,
                "dependents": args.dependents,
                "married": args.married,
                "self_employed": args.self_employed,
                "education": args.education,
                "property_area": args.property_area,
            }
        ]
    )

    prediction = model.predict(applicant)[0]
    probabilities = model.predict_proba(applicant)[0]
    class_to_probability = dict(zip(model.classes_, probabilities))
    confidence = class_to_probability[prediction] * 100
    readable_result = "Eligible" if prediction == "Yes" else "Not Eligible"

    print("Loan Eligibility Prediction")
    print(f"Result: {readable_result}")
    print(f"Confidence: {confidence:.2f}%")


if __name__ == "__main__":
    parser = build_parser()
    predict(parser.parse_args())

