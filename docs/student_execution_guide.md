# Student Execution Guide

This guide explains how to run the Loan Eligibility Prediction project from start to finish.

## 1. What You Will Build

You will build a machine learning classifier that predicts whether a loan applicant is:

- Eligible
- Not Eligible

The model studies applicant information like income, credit score, debt, employment years, loan amount, education, and property area.

## 2. Tools Required

Install these before starting:

- Python 3.10 or newer
- Git Bash, Windows Terminal, or any terminal
- Visual Studio Code or another code editor

## 3. Open the Project Folder

```bash
cd Loan-Eligibility-Prediction
```

## 4. Create Virtual Environment

```bash
python -m venv .venv
```

## 5. Activate Virtual Environment

Git Bash:

```bash
source .venv/Scripts/activate
```

PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

## 6. Install Libraries

```bash
pip install -r requirements.txt
```

## 7. Understand the Dataset

Open:

```text
data/loan_eligibility_data.csv
```

Important columns:

- `credit_score`: Higher score usually improves eligibility
- `applicant_income`: Higher income usually improves eligibility
- `existing_debt`: Higher debt can reduce eligibility
- `loan_amount`: Very large loan amount can reduce eligibility
- `employment_years`: More stable employment can improve eligibility
- `loan_eligible`: The answer the model learns to predict

## 8. Train the Model

```bash
python src/train_model.py
```

After training, check the `outputs/` folder.

You should see:

- `loan_eligibility_model.joblib`
- `model_metrics.csv`
- `model_comparison.png`
- `training_report.txt`

## 9. Make a Prediction

```bash
python src/predict.py \
  --applicant_income 7200 \
  --coapplicant_income 1800 \
  --credit_score 735 \
  --existing_debt 900 \
  --loan_amount 185000 \
  --loan_term_months 360 \
  --employment_years 6 \
  --dependents 1 \
  --married Yes \
  --self_employed No \
  --education Graduate \
  --property_area Urban
```

## 10. Try a Not Eligible Example

```bash
python src/predict.py \
  --applicant_income 3100 \
  --coapplicant_income 0 \
  --credit_score 575 \
  --existing_debt 1450 \
  --loan_amount 130000 \
  --loan_term_months 360 \
  --employment_years 1 \
  --dependents 2 \
  --married No \
  --self_employed No \
  --education "Not Graduate" \
  --property_area Rural
```

## 11. Common Errors

### Error: Trained model not found

Fix:

```bash
python src/train_model.py
```

### Error: No module named pandas

Fix:

```bash
pip install -r requirements.txt
```

### Error: Invalid choice

Use the exact allowed values:

- `married`: Yes or No
- `self_employed`: Yes or No
- `education`: Graduate or Not Graduate
- `property_area`: Urban, Semiurban, or Rural

## 12. Project Improvement Ideas

Students can extend this project by:

- Adding more rows to the dataset
- Adding a Streamlit web app
- Testing more models
- Adding cross-validation
- Explaining predictions using feature importance
- Checking fairness across different applicant groups

## 13. Important Note

This project is only for learning. Real loan approval systems must follow financial regulations, privacy rules, explainability requirements, and fairness checks.

