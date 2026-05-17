# Loan Eligibility Prediction

Student-friendly machine learning project by **KKRGENAI** for predicting whether a loan applicant is eligible or not eligible based on financial and personal profile details.

## Project Overview

Loan eligibility prediction is a practical machine learning use case in finance. Banks and lenders can use historical applicant data to estimate whether a new applicant is likely to qualify for a loan.

This project trains and compares three classification models:

- Logistic Regression
- Decision Tree
- Random Forest

The final trained model predicts loan eligibility using inputs such as income, credit score, existing debt, loan amount, employment history, education, and property area.

## KKRGENAI Information

**Organization:** KKR Gen AI Solutions  
**Website:** https://kkrgenaiinnovations.com/  
**Email:** info@kkrgenaiinnovations.com  
**WhatsApp:** +1 470-861-6312  

**Social Media**

- X: https://x.com/kkr_genai_
- Facebook: https://www.facebook.com/kkrgenaiinnovations
- Instagram: https://www.instagram.com/kkrgenaiinnovations/
- LinkedIn: https://www.linkedin.com/company/kkr-genai-innovations/about/

KKR Gen AI Solutions provides services in artificial intelligence, data analytics, software development, cloud solutions, IT training, and digital innovation.

## Folder Structure

```text
Loan-Eligibility-Prediction/
├── data/
│   └── loan_eligibility_data.csv
├── docs/
│   ├── output_examples.md
│   └── student_execution_guide.md
├── notebooks/
│   └── loan_eligibility_walkthrough.ipynb
├── outputs/
│   └── .gitkeep
├── src/
│   ├── predict.py
│   └── train_model.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Dataset Columns

| Column | Meaning |
|---|---|
| applicant_income | Main applicant monthly income |
| coapplicant_income | Co-applicant monthly income |
| credit_score | Applicant credit score |
| existing_debt | Current monthly debt obligation |
| loan_amount | Requested loan amount |
| loan_term_months | Loan duration in months |
| employment_years | Total employment experience |
| dependents | Number of dependents |
| married | Whether applicant is married |
| self_employed | Whether applicant is self-employed |
| education | Graduate or Not Graduate |
| property_area | Urban, Semiurban, or Rural |
| loan_eligible | Target label: Yes or No |

## Step-by-Step Execution

Use these Bash commands from the project root.

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate the virtual environment

For Git Bash, Linux, or macOS:

```bash
source .venv/Scripts/activate
```

For Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

### 3. Install required packages

```bash
pip install -r requirements.txt
```

### 4. Train the machine learning models

```bash
python src/train_model.py
```

This command will:

- Load the dataset
- Preprocess numeric and categorical columns
- Train Logistic Regression, Decision Tree, and Random Forest models
- Compare model accuracy, precision, recall, and F1-score
- Save the best model inside the `outputs/` folder
- Save charts and evaluation files inside the `outputs/` folder

### 5. Run a sample prediction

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

## Expected Training Output

Example:

```text
Model Comparison
Logistic Regression  accuracy=1.00  f1=1.00
Decision Tree        accuracy=1.00  f1=1.00
Random Forest        accuracy=1.00  f1=1.00

Best model: Logistic Regression
Saved model: outputs/loan_eligibility_model.joblib
```

The included dataset is intentionally simple for student learning, so the sample metrics can be very high. Larger real-world datasets usually produce more varied results.

## Expected Prediction Output

Example:

```text
Loan Eligibility Prediction
Result: Eligible
Confidence: 97.32%
```

More examples are available in [docs/output_examples.md](docs/output_examples.md).

## Student Learning Goals

After completing this project, students will understand:

- How to structure a machine learning project
- How to cleanly separate data, source code, documentation, and outputs
- How to encode categorical data
- How to train classification models
- How to compare model performance
- How to save and reuse a trained model
- How to make predictions from command-line inputs

## Disclaimer

This project is for educational purposes only. Real financial lending decisions require legally compliant, bias-tested, explainable, audited, and human-reviewed systems.

## Contributors

Only:

```text
KKRGENAI <info@kkrgenaiinnovations.com>
```
