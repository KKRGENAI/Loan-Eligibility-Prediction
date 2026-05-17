# Output Examples

These examples show what students can expect after running the project.

## Training Command

```bash
python src/train_model.py
```

## Example Training Output

```text
Loan Eligibility Prediction - Training Report
====================================================
Dataset rows: 70
Training rows: 52
Testing rows: 18

Model Comparison
              model  accuracy  precision  recall  f1_score
Logistic Regression      1.00       1.00    1.00      1.00
      Decision Tree      1.00       1.00    1.00      1.00
      Random Forest      1.00       1.00    1.00      1.00

Best model: Logistic Regression

Saved model: outputs/loan_eligibility_model.joblib
Saved metrics: outputs/model_metrics.csv
Saved chart: outputs/model_comparison.png
```

The included dataset is intentionally simple for student learning, so the sample metrics can be very high. Larger real-world datasets usually produce more varied results.

## Eligible Applicant Prediction

Command:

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

Output:

```text
Loan Eligibility Prediction
Result: Eligible
Confidence: 97.32%
```

## Not Eligible Applicant Prediction

Command:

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

Output:

```text
Loan Eligibility Prediction
Result: Not Eligible
Confidence: 99.77%
```
