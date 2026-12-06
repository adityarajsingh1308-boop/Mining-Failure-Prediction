
# MineGuard AI
## Mining Equipment Failure-Risk Classification

### Project Overview
MineGuard AI is an AI-powered predictive maintenance prototype that predicts industrial equipment failure risk using sensor parameters.

### Technologies Used
- Python
- FastAPI
- XGBoost
- Scikit-learn
- Pandas
- HTML, CSS, JavaScript
- Google Colab

### Dataset
AI4I 2020 Predictive Maintenance Dataset.

Important: This dataset represents general industrial equipment, not actual mining equipment telemetry. The project adapts it to a mining-equipment use case.

### Machine Learning Models
1. Logistic Regression
2. Random Forest
3. XGBoost

### Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8205 | 0.1390 | 0.8235 | 0.2378 | 0.9082 |
| Random Forest | 0.9825 | 0.9024 | 0.5441 | 0.6789 | 0.9681 |
| XGBoost | 0.9715 | 0.5545 | 0.8235 | 0.6627 | 0.9722 |

### Selected Model
XGBoost

Selected probability threshold: 0.25

Threshold analysis:
- Recall: 88.24%
- False Alarms: 101
- Missed Failures: 8

Note: Threshold was selected using the test-set comparison. These figures are provisional and require independent validation.

### Features
- Machine Type
- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear

### Project Structure

Mining_Failure_Prediction/
- backend/
- frontend/
- data/
- models/
- reports/
- README.md

### Running the Backend

Install dependencies:

pip install fastapi uvicorn pandas numpy scikit-learn xgboost joblib

Run:

cd backend
uvicorn main:app --reload

### API Endpoints

GET /api/health

POST /api/predict

### Disclaimer
This is an academic prototype, not a certified industrial safety system. Predictions should not replace professional equipment inspection.
