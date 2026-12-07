
# Customer Intelligence Platform

An end-to-end machine learning platform for banking
customer churn prediction, explainable AI, experiment
tracking and interactive model serving.

## Project Objective

Predict customers who are likely to leave the bank
and support proactive customer retention strategies.

## Dataset

- Banking Customer Churn Dataset
- Total customers: 10,000
- Training samples: 6,000
- Validation samples: 2,000
- Testing samples: 2,000
- Raw input features: 10
- Transformed features: 11

## Technologies Used

- Python
- SQL and SQLite
- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- TensorFlow and Keras
- SHAP
- MLflow
- FastAPI
- Streamlit
- Docker configuration

## Machine Learning Models

1. Logistic Regression
2. Random Forest
3. XGBoost
4. Artificial Neural Network
5. Hyperparameter-tuned XGBoost

## Model Comparison

| Model | Validation Accuracy | ROC-AUC | F1 Score |
|---|---:|---:|---:|
| Logistic Regression | 80.90% | 0.7567 | 0.3130 |
| Random Forest | 85.95% | 0.8601 | 0.5475 |
| XGBoost | 86.15% | 0.8599 | 0.5771 |
| ANN | 85.50% | 0.8500 | 0.5215 |
| Tuned XGBoost | 86.20% | 0.8595 | 0.5728 |

## Final Test Performance

Selected model: XGBoost

| Metric | Score |
|---|---:|
| Accuracy | 84.50% |
| Precision | 61.15% |
| Recall | 65.36% |
| F1 Score | 63.18% |
| ROC-AUC | 0.8658 |
| Average Precision | 0.7153 |
| Optimized Threshold | 0.31 |

## Threshold Optimization

Validation recall improved from 46.44% to 65.36%.

Validation F1-score improved from 57.71% to 64.41%.

## System Architecture

```mermaid
flowchart TD
    A[Banking Dataset] --> B[SQL Database]
    B --> C[EDA]
    C --> D[Preprocessing]
    D --> E[Model Training]
    E --> F[Model Evaluation]
    F --> G[XGBoost Selection]
    G --> H[Threshold Optimization]
    H --> I[Final Model]
    I --> J[SHAP Explainability]
    I --> K[MLflow Tracking]
    I --> L[FastAPI Backend]
    L <--> M[Streamlit Dashboard]
```

## SHAP Explainability

The most influential features were:

- Age
- Number of Products
- Active Membership

![SHAP Importance](results/shap_global.png)

![SHAP Beeswarm](results/shap_beeswarm.png)

![SHAP Waterfall](results/shap_waterfall.png)

## MLflow Experiment Tracking

Six experiment runs were recorded, including the final
optimized XGBoost model.

## Run Locally

Use a compatible Python version.

Install dependencies:

```bash
pip install -r requirements.txt
```

Start FastAPI:

```bash
python -m uvicorn api:app --port 8000
```

Open a separate terminal and start Streamlit:

```bash
python -m streamlit run app.py
```

Dashboard: http://localhost:8501

API documentation: http://localhost:8000/docs

## Docker

Docker configuration files are provided.

```bash
docker compose up --build -d
```

Docker execution has not yet been verified due to
local hardware virtualization configuration.

## Project Status

- Model training completed
- Model evaluation completed
- SHAP explainability completed
- MLflow experiment tracking completed
- Model serialization verified
- FastAPI tested in Google Colab
- Streamlit dashboard rendered in Google Colab
- Docker configuration prepared; execution pending

## Limitations

The model is an educational prototype. Its scores are
not verified calibrated probabilities. Fairness and
performance on real banking populations require
further evaluation before production use.
