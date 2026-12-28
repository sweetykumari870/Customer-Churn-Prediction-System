
# Customer Churn Prediction System

An end-to-end Machine Learning project that predicts customer churn, identifies high-risk customers and provides retention recommendations.

## Project Overview

This project uses machine learning to predict whether a telecom customer is likely to leave a service.

It includes:
- Exploratory Data Analysis
- Data preprocessing and feature engineering
- Multiple ML classification models
- Model evaluation and comparison
- SHAP-based model explainability
- FastAPI prediction service
- Streamlit interactive dashboard
- Docker containerization
- Automated testing

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- SHAP
- SQL
- FastAPI
- Streamlit
- Plotly
- Docker
- Pytest

## Project Structure

customer_churn_project/
- api/
- dashboard/
- data/
- models/
- notebooks/
- tests/
- docs/
- reports/
- sql/
- requirements.txt
- Dockerfile
- docker-compose.yml
- README.md

## Installation

Clone the repository:

```bash
git clone https://github.com/sweetykumari870/Customer-Churn-Prediction-System.git
cd Customer-Churn-Prediction-System
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the API

```bash
python -m uvicorn api.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

## Run the Dashboard

```bash
streamlit run dashboard/app.py
```

## Run Tests

```bash
python -m pytest tests/ -v
```

## Run with Docker

```bash
docker compose up --build -d
```

Access the services:

- API: http://localhost:8000
- API documentation: http://localhost:8000/docs
- Dashboard: http://localhost:8503

## Model Evaluation

The project compares multiple classification algorithms.

Evaluation metrics include:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

Refer to the evaluation reports for actual model performance.

## Business Objective

The goal is to help businesses identify customers at risk of leaving and support data-driven customer retention strategies.

## Author

Sweety Kumari

GitHub:
https://github.com/sweetykumari870
