# 🧠 FastAPI XGBoost Model Trainer with MLflow Logging

This project provides a simple FastAPI-based REST API that trains an XGBoost classification model on a given CSV dataset (e.g., `ml_templates/churn.csv`) and logs experiment metadata to MLflow.

## 🚀 Features

- 🔁 Endpoint to trigger training pipeline via POST request
- 📊 Uses XGBoost for training on tabular data
- 🧪 Logs metrics, parameters, and artifacts to **MLflow**
- ✅ Automatically handles data preprocessing
- 📂 Supports local datasets (`ml_templates/*.csv`)

---

## 📁 Project Structure

