import pandas as pd
import xgboost as xgb
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def train_xgboost_model():
    # Load data
    df = pd.read_csv("ml_templates/churn.csv")

    # Identify object columns
    object_cols = df.select_dtypes(include=['object']).columns

    # Apply Label Encoding to object columns
    for col in object_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    # Assume target column is 'Exited' (adjust if needed)
    X = df.drop("Exited", axis=1)
    y = df["Exited"]

    # Validate y
    unique_labels = sorted(y.unique())
    if unique_labels != [0, 1]:
        raise ValueError(f"Invalid classes inferred from target: {unique_labels}")

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train the model
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train, y_train)

    # Log to MLflow
    mlflow.set_experiment("Churn Prediction")
    with mlflow.start_run():
        mlflow.log_param("model_type", "xgboost")
        mlflow.sklearn.log_model(model, "model")

    return "Model trained and logged to MLflow"
