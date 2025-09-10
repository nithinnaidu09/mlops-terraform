import re

def parse_ml_command(command: str) -> dict:
    command = command.lower()

    config = {
        "model": "xgboost",
        "data_path": "",
        "track_with": "mlflow",
    }

    # Match S3 or local paths like ml_templates/churn.csv
    s3_match = re.search(r's3://[^\s]+', command)
    local_match = re.search(r'(ml_templates/[\w\-.]+\.csv)', command)

    if s3_match:
        config["data_path"] = s3_match.group(0)
    elif local_match:
        config["data_path"] = local_match.group(0)

    return config if config["data_path"] else None
