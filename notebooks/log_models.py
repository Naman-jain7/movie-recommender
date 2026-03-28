import dagshub
import mlflow
import os
from dotenv import load_dotenv

load_dotenv()

REPO_OWNER = os.getenv("DAGSHUB_REPO_OWNER")
REPO_NAME = os.getenv("DAGSHUB_REPO_NAME")

dagshub.init(repo_owner=REPO_OWNER, repo_name=REPO_NAME, mlflow=True)


def log_all_models():
    model_paths = [
        "models/df.pkl",
        "models/indices.pkl",
        "models/tfidf.pkl",
        "models/tfidf_matrix.pkl",
    ]

    with mlflow.start_run(run_name="all_models_run"):
        for path in model_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model file not found at {path}")

            mlflow.log_artifact(path, artifact_path="models")
            print(f"Logged {os.path.basename(path)}")

    print("All models logged successfully!")


if __name__ == "__main__":
    log_all_models()
