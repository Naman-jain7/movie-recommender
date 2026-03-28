import dagshub
import mlflow
import mlflow.tensorflow
import tensorflow as tf
import os
from dotenv import load_dotenv

load_dotenv()

REPO_OWNER = os.getenv("DAGSHUB_REPO_OWNER")
REPO_NAME = os.getenv("DAGSHUB_REPO_NAME")

dagshub.init(repo_owner=REPO_OWNER, repo_name=REPO_NAME, mlflow=True)


def log_df_model():
    MODEL_PATH = "models/df.pkl"
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

    mlflow.log_artifact(MODEL_PATH)
    print("Logged df.pkl to Dagshub")


def log_indices_model():
    MODEL_PATH = "models/indices.pkl"
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

    mlflow.log_artifact(MODEL_PATH)
    print("Logged indices.pkl to Dagshub")


def log_tfidf_model():
    MODEL_PATH = "models/tfidf.pkl"
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

    mlflow.log_artifact(MODEL_PATH)
    print("Logged tfidf.pkl to Dagshub")


def log_tfidf_matrix_model():
    MODEL_PATH = "models/tfidf_matrix.pkl"
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

    mlflow.log_artifact(MODEL_PATH)
    print("Logged tfidf_matrix.pkl to Dagshub")


def log_all_models():
    log_df_model()
    log_indices_model()
    log_tfidf_model()
    log_tfidf_matrix_model()
    print("All models logged successfully!")


if __name__ == "__main__":
    log_all_models()
