import os
from pathlib import Path
import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient
from scipy.stats import ks_2samp
from sklearn.metrics import f1_score
from prepare import DATA, FEATURES

OUT = Path("runs")
NAME = "scooter"
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:////app/runs/mlflow.db"))


def check():
    train = pd.read_csv(DATA / "train.csv")
    current = pd.read_csv(DATA / "current.csv")
    stats = {c: float(ks_2samp(train[c], current[c]).statistic) for c in FEATURES}
    return {"ks": stats, "drift": max(stats.values()) > float(os.getenv("KS_LIMIT", "0.2"))}


def train():
    from pycaret.classification import ClassificationExperiment
    data = pd.read_csv(DATA / "current.csv")[FEATURES + ["target"]]
    exp = ClassificationExperiment()
    exp.setup(data, target="target", session_id=42, fold=3, n_jobs=1,
              log_experiment=True, experiment_name=NAME, html=False, verbose=False)
    best = exp.compare_models(include=["lr", "dt", "rf", "lightgbm"],
                              sort="F1", errors="raise", verbose=False)
    exp.pull().to_csv(OUT / "models.csv")
    pred = exp.predict_model(best, verbose=False)
    score = f1_score(pred.target, pred.prediction_label)
    if score < float(os.getenv("MIN_F1", "0.55")):
        raise ValueError(f"F1 = {score}")
    exp.save_model(exp.finalize_model(best), str(OUT / "candidate"), verbose=False)
    return {"f1": score, "model": type(best).__name__}


def register(info):
    client = MlflowClient()
    mlflow.set_experiment(NAME)

    def save(model, stage, metrics):
        with mlflow.start_run(run_name=stage):
            mlflow.log_metrics(metrics)
            mlflow.log_param("algorithm", type(model).__name__)
            result = mlflow.sklearn.log_model(model, "model", registered_model_name=NAME)
            version = result.registered_model_version
            client.transition_model_version_stage(NAME, version, stage, archive_existing_versions=True)
            return version

    if not any(v.current_stage == "Production" for v in client.search_model_versions(f"name='{NAME}'")):
        base = joblib.load(OUT / "baseline.pkl")
        ref = pd.read_csv(DATA / "reference.csv")
        save(base, "Production", {"reference_f1": f1_score(ref.target, base.predict(ref[FEATURES]))})
    return {"version": save(joblib.load(OUT / "candidate.pkl"), "Staging",
                            {"holdout_f1": info["f1"]})}
