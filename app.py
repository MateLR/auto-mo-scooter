import hashlib
import json
from datetime import datetime, timezone
from functools import lru_cache

from flask import Flask, request
from pipeline import NAME, OUT, FEATURES, MlflowClient, mlflow, pd

app = Flask(__name__)
share = 50


@app.post("/traffic")
def traffic():
    global share
    value = request.get_json()["percent_b"]
    if not isinstance(value, int) or not 0 <= value <= 100:
        return {"error": "percent_b must be between 0 and 100"}, 400
    share = value
    return {"percent_b": share}


def group(uid):
    bucket = int(hashlib.sha256(str(uid).encode()).hexdigest(), 16) % 100
    return "B" if bucket < share else "A"


@lru_cache(maxsize=4)
def load(version):
    return mlflow.sklearn.load_model(f"models:/{NAME}/{version}")


@app.post("/predict")
def predict():
    body = request.get_json()
    df = pd.DataFrame(body if isinstance(body, list) else [body])
    df["arm"] = df.party_rk.map(group)
    versions = {v.current_stage: v.version for v in MlflowClient().get_latest_versions(NAME)}
    if "Staging" not in versions and "Production" in versions:
        df["arm"] = "A"
    for arm, part in df.groupby("arm"):
        stage = "Production" if arm == "A" else "Staging"
        if stage not in versions:
            return {"error": "No model in " + stage}, 409
        version = versions[stage]
        df.loc[part.index, "version"] = version
        df.loc[part.index, "prob"] = load(version).predict_proba(part[FEATURES])[:, 1]
    df["prediction"] = (df.prob >= 0.5).astype(int)
    df["time"] = datetime.now(timezone.utc).isoformat()
    rows = json.loads(df.to_json(orient="records"))
    with (OUT / "requests.jsonl").open("a") as log:
        for row in rows:
            print(json.dumps(row), file=log)
    return rows


if __name__ == "__main__":
    app.run(host="0.0.0.0", threaded=False)

