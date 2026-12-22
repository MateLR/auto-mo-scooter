from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from prometheus_client import Gauge, start_http_server
from prepare import FEATURES, DATA

OUT = Path("runs")
OUT.mkdir(exist_ok=True)


def scores(model, df):
    y = df.target
    pred = model.predict(df[FEATURES])
    return dict(n=len(df), f1=f1_score(y, pred), recall=recall_score(y, pred),
                precision=precision_score(y, pred))


def monitor():
    train = pd.read_csv(DATA / "train.csv")
    ref = pd.read_csv(DATA / "reference.csv")
    current = pd.read_csv(DATA / "current.csv")
    model = RandomForestClassifier(n_estimators=100, min_samples_leaf=15, random_state=42)
    model.fit(train[FEATURES], train.target)
    joblib.dump(model, OUT / "baseline.pkl")
    shifted = current.copy()
    shifted["age"] += 5
    shifted["minute_cost"] *= 1.2
    shifted = pd.concat([shifted[shifted.target == 0],
                         shifted[shifted.target == 1].sample(frac=0.4, random_state=42)])
    report = Report(metrics=[DataDriftPreset()])
    cols = FEATURES + ["target"]
    report.run(reference_data=ref[cols], current_data=shifted[cols])
    report.save_html(str(OUT / "drift.html"))
    print(report.as_dict()["metrics"][0]["result"])
    rows = {}
    for name, df in [("july", ref), ("august", current), ("simulation", shifted)]:
        rows[name] = scores(model, df)
        for group, part in df.groupby("gender_cd"):
            rows[name + "_" + group] = scores(model, part)
    table = pd.DataFrame(rows).T
    table["recall_gap"] = None
    for name in ["july", "august", "simulation"]:
        table.loc[name, "recall_gap"] = abs(rows[name+"_M"]["recall"] - rows[name+"_F"]["recall"])
    print(table)
    table.to_csv(OUT / "fairness.csv")
    return rows["simulation"]["f1"]


if __name__ == "__main__":
    import sys
    import time
    value = monitor()
    if "serve" in sys.argv:
        Gauge("scooter_f1", "F1 on simulated data").set(value)
        start_http_server(8000)
        while True:
            time.sleep(60)
