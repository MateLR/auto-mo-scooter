import json
import requests
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from pipeline import DATA, OUT, FEATURES, NAME, MlflowClient, pd

URL = "http://api:5000"


def evaluate():
    data = pd.read_csv(DATA / "test.csv")
    assert data.party_rk.is_unique
    response = requests.post(URL + "/predict", json=data[["party_rk", *FEATURES]].to_dict("records"),
                             timeout=300)
    response.raise_for_status()
    df = pd.DataFrame(response.json()).merge(data[["party_rk", "target"]], validate="1:1")
    assert len(df) == len(data)
    result = {}
    counts, losses = [], []
    for arm in ["A", "B"]:
        part = df[df.arm == arm]
        if part.empty:
            raise ValueError("Для теста нужны обе группы")
        y, p = part.target, part.prediction
        counts.append([int(sum(y == p)), int(sum(y != p))])
        # Условная стоимость пропуска возврата и ложного прогноза
        loss = 2 * ((y == 1) & (p == 0)) + 1 * ((y == 0) & (p == 1))
        losses.append(loss)
        result[arm] = dict(version=str(int(part.version.iloc[0])), n=len(y),
                           accuracy=accuracy_score(y, p), precision=precision_score(y, p),
                           recall=recall_score(y, p), f1=f1_score(y, p),
                           auc=roc_auc_score(y, part.prob), loss=loss.mean(),
                           matrix=confusion_matrix(y, p).tolist())
    result["accuracy_p"] = chi2_contingency(counts).pvalue
    result["loss_p"] = ttest_ind(*losses, equal_var=False).pvalue
    a, b = result["A"], result["B"]
    promote = b["loss"] < a["loss"] and result["loss_p"] < 0.05 and b["f1"] > a["f1"]
    result["promote"] = bool(promote)
    report = json.dumps(result, indent=2)
    print(report)
    (OUT / "ab.json").write_text(report)
    if promote:
        MlflowClient().transition_model_version_stage(NAME, b["version"], "Production",
                                                      archive_existing_versions=True)
        requests.post(URL + "/traffic", json={"percent_b": 0}, timeout=10).raise_for_status()


if __name__ == "__main__":
    evaluate()

