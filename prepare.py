from pathlib import Path
import pandas as pd

DATA = Path("data")
FEATURES = ["age", "minute_cost", "distance_km", "minutes", "hour", "weekday",
            "previous", "gap", "price"]


def prepare():
    DATA.mkdir(exist_ok=True)
    file = DATA / "rides.csv"
    if not file.exists():
        from urllib.request import urlretrieve
        urlretrieve("https://dano.hse.ru/mirror/pubs/share/987942268.csv", file)
    d = pd.read_csv(file)
    print("Поездок", len(d), "клиентов", d.party_rk.nunique())
    for col in ["book_start_dttm", "book_end_dttm", "local_book_start_dttm"]:
        d[col] = pd.to_datetime(d[col], format="mixed", errors="coerce")
    d = d.dropna(subset=["party_rk", "book_start_dttm", "book_end_dttm"])
    d = d.sort_values(["party_rk", "book_start_dttm", "order_rk"])
    users = d.groupby("party_rk")
    start = d.book_start_dttm
    end = d.book_end_dttm
    d["previous"] = users.cumcount()
    d["gap"] = users.book_start_dttm.diff().dt.total_seconds().div(86400).fillna(-1)
    d["minutes"] = (end - start).dt.total_seconds() / 60
    d["hour"] = d.local_book_start_dttm.dt.hour
    d["weekday"] = d.local_book_start_dttm.dt.weekday
    d["price"] = d.nominal_price_rub_amt
    # Для одновременных аренд ищем первый старт после конца поездки.
    import numpy as np
    labels = np.zeros(len(d), dtype=int)
    for idx in users.indices.values():
        times = start.values[idx]
        finish = end.values[idx]
        j = times.searchsorted(finish, side="right")
        labels[idx] = (j < len(idx)) & (times[j.clip(max=len(idx)-1)] <= finish + np.timedelta64(14, "D"))
    d["target"] = labels
    d = d[(d.minutes > 0) & (end + pd.Timedelta(days=14) <= start.max())]
    windows = {"train": ("04-01", "06-16"), "reference": ("07-01", "07-17"),
               "current": ("08-01", "08-17"), "test": ("09-01", "10-07")}
    for name, (left, right) in windows.items():
        part = d[(d.book_end_dttm >= "2024-" + left) & (d.book_end_dttm < "2024-" + right)]
        part = part.sort_values("book_end_dttm").drop_duplicates("party_rk")
        part = part[["party_rk", "gender_cd", *FEATURES, "target"]].dropna(subset=FEATURES)
        print(name, len(part), round(part.target.mean(), 4), part.gender_cd.value_counts().to_dict())
        part.to_csv(DATA / f"{name}.csv", index=False)


if __name__ == "__main__":
    prepare()
