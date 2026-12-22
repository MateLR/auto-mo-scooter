import unittest
from unittest.mock import patch
from app import app, group
from pipeline import check
from prepare import DATA, FEATURES, pd


class TestScooter(unittest.TestCase):
    def test_windows(self):
        for name in ["train", "reference", "current", "test"]:
            df = pd.read_csv(DATA / f"{name}.csv")
            self.assertTrue(df.party_rk.is_unique)
            self.assertEqual(set(df.target), {0, 1})
            self.assertFalse(df[FEATURES].isna().any().any())
            self.assertFalse({"party_rk", "gender_cd", "target"} & set(FEATURES))

    def test_no_drift(self):
        frame = pd.read_csv(DATA / "train.csv")
        with patch("pipeline.pd.read_csv", return_value=frame):
            self.assertFalse(check()["drift"])

    def test_traffic(self):
        with app.test_client() as client:
            for percent in [0, 30, 50, 100]:
                client.post("/traffic", json={"percent_b": percent})
                count = sum(group(i) == "B" for i in range(10000))
                self.assertLess(abs(count / 100 - percent), 2)
            self.assertEqual(client.post("/traffic", json={"percent_b": 101}).status_code, 400)
            client.post("/traffic", json={"percent_b": 50})
