from datetime import datetime
import requests
from airflow.decorators import dag, task


def call(path, body=None):
    response = requests.post("http://worker:5001/" + path, json=body, timeout=1800)
    response.raise_for_status()
    print(response.text)
    return response.json()


@dag(start_date=datetime(2024, 1, 1), schedule="@daily", catchup=False, max_active_runs=1)
def scooter():
    @task.short_circuit
    def drift():
        return call("check")["drift"]

    @task
    def retrain():
        return call("train")

    @task
    def registry(info):
        return call("register", info)

    result = retrain()
    drift() >> result
    registry(result)


scooter()
