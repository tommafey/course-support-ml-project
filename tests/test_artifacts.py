import hashlib
import json
from pathlib import Path

from mlflow import MlflowClient


def test_experiment_hashes():
    files = ["pipeline.py", "inputs.py", "app.py", "dags/support.py", "requirements.txt",
             "requirements-api.txt", "requirements-airflow.txt", "Dockerfile"]
    source = hashlib.sha256(b"".join(Path(f).read_bytes() for f in files)).hexdigest()
    train = hashlib.sha256(Path("data/train.csv").read_bytes()).hexdigest()
    eval_data = hashlib.sha256(Path("data/eval.jsonl").read_bytes()).hexdigest()

    results = list(Path("build").glob("*/result.json"))
    assert results, "Сначала запустите обучение"
    client = MlflowClient(tracking_uri="sqlite:///mlflow.db")
    for path in results:
        run_id = json.loads(path.read_text())["run_id"]
        tags = client.get_run(run_id).data.tags
        assert tags["source_sha256"] == source
        assert tags["train_sha256"] == train
        assert tags["eval_sha256"] == eval_data
