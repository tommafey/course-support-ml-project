import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import mlflow
import sklearn
from pydantic import ValidationError
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from inputs import Message

THRESHOLD = 0.80
TRAIN = Path("data/train.csv")
EVAL = Path("data/eval.jsonl")


def prepare():
    with TRAIN.open(encoding="utf-8") as f:
        train = list(csv.DictReader(f))
    cases = [json.loads(line) for line in EVAL.read_text(encoding="utf-8").splitlines()]
    if len(train) != 60 or len({case["id"] for case in cases}) != 20 or len(cases) != 20:
        raise ValueError("Проверьте размер данных и уникальность ID")
    if {row["text"] for row in train} & {case["text"] for case in cases}:
        raise ValueError("В eval попал текст из обучения")
    joblib.dump((train, cases), work / "data.joblib")


def evaluate():
    train, cases = joblib.load(work / "data.joblib")
    vectorizer = TfidfVectorizer()
    classifier = LogisticRegression(random_state=42)
    if version == "candidate":
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    if version == "control":
        classifier = DummyClassifier(strategy="most_frequent")

    model = make_pipeline(vectorizer, classifier)
    model.fit([row["text"] for row in train], [row["label"] for row in train])
    inference_ms = []
    for case in cases:
        try:
            message = Message(text=case["text"])
            start = time.perf_counter()
            case["prediction"] = model.predict([message.text])[0]
            inference_ms.append((time.perf_counter() - start) * 1000)
        except ValidationError:
            case["prediction"] = "invalid"

    valid = [c for c in cases if c["expected"] != "invalid"]
    invalid = [c for c in cases if c["expected"] == "invalid"]
    correct = sum(c["expected"] == c["prediction"] for c in valid)
    rejected = sum(c["prediction"] == "invalid" for c in invalid)
    metrics = {
        "accuracy": correct / len(valid),
        "valid": len(valid),
        "rejected": rejected,
        "mean_inference_ms": sum(inference_ms) / len(inference_ms),
    }

    mlflow.set_experiment("course-support")
    with mlflow.start_run(run_name=version) as run:
        files = ["pipeline.py", "inputs.py", "app.py", "dags/support.py", "requirements.txt",
                 "requirements-api.txt", "requirements-airflow.txt", "Dockerfile"]
        source = hashlib.sha256(b"".join(Path(f).read_bytes() for f in files)).hexdigest()
        mlflow.set_tags({"source_sha256": source, "version": version,
                         "train_sha256": hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
                         "eval_sha256": hashlib.sha256(EVAL.read_bytes()).hexdigest()})
        mlflow.log_params({"python": platform.python_version(), "sklearn": sklearn.__version__,
                           "mlflow": mlflow.__version__, "train_rows": len(train),
                           "analyzer": vectorizer.analyzer, "ngrams": vectorizer.ngram_range,
                           "classifier": str(classifier), "threshold": THRESHOLD,
                           "command": f"python pipeline.py all {version}"})
        mlflow.log_metrics(metrics)
        mlflow.log_dict(cases, "predictions.json")
        mlflow.log_artifact("requirements.txt")
        mlflow.log_artifact("requirements-api.txt")
        result = dict(metrics, version=version, source_sha256=source, run_id=run.info.run_id)
        joblib.dump(dict(result, model=model), work / "model.joblib")
        (work / "result.json").write_text(json.dumps(result, indent=2))
        print(result)


def check(result):
    return (result["valid"] == 18 and result["accuracy"] >= THRESHOLD
            and result["rejected"] == 2)


def validate():
    result = json.loads((work / "result.json").read_text())
    if not check(result):
        raise SystemExit("BLOCKED: проверка качества не пройдена")
    print("PASS", result["accuracy"])
    return result


def publish():
    result = validate()
    bundle = joblib.load(work / "model.joblib")
    if bundle["run_id"] != result["run_id"]:
        raise ValueError("Модель и оценка из разных запусков")
    with mlflow.start_run(run_id=result["run_id"]):
        info = mlflow.sklearn.log_model(
            bundle["model"], name="classifier", serialization_format="skops",
            pip_requirements="requirements-api.txt"
        )
        registered = mlflow.register_model(info.model_uri, "course-support")
    bundle["registry"] = registered.version
    releases = Path("build/releases")
    releases.mkdir(exist_ok=True)
    joblib.dump(bundle, releases / f"{version}.tmp")
    (releases / f"{version}.tmp").replace(releases / f"{version}.joblib")
    print("PUBLISHED", version, registered.version, result["run_id"])


if __name__ == "__main__":
    steps = {"prepare": prepare, "evaluate": evaluate, "validate": validate, "publish": publish}
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=[*steps, "all"])
    parser.add_argument("version", choices=["baseline", "candidate", "control"])
    args = parser.parse_args()
    version = args.version
    work = Path("build") / version
    work.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    if args.step == "all":
        prepare()
        evaluate()
        publish()  # Перед регистрацией вызывается validate()
    else:
        steps[args.step]()
