from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

root = Path(__file__).resolve().parents[1]

with DAG("course_support", schedule=None, catchup=False, max_active_runs=1) as dag:
    tasks = []
    for step in ["prepare", "evaluate", "validate", "publish"]:
        task = BashOperator(
            task_id=step,
            cwd=str(root),
            bash_command=f'.venv/bin/python pipeline.py {step} "$MODEL_VERSION"',
            env={"MODEL_VERSION": "{{ dag_run.conf.get('version', 'candidate') }}"},
            append_env=True,
        )
        tasks.append(task)

    prepare, evaluate, validate, publish = tasks
    prepare >> evaluate >> validate >> publish
