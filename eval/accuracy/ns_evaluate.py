#!/usr/bin/env python3
"""NeMo-Skills' grading and metrics for eval/accuracy_eval.py; runs in NeMo-Skills' venv.

    <ns-python> eval/accuracy/ns_evaluate.py <jobs.json>

jobs.json is a list of {"name", "eval_type", "eval_config", "files", "metrics"}. Per job, NeMo-Skills' evaluator for
eval_type grades every output file in place -- math row by row (eval_single, the path NeMo-Skills' generate takes when it
grades inline; its whole-file path fails on a dict config at the pinned commit), the others (multichoice, livecodebench,
ruler) through evaluate() -- then NeMo-Skills' ComputeMetrics (metric type = eval_type) over the files is written to
"metrics" as {"files": [...], "metrics": {name: {eval mode: {...}}}}. A job whose metrics file lists the same files and
is newer than all of them is skipped. LiveCodeBench runs the generated programs on this machine (no sandbox).
"""
import asyncio
import json
import os
import socket
import sys

from nemo_skills.evaluation.evaluator import evaluate, get_evaluator_class, supports_single_eval
from nemo_skills.evaluation.metrics.compute_metrics import ComputeMetrics


def closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def done(job):
    try:
        old = json.load(open(job["metrics"]))
    except (OSError, ValueError):
        return False
    return old.get("files") == job["files"] and all(
        os.path.getmtime(job["metrics"]) >= os.path.getmtime(f) for f in job["files"])


def grade(eval_type, cfg):
    if not supports_single_eval(eval_type, cfg):
        evaluate(eval_type, cfg)
        return
    ev = get_evaluator_class(eval_type, cfg)
    rows = [json.loads(line) for line in open(cfg["input_file"]) if line.strip()]

    async def run():
        for r in rows:
            r.update(await ev.eval_single(r))
    asyncio.run(run())
    with open(cfg["input_file"] + "-tmp", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(cfg["input_file"] + "-tmp", cfg["input_file"])


def main():
    # NeMo-Skills' LiveCodeBench evaluator uses a sandbox when one answers on NEMO_SKILLS_SANDBOX_PORT (default 6000);
    # pointing it at a closed port makes it grade locally whatever listens on 6000
    os.environ["NEMO_SKILLS_SANDBOX_PORT"] = str(closed_port())
    for job in json.load(open(sys.argv[1])):
        if done(job):
            continue
        print("[ns_evaluate] %s: grading %d file(s)" % (job["name"], len(job["files"])), flush=True)
        for f in job["files"]:
            grade(job["eval_type"], dict(job["eval_config"], input_file=f))
        m = ComputeMetrics(benchmark=None, metric_type=job["eval_type"]).compute_metrics(sorted(job["files"]))
        with open(job["metrics"] + "-tmp", "w") as f:
            json.dump({"files": job["files"], "metrics": {job["name"]: m["_all_"]}}, f, indent=1)
        os.replace(job["metrics"] + "-tmp", job["metrics"])


if __name__ == "__main__":
    sys.exit(main())
