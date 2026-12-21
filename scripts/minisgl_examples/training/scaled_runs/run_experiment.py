"""Run a checked-out rollout or SFT stage under PyDL and export its metrics and artifacts."""

import ast
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from pathlib import Path

SECRET_MARKERS = ("TOKEN", "SECRET", "API_KEY", "PASSWORD")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def find_model(root):
    """The model folder in the `model` input: a model block output, an Underdeep artifact TAR or state/checkpoint."""

    def shallowest(path):
        return sorted((p.parent for p in path.rglob("config.json")), key=lambda p: len(p.parts))

    root = Path(root)
    found = shallowest(root) if root.is_dir() else []
    archives = [root] if root.is_file() else sorted(root.rglob("*.tar"))
    if not found and archives:
        target = Path(tempfile.mkdtemp(prefix="asyncllm_model_"))
        for archive in archives:
            with tarfile.open(archive) as source:
                source.extractall(target, filter="data")
        found = shallowest(target)
    if not found:
        raise ValueError("The model input has no config.json")
    return found[0]


def preflight(path):
    """Runs inside the experiment runtime: verify the assigned devices before launch."""
    import importlib.metadata as metadata

    import torch

    versions = {
        p: metadata.version(p)
        for p in ("torch", "transformers", "flashinfer-python", "sglang-kernel", "triton")
    }
    if versions["torch"] != "2.13.0+cu130" or torch.cuda.device_count() < 1:
        raise RuntimeError("Unexpected Torch runtime or GPU count: " + json.dumps(versions))
    write_json(
        path,
        {
            "versions": versions,
            "gpu": torch.cuda.get_device_name(),
            "gpu_count": torch.cuda.device_count(),
            "python": sys.version,
        },
    )


def validate_sources(inputs):
    """Validate the direct Git, experiment and commit inputs before loading the GPU runtime."""
    engine = inputs / "engine/code"
    for required in ("python/minisgl", "scripts/minisgl_examples/training"):
        if not (engine / required).is_dir():
            raise ValueError("The engine repository must contain " + required)
    experiment = Path(os.environ["ASYNCLLM_STAGE_FILE"])
    ast.parse(experiment.read_bytes(), filename=str(experiment), feature_version=(3, 11))
    commit = (engine / ".git/HEAD").read_text().strip()
    if len(commit) != 40 or any(ch not in "0123456789abcdef" for ch in commit):
        raise ValueError("Expected a detached Git HEAD at the pinned engine commit")
    return commit


def layout(sources, work, model_dir, extra_data):
    """Copy sources into a writable work tree and describe it with ASYNCLLM_* variables."""
    shutil.copytree(
        sources / "engine/code",
        work / "engine",
        symlinks=True,
        ignore=shutil.ignore_patterns(".git"),
    )
    stage_dir = work / "engine/scripts/minisgl_examples/training/scaled_runs"
    dirs = {
        "OUTPUT_DIR": work / "run/output",
        "STATE_DIR": Path(os.environ["STATE_PATH"]).resolve(),
        "WORK_DIR": work / "run/work",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    if extra_data is None:
        extra_data = work / "run/input"
        extra_data.mkdir()
    variables = {
        **dirs,
        "INPUT_DIR": extra_data,
        "MODEL_DIR": model_dir,
        "CORE_DIR": work / "engine",
        "EXPERIMENT_DIR": stage_dir,
    }
    return {"ASYNCLLM_" + key: str(value) for key, value in variables.items()}


def experiment_environment(base, variables, runtime_dir):
    environment = {k: v for k, v in base.items() if not any(m in k.upper() for m in SECRET_MARKERS)}
    if os.environ.get("ASYNCLLM_FORWARD_YT_TOKEN", "false").lower() == "true":
        environment["YT_TOKEN"] = os.environ["YT_TOKEN"]
    engine = Path(variables["ASYNCLLM_CORE_DIR"])
    environment.update(variables)
    environment["PYTHONPATH"] = os.pathsep.join(
        map(str, [runtime_dir, engine / "python", engine / "scripts", "/opt/soccernet-runtime"])
    )
    return environment


def tee(stream, path, console):
    """Copy a child stream to a log file and to the block's own log, so progress is visible live."""
    with open(path, "w") as log:
        for line in iter(stream.readline, ""):
            log.write(line)
            log.flush()
            console.write(line)
            console.flush()


def run_logged(command, cwd, environment, logs, timeout):
    process = subprocess.Popen(
        command,
        cwd=cwd,
        start_new_session=True,
        env=environment,
        text=True,
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    threads = [
        threading.Thread(
            target=tee, args=(process.stdout, logs / "experiment.stdout.log", sys.stdout)
        ),
        threading.Thread(
            target=tee, args=(process.stderr, logs / "experiment.stderr.log", sys.stderr)
        ),
    ]
    for thread in threads:
        thread.start()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        # Stop merge and GPU workers too, or their open pipes can block log export.
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise RuntimeError(f"{command[-1]} exceeded {timeout / 60:.0f} minutes")
    finally:
        for thread in threads:
            thread.join()
    return process.returncode


def main():
    if __package__:
        from .runtime_setup import prepare_runtime
    else:
        # PyDL starts this file by path before the runtime is unpacked.
        from runtime_setup import prepare_runtime

    inputs = Path(os.environ["INPUT_DATA_PATH"])
    sources = inputs
    engine_commit = validate_sources(inputs)
    data, state, logs = (Path(os.environ[key]) for key in ("DATA_PATH", "STATE_PATH", "LOGS_PATH"))
    for folder in (data, state, logs):
        folder.mkdir(parents=True, exist_ok=True)
    model_dir = find_model(inputs / "model")
    described = (
        inputs / "model/model.json"
    )  # written by the HF model block; Underdeep and checkpoints pass the name via env or not at all
    model_name = os.environ.get("ASYNCLLM_MODEL") or (
        json.loads(described.read_text())["model"] if described.is_file() else str(model_dir)
    )
    report = {"success": False, "model": model_name, "engine_commit": engine_commit}
    shutil.copy2(Path(os.environ["ASYNCLLM_STAGE_FILE"]), data / "experiment.py")
    # Reserve ten minutes of the block TTL for exporting results.
    timeout = 60 * max(1, int(os.environ.get("ASYNCLLM_TIMEOUT_MINUTES", "240")) - 10)
    started = time.monotonic()
    variables = None
    try:
        work = Path(tempfile.mkdtemp(prefix="asyncllm_"))
        base, runtime_dir, report["gpu"] = prepare_runtime(inputs / "assets", work)
        extra = inputs / "extra_data"
        variables = layout(sources, work, model_dir, extra if extra.exists() else None)
        environment = experiment_environment(base, variables, runtime_dir)
        environment["ASYNCLLM_ENGINE_COMMIT"] = engine_commit
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--preflight",
                str(Path(variables["ASYNCLLM_OUTPUT_DIR"]) / "runtime.json"),
            ],
            env=environment,
            check=True,
        )
        print(
            json.dumps(
                {
                    "phase": "experiment_started",
                    "model": report["model"],
                    "engine": report["engine_commit"],
                }
            ),
            file=sys.stderr,
            flush=True,
        )
        stage = Path(os.environ["ASYNCLLM_STAGE_FILE"]).name
        report["stage"] = stage
        report["exit_code"] = run_logged(
            [sys.executable, stage],
            variables["ASYNCLLM_EXPERIMENT_DIR"],
            environment,
            logs,
            timeout,
        )
        if report["exit_code"] != 0:
            raise RuntimeError(
                f"{stage} exited with code {report['exit_code']}; see logs/experiment.stderr.log"
            )
        report["success"] = True
    except Exception as error:
        report["error"] = type(error).__name__ + ": " + str(error)
        (logs / "runner-error.log").write_text(traceback.format_exc())
    finally:
        try:
            if variables is not None:
                shutil.copytree(
                    variables["ASYNCLLM_OUTPUT_DIR"], data, dirs_exist_ok=True, symlinks=True
                )
            if (data / "metrics.json").is_file():
                report["metrics"] = json.loads((data / "metrics.json").read_text())
        except Exception as error:
            report["success"] = False
            report.setdefault(
                "error", "Output export failed: " + type(error).__name__ + ": " + str(error)
            )
            (logs / "output-error.log").write_text(traceback.format_exc())
        report["minutes"] = round((time.monotonic() - started) / 60, 1)
        for path in (data / "report.json", Path(os.environ["JSON_OUTPUT_FILE"])):
            write_json(path, report)
    print(
        json.dumps(
            {
                "phase": "experiment_finished",
                "success": report["success"],
                "minutes": report["minutes"],
            }
        ),
        file=sys.stderr,
        flush=True,
    )
    if not report["success"]:
        raise RuntimeError(report["error"])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--preflight":
        preflight(sys.argv[2])
    else:
        # Some PyDL images put per-job packages (including the math grader) here.
        venv = Path(os.environ.get("JWD", ".")) / "sft-venv"
        if (venv / "bin/python").is_file() and Path(sys.prefix).resolve() != venv.resolve():
            os.execv(str(venv / "bin/python"), [str(venv / "bin/python"), __file__, *sys.argv[1:]])
        import argparse

        parser = argparse.ArgumentParser(description="Run a checked-out PyDL stage")
        parser.add_argument("stage", choices=("rollout.py", "sft.py"))
        parser.add_argument("--model", required=True)
        parser.add_argument("--role", choices=("teacher", "small", "after"))
        parser.add_argument("--config", type=Path, help="Path to the SFT JSON supplied by PyDL")
        parser.add_argument("--timeout-minutes", type=int, default=1440)
        args = parser.parse_args()
        if args.stage == "rollout.py" and not args.role:
            parser.error("rollout.py requires --role")
        if args.stage == "sft.py":
            if not args.config or not args.config.is_file():
                parser.error("sft.py requires --config pointing to the training JSON")
            os.environ["SFT_CONFIG"] = str(args.config.resolve())
        sources = Path(__file__).resolve().parent
        os.environ.update(
            ASYNCLLM_STAGE_FILE=str(sources / args.stage),
            ASYNCLLM_MODEL=args.model,
            ROLLOUT_ROLE=args.role or "",
            ASYNCLLM_TIMEOUT_MINUTES=str(args.timeout_minutes),
        )
        main()
