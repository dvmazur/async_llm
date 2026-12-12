"""GPU: unpack the cached Python 3.11 + CUDA 13 + Torch 2.13 runtime and make the CUDA driver linkable."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path


def configure_cuda_driver_link(task_root, environment):
    """Expose libcuda.so for kernels compiled at runtime (flashinfer, triton)."""
    ldconfig = shutil.which("ldconfig", path=environment.get("PATH"))
    if not ldconfig:
        raise RuntimeError("ldconfig is unavailable while resolving libcuda.so.1")
    output = subprocess.run(
        [ldconfig, "-p"], check=True, capture_output=True, text=True, env=environment
    ).stdout
    candidates = [
        Path(line.rsplit("=>", 1)[1].strip()).resolve()
        for line in output.splitlines()
        if "libcuda.so.1" in line
        and "=>" in line
        and "x86-64" in line
        and Path(line.rsplit("=>", 1)[1].strip()).is_file()
    ]
    if not candidates:
        raise RuntimeError("libcuda.so.1 is absent from the x86-64 ldconfig cache")
    link_dir = Path(task_root) / ".cuda-driver-link"
    link_dir.mkdir(parents=True, exist_ok=True)
    (link_dir / "libcuda.so").symlink_to(candidates[0])
    for variable in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
        paths = [str(link_dir), *environment.get(variable, "").split(os.pathsep)]
        environment[variable] = os.pathsep.join(dict.fromkeys(p for p in paths if p))
    # Link against the real driver without launching a kernel: fails fast on a broken node.
    probe = 'extern "C" int cuInit(unsigned); extern "C" int link_probe(){return cuInit(0);}\n'
    command = [
        environment.get("CXX", "c++"),
        "-shared",
        "-fPIC",
        "-Wl,-z,defs",
        "-x",
        "c++",
        "-",
        "-lcuda",
        "-o",
        str(link_dir / "probe.so"),
    ]
    result = subprocess.run(
        command, input=probe, capture_output=True, text=True, env=environment, timeout=60
    )
    if result.returncode:
        raise RuntimeError("CUDA driver link check failed: " + result.stderr[-4000:])


def unpack_wheels(runtime_tar, work):
    """Install the pinned wheel set by unzipping it; no pip and no network."""
    wheelhouse, runtime = work / "wheelhouse", work / "runtime"
    with tarfile.open(runtime_tar) as archive:
        archive.extractall(wheelhouse, filter="data")
    for entry in json.loads((wheelhouse / "runtime-lock.json").read_text())["packages"]:
        with zipfile.ZipFile(wheelhouse / "wheels" / entry["filename"]) as wheel:
            for member in wheel.infolist():
                parts = Path(member.filename).parts
                if parts and parts[0].endswith(".data"):
                    if len(parts) < 3 or parts[1] not in ("purelib", "platlib", "scripts"):
                        continue
                    parts = ("bin", *parts[2:]) if parts[1] == "scripts" else parts[2:]
                target = runtime.joinpath(*parts)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with wheel.open(member) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination, 8 * 1024**2)
                if mode := (member.external_attr >> 16) & 0o777:
                    target.chmod(mode)
    shutil.rmtree(wheelhouse)
    return runtime


def prepare_runtime(assets, work):
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("The runtime requires Python 3.11")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    if not gpu.splitlines() or any(
        int(line.split(",")[1].split(".")[0]) < 580 for line in gpu.splitlines()
    ):
        raise RuntimeError(
            "The runtime requires the allocated GPU count and NVIDIA driver >= 580: " + gpu
        )
    print(json.dumps({"phase": "gpu_started", "gpu": gpu}), flush=True)
    runtime = unpack_wheels(Path(assets) / "runtime.tar", Path(work))
    environment = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        CUDA_HOME="/conda/envs/main",
        CUDACXX="/conda/envs/main/bin/nvcc",
        CPATH="/conda/envs/main/include:/conda/envs/main/targets/x86_64-linux/include",
        LIBRARY_PATH="/conda/envs/main/lib",
        MAX_JOBS="4",
        PYTHONUNBUFFERED="1",
        GLOO_SOCKET_IFNAME="lo",
    )
    environment["PATH"] = f"{runtime / 'bin'}:/conda/envs/main/bin:{os.environ.get('PATH', '')}"
    environment["LD_LIBRARY_PATH"] = ":".join(
        [
            *map(str, runtime.glob("nvidia/**/lib")),
            "/conda/envs/main/lib",
            os.environ.get("LD_LIBRARY_PATH", ""),
        ]
    )
    configure_cuda_driver_link(work, environment)
    return environment, runtime, gpu
