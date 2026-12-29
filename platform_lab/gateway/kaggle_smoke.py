"""Run a real vLLM server and gateway in one disposable personal GPU session.

Usage: python gateway/kaggle_smoke.py from platform_lab.
Installs only into a fresh isolated temporary environment. No external serving.
"""
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"

def wait_ready(url, process, seconds):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if process.poll() is not None:
            raise RuntimeError(f"Service exited ({process.returncode}): {url}")
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=3) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(2)
    raise RuntimeError(f"Readiness timeout: {url}")

def main():
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = env["NO_PROXY"]
    for port in (8000, 8080):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as exc:
                raise RuntimeError(f"Port {port} is not free; use a fresh notebook session") from exc
    procs = []
    logs = []
    with tempfile.TemporaryDirectory(prefix="gateway-lab-") as temp:
        directory = Path(temp)
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
            uv = [sys.executable, "-m", "uv"]
            venv = directory / "venv"
            subprocess.run(uv + ["venv", str(venv)], check=True)
            python = str(venv / "bin/python")
            subprocess.run(uv + ["pip", "install", "--python", python,
                                "vllm==0.36.0", "--torch-backend=auto"], check=True)
            subprocess.run(uv + ["pip", "install", "--python", python, "-r", str(ROOT / "requirements.txt")], check=True)
            env.update(CUDA_VISIBLE_DEVICES="1", LAB_TOKEN=secrets.token_urlsafe(24),
                       LAB_ADMIN_TOKEN=secrets.token_urlsafe(24),
                       LAB_DB=str(directory / "audit.db"),
                       LAB_INFERENCE_URL="http://127.0.0.1:8000",
                       LAB_INFERENCE_MODEL=MODEL, LAB_CANARY="0", LAB_RATE="30")
            # Do not inherit any optional upstream/canary config.
            env.pop("LAB_CANARY_URL", None)
            env.pop("LAB_UPSTREAM_TOKEN", None)
            env.pop("VLLM_API_KEY", None)
            def start(command, name):
                path = directory / (name + ".log")
                logs.append(path)
                with path.open("w") as output:
                    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                procs.append(process)
                return process
            server = start([str(venv / "bin/vllm"),"serve",MODEL,"--host","127.0.0.1","--port","8000",
                            "--dtype","float16","--max-model-len","512","--gpu-memory-utilization","0.5",
                            "--enforce-eager"],"vllm")
            wait_ready("http://127.0.0.1:8000/health",server,180)
            print("vLLM local HTTP server: READY", flush=True)
            gateway = start([python,"-m","uvicorn","app:from_env","--factory","--host","127.0.0.1","--port","8080"],"gateway")
            wait_ready("http://127.0.0.1:8080/healthz",gateway,40)
            subprocess.run([python,str(ROOT/"gateway/live_gateway_smoke.py")],env=env,check=True)
        except Exception:
            for path in logs:
                print(f"--- {path.name} (tail) ---")
                print("\n".join(path.read_text(errors="replace").splitlines()[-25:]))
            raise
        finally:
            for process in reversed(procs):
                if process.poll() is None:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGKILL)
                        process.wait()

if __name__ == "__main__":
    main()
