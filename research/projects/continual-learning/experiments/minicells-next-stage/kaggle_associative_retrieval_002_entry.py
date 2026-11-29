"""Paste this entry into a Kaggle Python notebook or script and run it on T4."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4
from urllib.request import urlopen

# Kaggle's automatic fallback reads metadata and logs for this notebook.
NOTEBOOK_REF = "bingjiangli/minicells"
LAST_FAILED_VERSION = 448
FAILED_SCRIPT_VERSION_ID = "375764064"
# Optional explicit ID from this exact saved run, if already available.
SCRIPT_VERSION_ID = ""

SOURCE_COMMIT = "f4c2c919c1aa24a5b81f2717074caf76c422b673"
SOURCE_PATH = "research/projects/continual-learning/experiments/minicells-next-stage"
LAUNCHER_NAME = "kaggle_associative_retrieval_002.py"
LAUNCHER_SHA256 = "52594c5b432196e6631ea8acb49cfb9e7b0f5aadb62b98d79b2e9068bbc8e0d5"


def kaggle_token():
    token = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient

            token = UserSecretsClient().get_secret("KAGGLE_API_TOKEN").strip()
        except Exception:
            raise SystemExit("Enable the KAGGLE_API_TOKEN secret to look up this run's metadata.") from None
    if not token:
        raise SystemExit("The KAGGLE_API_TOKEN secret is empty.")
    return token


def metadata_request(session, service, payload, xsrf):
    response = session.post(f"https://www.kaggle.com/api/i/{service}", json=payload,
                            headers={"X-XSRF-TOKEN": xsrf}, timeout=12, allow_redirects=False)
    response.raise_for_status()
    return response.json()


def has_own_marker(session, version, marker):
    url = f"https://api.kaggle.com/v1/kernels/logs/stream/{NOTEBOOK_REF}"
    with session.get(url, params={"versionLabel": f"v{version}"}, headers={"Accept": "text/event-stream, */*"},
                     stream=True, timeout=(6, 5), allow_redirects=False) as response:
        response.raise_for_status()
        if response.headers.get("Content-Type", "").lower().startswith("text/event-stream"):
            deadline = time.monotonic() + 6
            for line in response.iter_lines(chunk_size=1):
                if time.monotonic() > deadline:
                    return False
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"END_OF_LOG":
                    return False
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                if isinstance(event, dict) and marker in str(event.get("data", "")):
                    return True
            return False
        if "json" not in response.headers.get("Content-Type", "").lower():
            return False
        events = response.json()
        return isinstance(events, list) and any(
            isinstance(event, dict) and marker in str(event.get("data", "")) for event in events)


def resolve_kaggle_version(session, marker, *, timeout=120):
    owner, slug = NOTEBOOK_REF.split("/")
    deadline = time.monotonic() + timeout
    page = session.get("https://www.kaggle.com", timeout=12, allow_redirects=True)
    page.raise_for_status()
    xsrf = session.cookies.get("XSRF-TOKEN")
    if not xsrf:
        raise RuntimeError("Kaggle metadata session did not supply an XSRF cookie.")
    view = metadata_request(session, "kernels.LegacyKernelsService/GetKernelViewModel",
                            dict(authorUserName=owner, kernelSlug=slug, tab="output"), xsrf)
    kernel_id = (view.get("kernel") or {}).get("id")
    if not kernel_id:
        raise RuntimeError("Kaggle metadata did not identify the configured Notebook.")
    page_size = max(20, int(view.get("totalVersionCount") or 0) + 4)
    while time.monotonic() < deadline:
        data = metadata_request(session, "kernels.KernelsService/ListKernelVersions",
                                dict(kernelId=int(kernel_id), pageSize=page_size, sortOption="VERSION_ID"), xsrf)
        candidates = {}
        for item in data.get("items", []):
            ordinal = str((item.get("version") or {}).get("versionNumber") or "")
            script_version = str((item.get("run") or {}).get("id") or "")
            if re.fullmatch(r"[1-9][0-9]*", ordinal) and re.fullmatch(r"[1-9][0-9]*", script_version):
                if int(ordinal) > LAST_FAILED_VERSION:
                    candidates[int(ordinal)] = script_version
        for ordinal, script_version in sorted(candidates.items(), reverse=True):
            if time.monotonic() >= deadline:
                break
            try:
                matched = has_own_marker(session, ordinal, marker)
            except (OSError, ValueError) as exc:
                response = getattr(exc, "response", None)
                if getattr(response, "status_code", None) in (401, 403):
                    raise
                matched = False
            if matched:
                print(f"AR002_KAGGLE_VERSION_VERIFIED version={ordinal} scriptVersionId={script_version}", flush=True)
                return script_version
        time.sleep(3)
    raise RuntimeError("No Kaggle version log matched this execution's marker.")


def choose_version():
    injected = os.getenv("KAGGLE_SCRIPT_VERSION_ID")
    if injected and SCRIPT_VERSION_ID and injected != SCRIPT_VERSION_ID:
        raise SystemExit("SCRIPT_VERSION_ID disagrees with the ID injected by Kaggle.")
    script_version = injected or SCRIPT_VERSION_ID
    if script_version:
        if (re.fullmatch(r"[1-9][0-9]*", script_version) is None
                or script_version in (str(LAST_FAILED_VERSION), FAILED_SCRIPT_VERSION_ID)):
            raise SystemExit("Use the actual numeric scriptVersionId, not the Notebook version number.")
        return script_version

    import requests

    token = kaggle_token()
    marker = f"AR002_RUN_MARKER_{uuid4().hex}"
    print(marker, flush=True)
    try:
        with requests.Session() as session:
            session.headers["Authorization"] = f"Bearer {token}"
            return resolve_kaggle_version(session, marker)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        raise SystemExit(f"Kaggle version lookup returned HTTP {status}. No GPU evaluation started.") from None
    except (OSError, RuntimeError, ValueError) as exc:
        # Do not include remote bodies or credential-bearing request headers in logs.
        detail = str(exc) if type(exc) is RuntimeError else type(exc).__name__
        raise SystemExit(f"Kaggle version lookup stopped: {detail} No GPU evaluation started.") from None


def main():
    script_version = choose_version()

    url = f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{SOURCE_COMMIT}/{SOURCE_PATH}/{LAUNCHER_NAME}"
    with urlopen(url, timeout=60) as response:
        data = response.read()
    if sha256(data).hexdigest() != LAUNCHER_SHA256:
        raise SystemExit("The downloaded launcher differs from the frozen SHA-256.")
    with TemporaryDirectory(prefix="ar002-entry-") as directory:
        launcher = Path(directory) / LAUNCHER_NAME
        launcher.write_bytes(data)
        subprocess.run([sys.executable, "-u", str(launcher), "--source-commit", SOURCE_COMMIT,
                        "--script-version-id", script_version], check=True)


if __name__ == "__main__":
    main()
