"""Run pytest from the agentStop hook and block repeated failures briefly."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


MAX_BLOCKS = 3
STATE_PATH = Path(tempfile.gettempdir()) / "kwml-stop-tests-state.json"
LOG_PATH = "logs/hook.log"


def _hook_input() -> dict[str, Any]:
    try:
        value = json.load(sys.stdin)
    except (json.JSONDecodeError, OSError):
        return {}
    return value if isinstance(value, dict) else {}


def _task_key(payload: dict[str, Any], project_root: Path) -> str:
    for key in ("taskId", "task_id", "sessionId", "session_id", "conversationId"):
        value = payload.get(key)
        if value:
            return str(value)
    return str(project_root.resolve())


def _read_state() -> dict[str, int]:
    try:
        value = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}
    if not isinstance(value, dict):
        return {}
    return {
        str(key): int(count)
        for key, count in value.items()
        if isinstance(count, int) and count >= 0
    }


def _write_state(state: dict[str, int]) -> None:
    temporary_path = STATE_PATH.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary_path.replace(STATE_PATH)


def _failure_summary(result: subprocess.CompletedProcess[str]) -> str:
    output = (result.stdout + "\n" + result.stderr).strip()
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    summary = "\n".join(lines[-12:])
    return summary or f"pytest exited with code {result.returncode}"


def _append_hook_log(project_root: Path, result: str) -> None:
    log_path = project_root / LOG_PATH
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"{timestamp} pytest={result}\n")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    payload = _hook_input()
    task_key = hashlib.sha256(
        _task_key(payload, project_root).encode("utf-8")
    ).hexdigest()
    state = _read_state()

    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        _append_hook_log(project_root, "fail")
        block_count = state.get(task_key, 0)
        if block_count >= MAX_BLOCKS:
            return
        state[task_key] = block_count + 1
        _write_state(state)
        response = {
            "decision": "block",
            "reason": f"pytest could not start (block {block_count + 1}/{MAX_BLOCKS}): {error}",
        }
        print(json.dumps(response, ensure_ascii=False))
        return

    _append_hook_log(project_root, "pass" if result.returncode == 0 else "fail")
    if result.returncode == 0:
        state.pop(task_key, None)
        _write_state(state)
        return

    block_count = state.get(task_key, 0)
    if block_count >= MAX_BLOCKS:
        return

    state[task_key] = block_count + 1
    _write_state(state)
    response = {
        "decision": "block",
        "reason": (
            f"pytest failed (block {block_count + 1}/{MAX_BLOCKS}).\n"
            f"{_failure_summary(result)}"
        ),
    }
    print(json.dumps(response, ensure_ascii=False))


if __name__ == "__main__":
    main()
