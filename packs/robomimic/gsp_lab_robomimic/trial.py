"""Run one trial in a worker process and turn its result file into a `TrialRecord`.

A worker per trial isolates the research modules' import-time state (the task, the
environment singleton, the loaded checkpoints), so one `gsp lab run` can cover several
conditions. Everything the research code prints goes to the worker's captured output and is
shown only when the trial crashes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from gsp_lab_robomimic.policies import base_condition
from guided_streaming_policy.lab.tasks.base import TrialCrashed, TrialRecord, TrialRequest

__all__ = ["TRIAL_TIMEOUT_SECONDS", "record_from_document", "run_robomimic_trial"]

TRIAL_TIMEOUT_SECONDS = 4 * 60 * 60
_TAIL_CHARACTERS = 600
_RENDER_BACKEND = "osmesa"


def record_from_document(document: dict[str, Any]) -> TrialRecord:
    """Rebuild a `TrialRecord` from the JSON the worker wrote."""
    return TrialRecord(
        steps=tuple(document["steps"]), reset_state_fingerprint=document["reset_state_fingerprint"],
        native_success=document["native_success"], terminated=document["terminated"],
        truncated=document["truncated"], reason=document["reason"], native=document["native"],
        geometry=document["geometry"], fields_present=tuple(document["fields_present"]),
        media=tuple(document.get("media", ())))


def _environment(request: TrialRequest) -> dict[str, str]:
    pack_parent = str(Path(__file__).resolve().parents[1])
    existing = os.environ.get("PYTHONPATH")
    return {**os.environ, "TASK": base_condition(request.condition),
            "GSP_ROBOMIMIC_CONDITION": request.condition,
            "GSP_ROBOMIMIC_SEED": str(request.seed),
            "MUJOCO_GL": os.environ.get("MUJOCO_GL", _RENDER_BACKEND),
            "PYTHONPATH": f"{pack_parent}{os.pathsep}{existing}" if existing else pack_parent}


def _outcome(done: subprocess.CompletedProcess[str], result: Path) -> dict[str, Any]:
    tail = (done.stdout or "")[-_TAIL_CHARACTERS:].strip()
    if not result.is_file():
        raise TrialCrashed(f"worker exited with code {done.returncode} and wrote no result: {tail}")
    document: dict[str, Any] = json.loads(result.read_text(encoding="utf-8"))
    if "error" in document:
        partial = document.get("record")
        raise TrialCrashed(f"{document['error']} (worker output: {tail})",
                           record_from_document(partial) if partial else None)
    record: dict[str, Any] = document["record"]
    return record


def run_robomimic_trial(request: TrialRequest, root: Path) -> TrialRecord:
    """Run `request` with the research scripts under `root`; raise TrialCrashed on failure."""
    with tempfile.TemporaryDirectory() as temporary:
        request_file, result_file = Path(temporary) / "request.json", Path(temporary) / "out.json"
        request_file.write_text(json.dumps({
            "policy": request.policy, "settings": request.settings, "condition": request.condition,
            "seed": request.seed, "root": str(root), "video_path": request.video_path}),
            encoding="utf-8")
        try:
            done = subprocess.run(
                [sys.executable, "-m", "gsp_lab_robomimic.worker", str(request_file),
                 str(result_file)], cwd=root / "Robomimic", env=_environment(request),
                capture_output=True, text=True, timeout=TRIAL_TIMEOUT_SECONDS, check=False,
                stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as error:
            raise TrialCrashed(f"worker timed out after {TRIAL_TIMEOUT_SECONDS} s") from error
        return record_from_document(_outcome(done, result_file))
