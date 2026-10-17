"""One new SD1 authorization/clock, exclusive writer, no implicit recovery."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

from .plan import read, sha, source_files


def now():
    return datetime.now(timezone.utc)


def validate_authorization(plan_path, authorization_path, phase, at=None):
    plan, auth = read(plan_path), read(authorization_path)
    if (plan.get("schema") != "qstreams-signed-ffn-v1-plan" or auth.get("schema") != "sd1-resource-authorization-v1"
            or auth.get("approved") is not True or not auth.get("human_statement", "").strip()
            or not auth.get("approval_evidence", "").strip() or auth.get("plan_sha256") != sha(plan_path)
            or phase not in ("qualify", "measure") or phase not in auth.get("phases", [])):
        raise PermissionError("New SD1 numeric resource approval required")
    cap = auth.get("cap_hours")
    if type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0:
        raise PermissionError("An explicit finite positive cap is required")
    start = datetime.fromisoformat(auth["started_at_utc"])
    if start.tzinfo is None or start.utcoffset().total_seconds() != 0:
        raise PermissionError("A single timezone-aware UTC start is required")
    elapsed = ((at or now())-start).total_seconds()/3600
    if elapsed < 0 or elapsed >= cap:
        raise TimeoutError("SD1 clock inactive or exhausted")
    if phase == "qualify" and elapsed >= plan["quote"]["qualification_subcap_hours"]:
        raise TimeoutError("Qualification subcap exhausted")
    if source_files() != plan["source_files"]:
        raise RuntimeError("Frozen SD1 sources changed")
    return plan, auth, elapsed


def acquire(path, owner):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(owner, f, ensure_ascii=True)


def release(path, owner):
    if read(path) != owner:
        raise RuntimeError("Cannot release another writer")
    path.unlink()


def checkpoint_path(root: Path, relative: str) -> Path:
    path = root/relative
    if root.resolve() not in path.resolve().parents or path.is_symlink():
        raise RuntimeError("Checkpoint path escaped the bound artifact root")
    return path
