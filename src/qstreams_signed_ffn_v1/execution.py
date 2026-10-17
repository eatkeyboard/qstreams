"""Bounded cloud phases for SD1; no GPU work runs at import or plan creation."""
from __future__ import annotations

from dataclasses import replace
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

from qstreams_attn_transfer_run.data import validate_binding, dataset
from qstreams_attn_transfer_supplement_run.state import build_model, finite_tree
from qstreams_v2_32.training import configure_numerics, rng_state
from .directions import forward_ce, signed_field, inventory
from .guards import acquire, release, checkpoint_path, now, validate_authorization
from .plan import read, sha, write_new
from .qualification import arm_target, qualify, window, memory_check, state_digest, same_tree
from .recompute import paired_response

ART = Path("/root/autodl-tmp/qstreams-attn-transfer-r1-artifacts")


def load_model(entry):
    ck = entry["checkpoint"]
    path = checkpoint_path(ART, ck["path"])
    if path.stat().st_size != ck["bytes"]:
        raise RuntimeError("Accepted checkpoint size changed")
    # This body read supplies a new, authorized evaluation, not another backup.
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != ck["sha256"]:
        raise RuntimeError("Accepted checkpoint SHA changed")
    state = torch.load(io.BytesIO(body), map_location="cpu", weights_only=False)
    del body
    if (state.get("format") != "at1-supplement45-full-state-v1" or state.get("next_step") != 9155
            or state.get("safe_batch_boundary") is not True):
        raise RuntimeError("Expected an accepted complete S45 final")
    identity = state["identity"]
    if (identity["sha256"] != ck["identity_sha256"] or identity["intervention"]["family"] != entry["family"]
            or identity["intervention"]["mode"] != entry["mode"] or identity["train"]["seed"] != entry["seed"]):
        raise RuntimeError("Checkpoint family/mode/seed/identity mismatch")
    model = build_model(identity)
    finite_tree(state["model"])
    model.load_state_dict(state["model"], strict=True)
    del state
    model.runtime = replace(model.runtime, micro_batch=1, compiled=False, prefetch=0)
    model.eval().requires_grad_(False)
    inventory(model)
    return model.to("cuda")


def line(stream, value):
    stream.write((json.dumps(value, ensure_ascii=True, allow_nan=False)+"\n").encode())


def measure(model, ds, plan, entry, out, plan_sha, deadline):
    started = time.perf_counter()
    state_before, random_before = state_digest(model), rng_state()
    torch.cuda.reset_peak_memory_stats()
    groups = {a["name"]: [] for a in entry["arms"]}
    device = next(model.parameters()).device
    with (out/"fields.jsonl.gz").open("xb") as fraw, (out/"responses.jsonl.gz").open("xb") as rraw:
        with gzip.GzipFile(fileobj=fraw, mode="wb", mtime=0) as fields, gzip.GzipFile(fileobj=rraw, mode="wb", mtime=0) as responses:
            for index in plan["evaluation_windows"]:
                if now().timestamp() >= deadline:
                    raise TimeoutError("SD1 resource clock exhausted")
                x, y = window(ds, index, device)
                baseline = forward_ce(model, x, y)
                field = signed_field(model, x, y)
                if field["baseline_ce"] != baseline:
                    raise RuntimeError("Gradient-adapter native CE changed after qualification")
                line(fields, {**field, "window": index, "run": entry["run"], "plan_sha256": plan_sha,
                              "checkpoint_sha256": entry["checkpoint"]["sha256"]})
                for arm in entry["arms"]:
                    if now().timestamp() >= deadline:
                        raise TimeoutError("SD1 resource clock exhausted")
                    if arm["name"] == "baseline":
                        value, utility = baseline, 0.
                    else:
                        value = forward_ce(model, x, y, arm_target(arm), arm["gain"])
                        utility = math.fsum(r["signed_utility"] for r in field["rows"]
                                           if r["layer"] == arm["layer"] and r["slot"] in arm["slots"])
                    row = {"run": entry["run"], "window": index, "arm": arm["name"],
                        "plan_sha256": plan_sha, "checkpoint_sha256": entry["checkpoint"]["sha256"],
                        "layer": arm["layer"], "slots": arm["slots"], "gain": arm["gain"],
                        "baseline_ce": baseline, "ce": value, "signed_utility": utility,
                        **paired_response(baseline, value, utility, arm["gain"])}
                    line(responses, row)
                    groups[arm["name"]].append(row["delta_ce"])
                    memory_check()
    if state_before != state_digest(model) or not same_tree(random_before, rng_state()):
        raise RuntimeError("Frozen model or RNG changed during measurement")
    if any(p.grad is not None or p.requires_grad for p in model.parameters()):
        raise RuntimeError("Parameter gradients are forbidden")
    return {"status": "complete", "memory": memory_check(), "seconds": time.perf_counter()-started,
        "state_unchanged": True, "rng_restored": True,
        "files": {n: sha(out/n) for n in ("fields.jsonl.gz", "responses.jsonl.gz")},
        "mean_delta_by_arm": {name: math.fsum(values)/len(values) for name, values in groups.items()},
        "forward_windows": len(entry["arms"])*len(plan["evaluation_windows"]),
        "backward_windows": len(plan["evaluation_windows"])}


def worker(plan_path, auth_path, binding_path, phase, out, index, parent_pid):
    plan, auth, _ = validate_authorization(plan_path, auth_path, phase)
    owner = read(ART/"writer.lock")
    if owner != {"pid": parent_pid, "phase": phase, "plan_sha256": sha(plan_path), "auth_sha256": sha(auth_path)}:
        raise PermissionError("A unique authorized parent must own the writer")
    if os.getppid() != parent_pid:
        raise PermissionError("Worker parent identity changed")
    if sha(binding_path) != plan["data_binding_sha256"]:
        raise RuntimeError("Data binding changed")
    binding = validate_binding(binding_path)
    entry = plan["models"][index]
    configure_numerics(entry["seed"], "cuda")
    ds = dataset(binding, "dev", 8_388_608)
    out.mkdir()  # Refuse partial/completed output and scientific retry.
    model = load_model(entry)
    deadline = __import__("datetime").datetime.fromisoformat(auth["started_at_utc"]).timestamp()+auth["cap_hours"]*3600
    result = qualify(model, ds, plan, entry) if phase == "qualify" else measure(model, ds, plan, entry, out, sha(plan_path), deadline)
    result.update(run=entry["run"], phase=phase, plan_sha256=sha(plan_path),
        authorization_sha256=sha(auth_path), checkpoint_sha256=entry["checkpoint"]["sha256"],
        completed_at_utc=now().isoformat(), pid=os.getpid(),
        environment={"torch": str(torch.__version__), "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(), "compiled": False, "micro_batch": 1,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "tf32": torch.backends.cuda.matmul.allow_tf32})
    write_new(out/"result.json", result)
    if result["status"] == "failed":
        raise RuntimeError("New SD1 qualification failed; evidence retained without fallback")


def execute(plan_path, auth_path, binding_path, phase, out, review=None):
    plan, auth, elapsed = validate_authorization(plan_path, auth_path, phase)
    if sys.platform != "linux":
        raise RuntimeError("GPU phases require the separately authorized cloud Linux environment")
    if out.name != phase or ART.resolve() not in out.resolve().parents:
        raise ValueError("Bounded phase must be under the original artifact root, in a new SD1 session")
    if sha(binding_path) != plan["data_binding_sha256"]:
        raise RuntimeError("Data binding changed")
    session = out.parent/"sd1-session.json"
    identity = {"plan_sha256": sha(plan_path), "authorization_sha256": sha(auth_path),
                "started_at_utc": auth["started_at_utc"], "cap_hours": auth["cap_hours"]}
    if out.exists() or (phase == "qualify" and session.exists()):
        raise FileExistsError("No scientific retry, output replacement or clock reset")
    if phase == "measure":
        if review is None or not session.exists() or read(session) != identity:
            raise PermissionError("Original clock/session and independent qualification review required")
        receipt = read(review)
        if (receipt.get("status") != "passed" or receipt.get("schema") != "sd1-qualification-review"
                or receipt.get("plan_sha256") != sha(plan_path) or receipt.get("authorization_sha256") != sha(auth_path)):
            raise PermissionError("SD1 qualification has not been independently admitted")
        expected = {m["run"]+"/result.json" for m in plan["models"]}
        if set(receipt["files"]) != expected or any(sha(out.parent/"qualify"/name) != h for name, h in receipt["files"].items()):
            raise RuntimeError("Qualification receipts changed")
        if elapsed+receipt["projected_remaining_hours"] > auth["cap_hours"]:
            raise TimeoutError("Measured remaining quote exceeds the approved total cap")
    forbidden = (ART/"backup/transfer.lock", ART/"formal-p1/writer.lock",
        ART/"supplement45-production-p1/writer.lock", ART/"r7-production-p1-20261011/writer.lock",
        ART/"mechanism-v1-20261012/writer.lock", Path("/root/autodl-tmp/qstreams-v2-d3-artifacts/writer.lock"))
    if any(p.exists() for p in forbidden):
        raise RuntimeError("Prior writer or transfer lock present")
    gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], check=True, capture_output=True, text=True)
    if gpu.stdout.strip():
        raise RuntimeError("GPU is occupied")
    if shutil.disk_usage(ART).free < (plan["quote"]["local_and_remote_output_budget_gib"]+2)*2**30:
        raise OSError("Insufficient new evidence storage")
    owner = {"pid": os.getpid(), "phase": phase, "plan_sha256": sha(plan_path), "auth_sha256": sha(auth_path)}
    acquire(ART/"writer.lock", owner)
    try:
        out.mkdir(parents=True)
        if phase == "qualify":
            write_new(session, identity)
        for index, entry in enumerate(plan["models"]):
            _, _, elapsed = validate_authorization(plan_path, auth_path, phase)
            remaining = (auth["cap_hours"]-elapsed)*3600
            if phase == "qualify":
                remaining = min(remaining, (plan["quote"]["qualification_subcap_hours"]-elapsed)*3600)
            if remaining <= 0:
                raise TimeoutError("SD1 clock exhausted")
            cmd = [sys.executable, "-m", "qstreams_signed_ffn_v1", "_worker", "--plan", str(plan_path),
                "--authorization", str(auth_path), "--binding", str(binding_path), "--phase", phase,
                "--output", str(out/entry["run"]), "--index", str(index), "--owner", str(os.getpid())]
            with (out/(entry["run"]+".log")).open("x", encoding="utf-8") as log:
                child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                try:
                    rc = child.wait(timeout=min(remaining, plan["quote"]["per_model_timeout_seconds"][phase]))
                except BaseException:
                    child.kill(); child.wait()
                    raise
            if rc:
                raise RuntimeError(f"Worker {entry['run']} failed ({rc}); no automatic retry")
        validate_authorization(plan_path, auth_path, phase)
        write_new(out/"COMPLETE.json", {"phase": phase, "plan_sha256": sha(plan_path),
            "authorization_sha256": sha(auth_path), "completed_at_utc": now().isoformat(),
            "status": "phase_complete", "independent_review_pending": True})
    except BaseException as error:
        out.mkdir(parents=True, exist_ok=True)
        write_new(out/"STOP.json", {"type": type(error).__name__, "message": str(error), "at": now().isoformat()})
        raise
    finally:
        release(ART/"writer.lock", owner)
