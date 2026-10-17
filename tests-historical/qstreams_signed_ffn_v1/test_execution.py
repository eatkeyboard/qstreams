"""CPU fixtures for the new admission and saved-result pipeline, not GPU proof."""
from datetime import datetime, timezone, timedelta
import copy
import gzip
import json
from pathlib import Path

import pytest
import torch

from qstreams_signed_ffn_v1 import guards, execution
from qstreams_signed_ffn_v1.directions import targets_from_inventory, inventory, signed_field, finite_difference
from qstreams_signed_ffn_v1.plan import write_new, sha, arms
from qstreams_signed_ffn_v1.qualification import RULES, dot_passes, fd_decision
from qstreams_signed_ffn_v1.review import review_results, verify_qualification
from test_directions import CLASSES, X, Y, model


@pytest.mark.parametrize("cls", CLASSES)
def test_fp32_fd_rule_on_actual_cpu_graph(cls):
    m = model(cls, "fp32"); field = signed_field(m, X, Y)
    assert all(dot_passes(r) for r in field["rows"])
    for target in targets_from_inventory(inventory(m)):
        d = sum(r["ce_gain_derivative"] for r in field["rows"] if r["layer"] == target.layer+1 and r["slot"] in target.slots)
        a, b = [finite_difference(m, X, Y, target, e) for e in RULES["fd_epsilon"]]
        assert fd_decision(d, a, b)["passed"]


def test_fd_zero_resolved_flag_and_bad_derivative():
    a = {"epsilon": .01, "ce_minus": 3., "ce_plus": 3.}
    b = {**a, "epsilon": .02}
    assert fd_decision(0., a, b)["passed"]
    assert not fd_decision(0., a, b)["finite_difference_sign_resolved"]
    assert not fd_decision(.1, a, b)["passed"]
    with pytest.raises(ValueError): fd_decision(0., a, a)


def authorization_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "source_files", lambda: {"unchanged.py": "a"})
    p = tmp_path/"plan.json"; a = tmp_path/"authorization.json"
    start = datetime(2026, 10, 13, tzinfo=timezone.utc)
    write_new(p, {"schema": "qstreams-signed-ffn-v1-plan", "source_files": {"unchanged.py": "a"},
                  "quote": {"qualification_subcap_hours": 1}})
    value = {"schema": "sd1-resource-authorization-v1", "approved": True, "human_statement": "CPU fixture only",
             "approval_evidence": "synthetic", "plan_sha256": sha(p), "phases": ["qualify", "measure"],
             "cap_hours": 5, "started_at_utc": start.isoformat()}
    write_new(a, value)
    return p, a, start, value


@pytest.mark.parametrize("mutation", ["absent_approval", "old_schema", "old_plan", "no_statement", "infinite", "zero", "naive_start", "phase"])
def test_authorization_cannot_inherit_old_or_unbounded_permission(tmp_path, monkeypatch, mutation):
    p, a, start, v = authorization_fixture(tmp_path, monkeypatch)
    if mutation == "absent_approval": v["approved"] = False
    if mutation == "old_schema": v["schema"] = "old-7h-authorization"
    if mutation == "old_plan": v["plan_sha256"] = "old"
    if mutation == "no_statement": v["human_statement"] = ""
    if mutation == "infinite": v["cap_hours"] = float("inf")
    if mutation == "zero": v["cap_hours"] = 0
    if mutation == "naive_start": v["started_at_utc"] = "2026-10-13T00:00:00"
    if mutation == "phase": v["phases"] = ["qualify"]
    a.write_text(json.dumps(v), encoding="utf-8")
    with pytest.raises(PermissionError): guards.validate_authorization(p, a, "measure", start+timedelta(minutes=1))


def test_unique_clock_subcap_expiry_and_changed_source(tmp_path, monkeypatch):
    p, a, start, _ = authorization_fixture(tmp_path, monkeypatch)
    assert guards.validate_authorization(p, a, "qualify", start+timedelta(minutes=30))[2] == .5
    for phase, offset in (("qualify", 1), ("measure", 5), ("qualify", -.1)):
        with pytest.raises(TimeoutError): guards.validate_authorization(p, a, phase, start+timedelta(hours=offset))
    monkeypatch.setattr(guards, "source_files", lambda: {"changed.py": "b"})
    with pytest.raises(RuntimeError): guards.validate_authorization(p, a, "measure", start+timedelta(hours=2))


def test_lock_ownership_nooverwrite_and_path_escape(tmp_path):
    path = tmp_path/"writer.lock"; owner = {"pid": 1}
    guards.acquire(path, owner)
    with pytest.raises(FileExistsError): guards.acquire(path, owner)
    with pytest.raises(RuntimeError): guards.release(path, {"pid": 2})
    assert path.exists()
    guards.release(path, owner); assert not path.exists()
    with pytest.raises(RuntimeError): guards.checkpoint_path(tmp_path, "../outside.pt")
    assert guards.checkpoint_path(tmp_path, "inside.pt") == tmp_path/"inside.pt"
    write_new(path, owner)
    with pytest.raises(FileExistsError): write_new(path, owner)


def synthetic_qualification():
    entry = {"mode": "qkv_o_bottleneck", "arms": arms("qkv_o_bottleneck")}
    plan = {"qualification": {"rules": RULES}, "qualification_windows": list(range(8))}
    rows = [{"layer": l, "slot": s, "ce_gain_derivative": .1, "signed_utility": -.1,
        "autograd_gain_derivative": .1, "write_squared_norm": 1., "gradient_squared_norm": 1.,
        "write_gradient_cosine": .1, "benefit_cosine": -.1, "cosine_defined": True,
        "coordinates": 1, "write_rms": 1.} for l in range(1, 17) for s in range(4)]
    field = {"schema": "sd1-native-direction-window", "targets": 1024, "objective": "mean_next_token_CE",
             "baseline_ce": 3., "rows": rows, "layer_joint_signed_utility": [-.4]*16}
    fields = [{**copy.deepcopy(field), "window": w, "seconds": .1} for w in range(8)]
    fds = []
    for l in (1, 8, 16):
        for slots in ([0], [1], [2], [3], [0, 1, 2, 3]):
            derivative = .1*len(slots)
            a, b = [{"epsilon": h, "ce_minus": 3-derivative*h, "ce_plus": 3+derivative*h} for h in (.01, .02)]
            fds.append({"layer": l, "slots": slots, "fine": a, "coarse": b,
                        "decision": fd_decision(derivative, a, b)})
    result = {"status": "passed", "gates": {"fixture": True}, "windows": [{"window": w,
        "ce_bf16": 3., "ce_fp32": 3., "relative_logits_l2": .001,
        **{k: True for k in ("noop_exact", "alpha1_exact", "repeat_exact", "causal_exact", "field_ce_exact")}} for w in range(8)],
        "native_fields": fields, "fp32_field_window0": field, "finite_differences": fds,
        "endpoint_probes": [{"arm": a["name"], "ce": 3., "repeat_exact": True, "causal_exact": True}
                            for a in entry["arms"] if a["layer"] in (1, 8, 16) and a["gain"] in (0., 2.)],
        "arm_seconds": {a["name"]: .1 for a in entry["arms"]},
        "operators": {"forward": [RULES["actual_forward_operator"]], "gradient": [RULES["actual_backward_operator"]]},
        "memory": {"allocated_bytes": 2**30, "reserved_bytes": 2**30}}
    return result, entry, plan


def test_qualification_review_positive_synthetic_fixture():
    assert verify_qualification(*synthetic_qualification()) > 4000


@pytest.mark.parametrize("problem", ["ce_cancellation", "logits", "noop", "dot", "fd", "fd_missing", "probe", "timing", "memory", "backend"])
def test_qualification_review_rejects_bad_evidence(problem):
    r, e, p = synthetic_qualification()
    if problem == "ce_cancellation":
        for i, row in enumerate(r["windows"]): row["ce_bf16"] += .001 if i % 2 else -.001
    if problem == "logits": r["windows"][0]["relative_logits_l2"] = .011
    if problem == "noop": r["windows"][0]["noop_exact"] = False
    if problem == "dot": r["native_fields"][0]["rows"][0]["autograd_gain_derivative"] += .01
    if problem == "fd": r["finite_differences"][0]["fine"]["ce_plus"] += .1
    if problem == "fd_missing": r["finite_differences"].pop()
    if problem == "probe": r["endpoint_probes"][0]["causal_exact"] = False
    if problem == "timing": r["arm_seconds"].pop("baseline")
    if problem == "memory": r["memory"]["allocated_bytes"] = 29*2**30
    if problem == "backend": r["operators"]["gradient"] = ["math_fallback"]
    with pytest.raises(AssertionError): verify_qualification(r, e, p)


def test_saved_result_pipeline_and_corruption(tmp_path, monkeypatch):
    """All four structures x3 seeds, live tiny-model forwards and activation grads."""
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(execution, "memory_check", lambda: {"allocated_bytes": 1, "reserved_bytes": 1})
    class Dataset:
        def window(self, i): return (X[0]+i).numpy(), (Y[0]+i).numpy()
    plan = {"evaluation_windows": [0, 1], "models": []}
    by_run = {}
    for cls in CLASSES:
        for seed in (1001, 2002, 3003):
            torch.manual_seed(seed)
            m = model(cls, "fp32").eval().requires_grad_(False)
            arms = [{"name": "baseline", "layer": None, "slots": [], "gain": 1.}]
            for target in targets_from_inventory(inventory(m)):
                for gain in (0., .9, 1.1, 2.):
                    arms.append({"name": target.name+f"-g{gain:g}", "layer": target.layer+1,
                                 "slots": list(target.slots), "gain": gain})
            run = f"{seed}-{cls.__name__}"
            entry = {"run": run, "family": cls.__name__, "mode": "cpu_fixture", "seed": seed,
                     "checkpoint": {"sha256": "synthetic-not-a-trained-checkpoint"}, "arms": arms}
            plan["models"].append(entry); by_run[run] = m
    p = tmp_path/"plan.json"; write_new(p, plan)
    data = tmp_path/"measure"; data.mkdir()
    for entry in plan["models"]:
        folder = data/entry["run"]; folder.mkdir()
        result = execution.measure(by_run[entry["run"]], Dataset(), plan, entry, folder, sha(p), float("inf"))
        result.update(run=entry["run"], plan_sha256=sha(p), checkpoint_sha256=entry["checkpoint"]["sha256"],
                      pid=-1, authorization_sha256="CPU-fixture-not-GPU-authorization")
        write_new(folder/"result.json", result)
    reviewed = review_results(p, data, tmp_path/"review.json")
    assert reviewed["status"] == "passed" and reviewed["checks"] > 5000
    assert len(reviewed["response_delta_ce"]) > 100
    assert all(r["n_seeds"] == 3 for r in reviewed["response_delta_ce"].values())
    assert all(r["n_seeds"] == 3 for r in reviewed["joint_minus_sum_individual_delta"].values())
    # Even after an attacker updates a file hash, saved arithmetic must fail.
    first = data/plan["models"][0]["run"]
    with gzip.open(first/"responses.jsonl.gz", "rt") as stream: rows = [json.loads(x) for x in stream]
    rows[1]["delta_ce"] += .1
    with gzip.open(first/"responses.jsonl.gz", "wt") as stream:
        for row in rows: stream.write(json.dumps(row)+"\n")
    receipt = json.loads((first/"result.json").read_text("utf-8"))
    receipt["files"]["responses.jsonl.gz"] = sha(first/"responses.jsonl.gz")
    (first/"result.json").write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(AssertionError): review_results(p, data, tmp_path/"corrupt-review.json")
