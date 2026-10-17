"""Second-process saved-scalar checks, independent from GPU reduction code."""
from __future__ import annotations

import gzip
import json
import math
import os
from collections import defaultdict

from .plan import read, sha, write_new
from .recompute import close, review_field, seed_summary


def verify_qualification(result, entry, plan):
    checks = 0
    rules = plan["qualification"]["rules"]
    if result["status"] != "passed" or not all(result["gates"].values()):
        raise AssertionError("GPU worker reported a failed qualification")
    if [r["window"] for r in result["windows"]] != plan["qualification_windows"]:
        raise AssertionError("Qualification windows changed")
    ce = []
    for row in result["windows"]:
        if not all(row[k] for k in ("noop_exact", "alpha1_exact", "repeat_exact", "causal_exact", "field_ce_exact")):
            raise AssertionError("Noop/repeat/causal/field consistency failure")
        if not 0 <= row["relative_logits_l2"] <= rules["reference_relative_logits_max"]:
            raise AssertionError("FP32 reference logits failure")
        ce.append(row["ce_bf16"]-row["ce_fp32"]); checks += 6
    if (not all(math.isfinite(x) for x in ce) or
            abs(math.fsum(ce)/len(ce)) > rules["reference_ce_abs_mean_max"] or
            math.fsum(abs(x) for x in ce)/len(ce) > rules["reference_ce_mean_abs_max"]):
        raise AssertionError("FP32 reference CE failure")
    expected_slots = [(l, s) for l in range(1, 17)
                      for s in ((0,) if entry["mode"].endswith("_main") and l == 16 else range(4))]
    if [f["window"] for f in result["native_fields"]] != plan["qualification_windows"]:
        raise AssertionError("Native direction qualification coverage changed")
    for f in result["native_fields"]+[result["fp32_field_window0"]]:
        if [(r["layer"], r["slot"]) for r in f["rows"]] != expected_slots:
            raise AssertionError("Wrong actual destination coverage")
        checks += review_field(f)
        for r in f["rows"]:
            if abs(r["ce_gain_derivative"]-r["autograd_gain_derivative"]) > rules["dot_atol"]+rules["dot_rtol"]*abs(r["autograd_gain_derivative"]):
                raise AssertionError("Dot/autograd mismatch")
            checks += 1
    targets = {(a["layer"], tuple(a["slots"])) for a in entry["arms"] if a["layer"] in (1, 8, 16)}
    fd_seen = set()
    for r in result["finite_differences"]:
        key = (r["layer"], tuple(r["slots"]))
        if key in fd_seen: raise AssertionError("Duplicate FD")
        fd_seen.add(key)
        h = rules["fd_epsilon"][0]
        a, b = r["fine"], r["coarse"]
        if (a["epsilon"], b["epsilon"]) != (h, 2*h): raise AssertionError("Changed FD spacing")
        d1 = (a["ce_plus"]-a["ce_minus"])/(2*h)
        d2 = (b["ce_plus"]-b["ce_minus"])/(4*h)
        values = [a["ce_plus"], a["ce_minus"], b["ce_plus"], b["ce_minus"]]
        bound = abs(d1-d2)+rules["fd_roundoff_multiplier"]*2**-23*max(1., *(abs(x) for x in values))/h
        derivative = math.fsum(v["ce_gain_derivative"] for v in result["fp32_field_window0"]["rows"]
                              if v["layer"] == r["layer"] and v["slot"] in r["slots"])
        for name, value in (("fine_derivative", d1), ("coarse_derivative", d2), ("allowance", bound),
                            ("autograd_derivative", derivative), ("absolute_error", abs(derivative-d1))):
            close(r["decision"][name], value); checks += 1
        if abs(derivative-d1) > bound or not r["decision"]["passed"]:
            raise AssertionError("FP32 finite-difference sanity failed")
        if r["decision"]["finite_difference_sign_resolved"] != (abs(d1) > bound):
            raise AssertionError("Small FD sign misrepresented")
    if fd_seen != targets: raise AssertionError("FD anchor coverage changed")
    expected_probes = {a["name"] for a in entry["arms"] if a["layer"] in (1, 8, 16) and a["gain"] in (0., 2.)}
    if {r["arm"] for r in result["endpoint_probes"]} != expected_probes or len(result["endpoint_probes"]) != len(expected_probes):
        raise AssertionError("Endpoint probe coverage changed")
    if not all(r["repeat_exact"] and r["causal_exact"] and math.isfinite(r["ce"]) for r in result["endpoint_probes"]):
        raise AssertionError("Intervention endpoint failed")
    if set(result["arm_seconds"]) != {a["name"] for a in entry["arms"]} or not all(math.isfinite(x) and x > 0 for x in result["arm_seconds"].values()):
        raise AssertionError("Incomplete measured cost")
    if (rules["actual_forward_operator"] not in result["operators"]["forward"] or
            rules["actual_backward_operator"] not in result["operators"]["gradient"]):
        raise AssertionError("Unexpected actual backend")
    for k, bound in (("allocated_bytes", "allocated_gib_max"), ("reserved_bytes", "reserved_gib_max")):
        if not 0 < result["memory"][k] <= rules[bound]*2**30: raise AssertionError("Resource failure")
    return checks+len(expected_probes)*3+len(entry["arms"])+8


def review_qualification(plan_path, directory, output):
    plan = read(plan_path); checks = 0; files = {}; auths = set(); cost = 0.; pids = set()
    for entry in plan["models"]:
        path = directory/entry["run"]/"result.json"
        result = read(path)
        if result["run"] != entry["run"] or result["plan_sha256"] != sha(plan_path) or result["checkpoint_sha256"] != entry["checkpoint"]["sha256"]:
            raise AssertionError("Qualification identity mismatch")
        pids.add(result["pid"]); auths.add(result["authorization_sha256"])
        checks += verify_qualification(result, entry, plan)
        files[entry["run"]+"/result.json"] = sha(path)
        # Worst observed arm rather than a mean: intervention overhead is real.
        cost += len(plan["evaluation_windows"])*(len(entry["arms"])*max(result["arm_seconds"].values())+
                         max(f["seconds"] for f in result["native_fields"]))
    if os.getpid() in pids or len(auths) != 1: raise AssertionError("Independent process/single authorization required")
    receipt = {"schema": "sd1-qualification-review", "status": "passed", "pid": os.getpid(),
        "plan_sha256": sha(plan_path), "authorization_sha256": next(iter(auths)), "files": files,
        "checks": checks, "measured_remaining_raw_hours": cost/3600,
        "projected_remaining_hours": cost*1.25/3600+1,
        "cost_rule": "32 windows times (arm_count times slowest measured arm + slowest field), x1.25 +1h collection/review",
        "scope": "saved finite scalars and recorded equality/backend outcomes; no replay of raw activations or gradients"}
    write_new(output, receipt)
    return receipt


def json_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def review_results(plan_path, directory, output):
    plan = read(plan_path); checks = 0; bindings = {}; all_groups = defaultdict(dict)
    native_groups = defaultdict(dict); joint_groups = defaultdict(dict)
    pids, auths = set(), set()
    for entry in plan["models"]:
        folder = directory/entry["run"]; result = read(folder/"result.json")
        if (result["status"] != "complete" or result["run"] != entry["run"] or
                result["plan_sha256"] != sha(plan_path) or result["checkpoint_sha256"] != entry["checkpoint"]["sha256"]):
            raise AssertionError("Wrong complete result identity")
        pids.add(result["pid"]); auths.add(result["authorization_sha256"])
        for name in ("fields.jsonl.gz", "responses.jsonl.gz"):
            if sha(folder/name) != result["files"][name]: raise AssertionError("Saved evidence changed")
            bindings[entry["run"]+"/"+name] = sha(folder/name)
        bindings[entry["run"]+"/result.json"] = sha(folder/"result.json")
        fields = list(json_lines(folder/"fields.jsonl.gz"))
        if [f["window"] for f in fields] != plan["evaluation_windows"]: raise AssertionError("Field windows changed")
        by_window = {f["window"]: f for f in fields}
        expected_slots = sorted({(a["layer"], a["slots"][0]) for a in entry["arms"] if len(a["slots"]) == 1})
        for f in fields:
            checks += review_field(f)
            if [(r["layer"], r["slot"]) for r in f["rows"]] != expected_slots:
                raise AssertionError("Measured destination inventory changed")
            if f["run"] != entry["run"] or f["plan_sha256"] != sha(plan_path) or f["checkpoint_sha256"] != entry["checkpoint"]["sha256"]:
                raise AssertionError("Wrong field identity")
        rows = iter(json_lines(folder/"responses.jsonl.gz"))
        values, utilities, residuals, interactions = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        for index in plan["evaluation_windows"]:
            field = by_window[index]; dose = {}
            for arm in entry["arms"]:
                row = next(rows)
                if (row["run"], row["window"], row["arm"], row["layer"], row["slots"], row["gain"], row["plan_sha256"], row["checkpoint_sha256"]) != (
                        entry["run"], index, arm["name"], arm["layer"], arm["slots"], arm["gain"], sha(plan_path), entry["checkpoint"]["sha256"]):
                    raise AssertionError("Wrong paired response coverage")
                utility = math.fsum(r["signed_utility"] for r in field["rows"] if r["layer"] == arm["layer"] and r["slot"] in arm["slots"])
                close(row["baseline_ce"], field["baseline_ce"]); close(row["signed_utility"], utility)
                delta = row["ce"]-row["baseline_ce"]; pred = (1-arm["gain"])*utility
                close(row["delta_ce"], delta); close(row["predicted_delta_ce"], pred)
                close(row["prediction_residual"], delta-pred)
                if arm["name"] == "baseline": close(row["ce"], field["baseline_ce"])
                values[arm["name"]].append(delta); residuals[arm["name"]].append(delta-pred)
                dose[(arm["layer"], tuple(arm["slots"]), arm["gain"])] = delta
                checks += 7
            for r in field["rows"]: utilities[(r["layer"], r["slot"])].append(r["signed_utility"])
            for (layer, slots, gain), delta in dose.items():
                if len(slots) == 4:
                    interactions[f"L{layer:02d}-g{gain:g}"].append(delta-math.fsum(dose[(layer, (s,), gain)] for s in slots))
        if next(rows, None) is not None: raise AssertionError("Unexpected additional response rows")
        prefix = entry["family"]+"/"+entry["mode"]+"/"
        for name, v in values.items():
            mean = math.fsum(v)/len(v)
            close(result["mean_delta_by_arm"][name], mean)
            all_groups[prefix+name][entry["seed"]] = mean
        for (layer, slot), v in utilities.items(): native_groups[prefix+f"L{layer:02d}-s{slot}"][entry["seed"]] = math.fsum(v)/len(v)
        for name, v in interactions.items(): joint_groups[prefix+name][entry["seed"]] = math.fsum(v)/len(v)
    if os.getpid() in pids or len(auths) != 1: raise AssertionError("Independent CPU/single authorization required")
    receipt = {"schema": "sd1-results-review", "status": "passed", "pid": os.getpid(),
        "plan_sha256": sha(plan_path), "authorization_sha256": next(iter(auths)), "checks": checks,
        "files": bindings, "response_delta_ce": {k: seed_summary(v) for k, v in all_groups.items()},
        "native_signed_utility": {k: seed_summary(v) for k, v in native_groups.items()},
        "joint_minus_sum_individual_delta": {k: seed_summary(v) for k, v in joint_groups.items()},
        "replication_unit": "trained seed, sample SD; windows first averaged within model",
        "raw_activations_or_gradients_recomputed": False}
    write_new(output, receipt)
    return receipt
