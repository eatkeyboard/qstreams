"""Build a reviewable SD1 manifest using accepted small records only."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .directions import GAINS, targets_from_inventory

CONDITIONS = (("JOINT_FFN", "qkv_o_bottleneck"),
              ("JOINT_FFN", "qkv_o_bottleneck_main"),
              ("INDEPENDENT_FFN", "qkv_o_independent"),
              ("INDEPENDENT_FFN", "qkv_o_independent_main"))
SEEDS = (1001, 2002, 3003)
QUALIFICATION_WINDOWS = tuple(range(8))
EVALUATION_WINDOWS = tuple(range(16, 48))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path: Path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=True, indent=2, allow_nan=False)


def arms(mode: str) -> list[dict]:
    slots = [(0, 1, 2, 3)]*15 + ([(0,)] if mode.endswith("_main") else [(0, 1, 2, 3)])
    result = [{"name": "baseline", "layer": None, "slots": [], "gain": 1.0}]
    for target in targets_from_inventory(slots):
        result.extend({"name": f"{target.name}-g{gain:g}", "layer": target.layer+1,
                       "slots": list(target.slots), "gain": gain}
                      for gain in GAINS if gain != 1)
    return result


def source_files() -> dict:
    repo = Path(__file__).resolve().parents[2]
    packages = ("qstreams_v2_32", "qstreams_attn_transfer", "qstreams_attn_transfer_run",
                "qstreams_attn_transfer_r2", "qstreams_attn_transfer_r3", "qstreams_attn_transfer_r4",
                "qstreams_attn_transfer_r5", "qstreams_attn_transfer_r6", "qstreams_attn_transfer_tc1",
                "qstreams_attn_transfer_supplement_run", "qstreams_signed_ffn_v1")
    paths = [p for name in packages for p in (repo/"src"/name).glob("*.py")]
    paths += list((repo/"tests/qstreams_signed_ffn_v1").glob("*.py"))
    paths += list((repo/"ops/signed_ffn_v1").glob("*.py"))
    paths += [repo/"docs/PLAN_QSTREAMS_SIGNED_FFN_SD1_20261013.md"]
    paths += list((repo/"paper/qstreams-sd1").glob("*.tex"))
    paths += list((repo/"paper/qstreams-sd1").glob("*.bib"))
    paths += [repo/"requirements"/name for name in ("qstreams-v2-32-cloud-lock.txt", "qstreams-v2-32-cpu-lock.txt")]
    paths += [repo/"protocol"/name for name in
              ("qstreams-v2-32.json", "qstreams-attn-transfer-r1.json", "qstreams-attn-transfer-r2.json",
               "qstreams-attn-transfer-r3.json", "qstreams-attn-transfer-r4.json", "qstreams-attn-transfer-r5.json",
               "qstreams-attn-transfer-r6.json", "qstreams-attn-transfer-tc1.json")]
    return {p.relative_to(repo).as_posix(): sha(p) for p in sorted(paths)}


def generate(root: Path, output: Path) -> dict:
    accepted144 = root/"closing-144-20261010/ACCEPTANCE.json"
    accepted162 = root/"closing-162-20261012/ACCEPTANCE.json"
    paper = root/"paper-v2-20261013/FREEZE.json"
    expected = ((accepted144, "c2a3edb6353fd2de8d522eede0ea0e2785c41663b1fd4b00d3cc1edad2dd6140"),
                (accepted162, "b8b508bf30755938a5418ac7f131a2b125a42ecd846d2ae4e98df1f371c30bb7"),
                (paper, "56836ea43c0959cf48f9d3e7b0c668f62aa0cd02c6fd7a71098e632b115082ad"))
    for path, wanted in expected:
        if sha(path) != wanted:
            raise RuntimeError(f"Accepted input changed: {path.name}")
    backup = root/"closing-144-20261010/backup-manifest.json"
    scores = root/"closing-162-20261012/report/combined-statistics.json"
    binding = root/"qualification-20261001/data-binding.json"
    delivery = root/"closing-162-20261012/delivery-data.json"
    if sha(backup) != read(accepted144)["bindings"]["backup-manifest.json"]["sha256"]:
        raise RuntimeError("Accepted checkpoint inventory changed")
    if sha(delivery) != read(accepted162)["bindings"]["delivery-data.json"]["sha256"]:
        raise RuntimeError("Accepted delivery evidence changed")
    if sha(scores) != read(delivery)["report_sha256"]:
        raise RuntimeError("Accepted combined score/cost table changed")
    if sha(binding) != "188bc492598b0f3ac047fd89120ee867e633f69e46bb162b8da929d9801ac269":
        raise RuntimeError("Previously verified train/dev binding changed")
    files, rows = read(backup)["files"], read(scores)["rows"]
    models = []
    for family, mode in CONDITIONS:
        for seed in SEEDS:
            run = f"{seed}-{family}-{mode}"
            checkpoints = [x for x in files if x.get("run") == run and x["kind"] == "final"]
            matches = [r for r in rows if (r["family"], r["mode"], r["seed"]) == (family, mode, seed)]
            if len(checkpoints) != 1 or len(matches) != 1:
                raise RuntimeError("Ambiguous or missing accepted checkpoint/score")
            score, ck = matches[0], checkpoints[0]
            models.append({"run": run, "family": family, "mode": mode, "seed": seed,
                "checkpoint": {k: ck[k] for k in ("path", "bytes", "sha256", "identity_sha256")},
                "historical_numeric_status": score["numeric_status"],
                "historical_score_admission": score["score_admission"],
                "dev_8M_seconds": score["dev_seconds"], "arms": arms(mode)})
    forward_seconds = math.fsum(m["dev_8M_seconds"]/8192*len(m["arms"])*len(EVALUATION_WINDOWS) for m in models)
    # These multipliers are planning assumptions, not a measured backward cost.
    field_seconds = math.fsum(m["dev_8M_seconds"]/8192*len(EVALUATION_WINDOWS)*4 for m in models)
    qualification_seconds = math.fsum(m["dev_8M_seconds"]/8192*256*8 for m in models)
    total = (2*(forward_seconds+field_seconds)+qualification_seconds)*1.25/3600 + 1
    count = sum(len(m["arms"]) for m in models)
    plan = {
        "schema": "qstreams-signed-ffn-v1-plan", "status": "local_preparation_no_gpu_authorization",
        "method_source": {"author": "Zhibo Yang", "year": 2026, "version": "2607.16254v1",
            "title": "More Than Memory: Task-Conditioned Signed FFN Writes in Long-Context Retrieval",
            "url": "https://arxiv.org/html/2607.16254v1", "sections": ["3.2", "3.3", "Appendix E"],
            "implementation": "Independent implementation from paper equations; author code not located in consulted links"},
        "objective": "mean complete-sequence next-token CE on already-used dev",
        "signed_utility": "S_lj = -sum_{token,feature} native_write_lj * d(mean_CE)/d(write_lj)",
        "prediction": "CE(alpha)-CE(1) approximately (1-alpha)*S_lj near alpha=1",
        "replication_unit": "trained seed; windows paired within each frozen model",
        "models": models, "model_count": len(models), "condition_count": count,
        "nonbaseline_conditions": count-len(models), "gains": list(GAINS),
        "layers_one_based": list(range(1, 17)), "directions": "each live destination and all live destinations jointly",
        "terminal_alias": "main-readout layer16 all equals slot0; evaluate once, never invent pruned slot results",
        "qualification_windows": list(QUALIFICATION_WINDOWS), "evaluation_windows": list(EVALUATION_WINDOWS),
        "split": "dev", "context": 1024, "batch": 1, "cache": False,
        "forward_window_count": count*len(EVALUATION_WINDOWS),
        "forward_targets": count*len(EVALUATION_WINDOWS)*1024,
        "native_backward_windows": len(models)*len(EVALUATION_WINDOWS),
        "optimizer_updates": 0, "new_training_runs": 0, "new_checkpoint_backups": 0,
        "precision": "original eager BF16/FP32 residual+head, plus explicitly labelled FP32 qualification reference",
        "qualification": {
            "rules": __import__("qstreams_signed_ffn_v1.qualification", fromlist=["RULES"]).RULES,
            "no_op_and_alpha1_logits": "bitwise exact on dev0-7",
            "repeat_and_causal_prefix": "bitwise exact",
            "frozen_state_and_rng": "exact restoration; no parameter gradients or optimizer",
            "reference_ce_abs_mean_max": 0.0005, "reference_ce_mean_abs_max": 0.0005,
            "reference_relative_logits_max": 0.01,
            "dot_vs_alpha_autograd": "all live slots, per-window; FP32 accumulation error recorded",
            "fp32_finite_difference": "window0, layers1/8/16, each live slot and their joint gain; h=.01/.02, fixed truncation/roundoff allowance; unresolved small signs retained",
            "bf16_response_check": "native gains .9/1.1 compare measured response with saved derivative; retain disagreement as result",
            "actual_backend": "profile original no-op and gradient path; no automatic backend switch",
            "allocated_gib_max": 28, "reserved_gib_max": 30,
            "new_qualification_required": True, "old_post_hoc_admissions_inherited": False},
        "outputs": ["per-window CE/paired delta", "per-layer/slot write-gradient dot and alpha gradient",
                    "write/gradient norms and defined cosine", "finite differences and prediction residuals",
                    "joint-minus-sum-of-individual finite response", "within-model means and across-seed sample SD"],
        "interpretation": ["destination-local causal dose at one layer with downstream recomputation",
                           "first-order all-stream derivative sums; finite dose effects need not",
                           "continuous CE responses, no imported retrieval-margin .1 weak band",
                           "no fixed semantic stream labels or new independent holdout claim",
                           "no inference of a gain policy or architecture retraining benefit"],
        "quote": {"status": "provisional_reference_based_not_new_gpu_measurement",
            "reference_forward_hours": forward_seconds/3600, "reference_backward_4forward_hours": field_seconds/3600,
            "qualification_256windows_times8_hours": qualification_seconds/3600,
            "assumed_new_engine_slowdown": 2, "safety_factor": 1.25, "fixed_deploy_io_review_hours": 1,
            "estimated_total_hours": total, "proposed_cap_hours": math.ceil(total), "qualification_subcap_hours": 1,
            "per_model_timeout_seconds": {"qualify": 300, "measure": 1800},
            "local_and_remote_output_budget_gib": 4,
            "admission": "New single clock includes setup/idle/IO. Only measured remaining cost fitting the approved cap can proceed. No extension or old balance transfer."},
        "source_files": source_files(),
        "data_binding_sha256": sha(binding),
        "inputs": {str(p): sha(p) for p in (accepted144, accepted162, paper, backup, scores, binding, delivery)},
        "GPU_authorized": False, "GPU_executed": False,
        "execution_adapter_complete": True,
        "execution_adapter_status": "CPU preparation, not a GPU qualification receipt",
        "pending_before_gpu": ["new explicit numeric resource approval", "independent source/plan review and freeze",
                               "cloud environment, original identities, lock and resource preflight"]}
    output.mkdir(parents=True, exist_ok=True)
    write_new(output/"plan.json", plan)
    return plan
