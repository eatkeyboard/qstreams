"""Independent arithmetic on SD1 saved scalars; no tensors or old model reads."""
from __future__ import annotations
import math
import statistics


def close(a, b, *, rtol=2e-12, atol=2e-14):
    if not (math.isfinite(a) and math.isfinite(b)) or not math.isclose(a, b, rel_tol=rtol, abs_tol=atol):
        raise AssertionError((a, b))


def review_field(record):
    if record["schema"] != "sd1-native-direction-window" or record["targets"] <= 0:
        raise AssertionError("Wrong saved record")
    if record["objective"] != "mean_next_token_CE" or not math.isfinite(record["baseline_ce"]):
        raise AssertionError("Wrong objective or nonfinite baseline")
    checks = 2
    seen = set()
    for r in record["rows"]:
        key = (r["layer"], r["slot"])
        if key in seen:
            raise AssertionError("Duplicate live destination")
        seen.add(key)
        w, g, dot = r["write_squared_norm"], r["gradient_squared_norm"], r["ce_gain_derivative"]
        if min(w, g) < 0 or not math.isfinite(w+g+dot):
            raise AssertionError("Nonfinite/negative squared norm")
        close(r["signed_utility"], -dot)
        direct = r["autograd_gain_derivative"]
        if not math.isfinite(direct) or abs(dot-direct) > 2e-8+2e-5*abs(direct):
            raise AssertionError("Native-write dot and direct gain derivative disagree")
        close(r["write_rms"], math.sqrt(w/r["coordinates"]))
        den = math.sqrt(w*g)
        if r["cosine_defined"] != (den > 0):
            raise AssertionError("Undefined cosine mislabeled")
        if den:
            close(r["write_gradient_cosine"], dot/den)
            close(r["benefit_cosine"], -dot/den)
            if abs(dot/den) > 1+1e-10:
                raise AssertionError("Invalid cosine")
        elif r["write_gradient_cosine"] is not None or r["benefit_cosine"] is not None:
            raise AssertionError("Zero norm cannot imply orthogonality")
        checks += 7
    for i, total in enumerate(record["layer_joint_signed_utility"], 1):
        rows = [r for r in record["rows"] if r["layer"] == i]
        if [r["slot"] for r in rows] not in ([0], [0, 1, 2, 3]):
            raise AssertionError("Missing or unplanned destination")
        close(total, math.fsum(r["signed_utility"] for r in rows))
        checks += 2
    return checks


def paired_response(baseline, intervened, signed_utility, gain):
    if not all(math.isfinite(x) for x in (baseline, intervened, signed_utility, gain)):
        raise ValueError("Finite saved scalars required")
    delta = intervened-baseline
    prediction = (1-gain)*signed_utility
    return {"delta_ce": delta, "predicted_delta_ce": prediction,
            "prediction_residual": delta-prediction}


def seed_summary(values_by_seed):
    if set(values_by_seed) != {1001, 2002, 3003}:
        raise ValueError("Three trained seeds, not development windows, are required")
    values = [values_by_seed[s] for s in (1001, 2002, 3003)]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite seed result")
    return {"by_seed": values_by_seed, "mean": math.fsum(values)/3,
            "sample_sd": statistics.stdev(values), "n_seeds": 3}
