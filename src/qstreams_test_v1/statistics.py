"""Use seeds as replicates and retain every frozen contrast regardless of direction."""
import math
import statistics
from .common import SEEDS, TARGETS, verify_plan

def validate_score(row, *, targets=TARGETS):
    values = row['sample_ce']
    if (row['tokens'] != targets or len(values) != targets // 1024
            or row['window_ids'] != list(range(targets // 1024))
            or not all(math.isfinite(x) for x in values)):
        raise ValueError('Incomplete, unordered or nonfinite test scores')
    mean = math.fsum(values) / len(values)
    if (not math.isfinite(row['ce']) or not math.isfinite(row['ppl'])
            or abs(row['ce'] - mean) > 2e-10 or abs(row['ppl'] - math.exp(mean)) > 2e-8):
        raise ValueError('Saved window arithmetic mismatch')
    return mean

def summarize(plan, scores):
    verify_plan(plan)
    if set(scores) != {r['run'] for r in plan['models']}:
        raise ValueError('A complete all162 result is required')
    cells = {}
    for row in plan['models']:
        item = scores[row['run']]
        if (item['checkpoint_sha256'] != row['checkpoint']['sha256']
                or item['plan_sha256'] != plan['sha256']):
            raise ValueError('Score provenance mismatch')
        cells.setdefault(row['condition'], {})[row['seed']] = validate_score(item)
    estimates = {k: {'by_seed': v, 'mean': statistics.mean(v.values()), 'sample_sd': statistics.stdev(v.values())}
                 for k, v in cells.items()}
    contrasts = {}
    for name, weights in plan['contrasts'].items():
        values = {seed: math.fsum(w * cells[condition][seed] for condition, w in weights.items()) for seed in SEEDS}
        contrasts[name] = {'weights': weights, 'by_seed': values, 'mean': statistics.mean(values.values()),
                           'sample_sd': statistics.stdev(values.values())}
    return {'cells': estimates, 'contrasts': contrasts, 'replication_unit': 'training_seed',
            'new_significance_filter': False, 'scope': {'models': 162, 'conditions': 54}}
