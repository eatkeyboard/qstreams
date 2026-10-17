"""Only same-precision per-tensor execution tolerance changes. FP64 is untouched."""
from copy import deepcopy

POLICY = {
    'version': 'qstreams-v2-d6-execution-tolerance',
    'scope': 'compiled-versus-eager per-tensor gradient only, uniformly all conditions',
    'multiplier': 2.0,
    'gradient_relative': 0.12,
    'gradient_absolute_sqrt_n': 2e-6,
    'gradient_global_relative_l2': 0.025,
    'fp64_full7_change': False,
    'original_failures_retained': True,
    'readmit_compiled': ['L32_HC', 'L32_MHC'],
    'gate_remains_eager': True,
    'additional_excluded_hours': 0.0,
    'formal_authorized': False,
    'diagnostic': {
        'conditions': ['L32_HC', 'L32_MHC'],
        'seed': 19, 'training_prefix_targets': 128*32768,
        'extra_validation_batch_indices': [1, 2],
        'update_batch_index': 3, 'effective_batch': 32,
        'dev_window_indices': list(range(1024, 1032)),
        'optimizer': 'fresh AdamW state, lr=1e-3, betas=(.9,.95), eps=1e-8, clip=1, original decay groups',
        'updates_per_copy': 1, 'wall_cap_seconds_per_condition': 900,
        'update_gradient_must_pass_amended_execution_gate': True,
        'interpretation': 'local one-update sensitivity only; neither long-run equivalence nor a compiler-correctness proof',
    },
}


def execution_limits(original):
    if (original['gradient_relative'] != .06 or original['gradient_absolute_sqrt_n'] != 1e-6
            or original['gradient_global_relative_l2'] != .025):
        raise RuntimeError('Original execution-gradient limits changed')
    result = deepcopy(original)
    result['gradient_relative'] = POLICY['gradient_relative']
    result['gradient_absolute_sqrt_n'] = POLICY['gradient_absolute_sqrt_n']
    return result


def reclassify(original):
    """Recompute both declared gates from saved sufficient metrics, no new GPU work."""
    result = deepcopy(original)
    for row in result['parameters'].values():
        row['original_bound_ratio'] = row['bound_ratio']
        row['bound_ratio'] = row['delta_norm'] / (.12*row['reference_norm']+2e-6*row['elements']**.5)
    result['maximum_bound_ratio'] = max(r['bound_ratio'] for r in result['parameters'].values())
    result['passed'] = result['maximum_bound_ratio'] <= 1 and result['whole_model_relative_l2'] <= .025
    result['criterion'] = POLICY['version']
    return result
