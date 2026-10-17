"""D7 measures finite discrepancies before deciding execution eligibility."""
POLICY = {
    'version': 'qstreams-v2-d7-bounded-impact',
    'hc_runtime': 'existing_qualified_eager_micro16',
    'gate_runtime': 'existing_qualified_eager_micro16',
    'execution_tolerance': 'unchanged_D6_two_times_per_tensor_only',
    'fp64_full7_change': False, 'original_failures_retained': True,
    'development_cap_hours': 36, 'additional_excluded_hours': 0,
    'clock_reset': False, 'formal_authorized': False,
    'diagnostic': {
        'condition': 'L32_MHC', 'seed': 19, 'training_prefix_targets': 128*32768,
        'effective_batch': 32, 'static_batch_indices': [0, 1, 2],
        'common_eager_warmup_batch_indices': list(range(3, 11)),
        'paired_batch_indices': list(range(11, 43)),
        'dev_window_indices': list(range(1024, 1032)),
        'score_after_steps': [0, 1, 8, 16, 32],
        'wall_cap_seconds': 3600, 'lr': .001,
        'optimizer': 'AdamW .9/.95 eps1e-8, clip1, original decay groups; shared eight-step nonzero moments',
        'finite_gradient_exceedance_action': 'record_and_complete_observation',
        'hard_guards': ['identity', 'shape', 'nonfinite', 'repeat', 'causality', 'forward_backend', 'budget'],
        'short_observation_ce_flag': .0005,
        'short_observation_update_l2_flag': .025,
        'flags_are': 'conservative runtime choice only, not a long-run harm test or relaxation of execution admission',
    },
    'fallback': 'If the bounded observation is inconclusive, times out, exceeds diagnostic memory, or fails the unchanged D6 gradient gate, select the already screened mHC eager candidate and rerun its three LR pilots, subject to budget admission.',
    'tail_reserve_seconds': 7200,
}


def runtime_decision(impact):
    """A short trajectory never overrides a failed same-state execution gate."""
    if impact.get('status') != 'complete':
        return {'compiled_supported': False, 'reason': 'bounded_diagnostic_incomplete'}
    static = impact['static_checks']
    if [r['batch_index'] for r in static] != [0,1,2] or any(not r['validation']['passed'] for r in static):
        return {'compiled_supported': False, 'reason': 'unchanged_D6_execution_gate_failed'}
    spec = POLICY['diagnostic']
    if ([r['step'] for r in impact['paired_steps']] != list(range(1,33)) or
        [r['step'] for r in impact['dev_comparisons']] != spec['score_after_steps']):
        return {'compiled_supported':False,'reason':'paired_observation_incomplete'}
    ce = max(max(abs(r['mean_signed_difference']), r['mean_absolute_difference']) for r in impact['dev_comparisons'])
    update = impact['final_cumulative_updates']['whole_relative_l2']
    supported = ce <= spec['short_observation_ce_flag'] and update <= spec['short_observation_update_l2_flag']
    return {'compiled_supported': supported,
            'reason': 'existing_execution_gate_and_bounded_observation_supported' if supported else 'short_observation_flag',
            'max_abs_mean_dev_difference': ce, 'cumulative_update_relative_l2': update,
            'long_run_harmlessness_established': False}
