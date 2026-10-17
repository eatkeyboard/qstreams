"""Resume exactly six qualifications; all current pilots and seven results are reused."""
from copy import deepcopy
from pathlib import Path
from qstreams_v2_32.artifacts import atomic_json, read_json, stage, Ledger, utc
from qstreams_v2_32.config import CONDITIONS, LEARNING_RATES, PILOT_TOKENS
from qstreams_v2_32.workflow import identity, immutable, select_learning_rates, pilot_key, quote
from qstreams_v2_32_logging.runtime import run_job
from qstreams_v2_32_resume_d6.development import inherited, can_reuse_qualification
from .resource import authorization, sha
from .policy import POLICY


def verify_lineage(root, lineage):
    for n, h in lineage['job_results'].items():
        if sha(root/'jobs'/n) != h: raise RuntimeError('Preserved job changed: '+n)
    for n, h in lineage['metadata_files'].items():
        if sha(root/n) != h: raise RuntimeError('Preserved identity changed: '+n)


def qualification_bound(root, lineage):
    return max(sum(inherited(root, n, lineage)['result']['job_wall_seconds']
                   for n in jobs.values()) for jobs in lineage['qualification_jobs'].values())


def restore(root, lineage):
    verify_lineage(root, lineage)
    executions = deepcopy(read_json(root/'development-d7/execution-selection.json'))
    old_selection = read_json(root/'development-d7/learning-rate-selection.json')
    prior = read_json(root/'development-d7/qualification-progress.json')['conditions']
    if (set(executions) != {c.key for c in CONDITIONS} or
        set(prior) != set(POLICY['inherited_qualifications']) or
        any(executions[k]['runtime']['compiled'] for k in ('L32_HC', 'L32_MHC', 'L32_F_G_bal'))):
        raise RuntimeError('D8 requires the exact preserved D7 runtime and qualification boundary')
    results = {}; paths = {}; names = []
    for c in CONDITIONS:
        for lr in LEARNING_RATES:
            name = lineage['pilot_jobs'][c.key][pilot_key(lr)]
            row = inherited(root, name, lineage); args = row['arguments']
            if (args['condition'] != c.key or args['lr'] != lr or
                args['runtime'] != executions[c.key]['runtime'] or args['tokens'] != PILOT_TOKENS):
                raise RuntimeError('Current pilot identity mismatch')
            results[c.key, lr] = row['result']; paths[c.key, lr] = args['run_directory']+'/final.pt'
            names.append(name)
    selection = select_learning_rates(results)
    if selection != old_selection: raise RuntimeError('Preserved LR selection changed')
    reused = {}; pending = []
    for c in CONDITIONS:
        lr = selection['selected'][c.key]; ex = executions[c.key]; weights = paths[c.key, lr]
        checksum = read_json((root/weights).with_suffix('.sha256.json'))['sha256']
        if c.key not in prior:
            pending.append((c, lr, ex, weights, checksum)); continue
        p = prior[c.key]
        if not can_reuse_qualification(p, lr, ex['runtime'], weights, checksum):
            raise RuntimeError('A completed qualification changed; refusing to replay it')
        rows = {kind: inherited(root, lineage['qualification_jobs'][c.key][kind], lineage)
                for kind in ('validation', 'audit', 'performance', 'overhead')}
        for row in rows.values():
            a = row['arguments']
            if a['condition'] != c.key or a['checkpoint'] != weights or a['runtime'] != ex['runtime']:
                raise RuntimeError('Reused qualification does not bind selected identity')
        if (rows['performance']['result'] != p['performance'] or rows['overhead']['result'] != p['overhead'] or
            rows['validation']['result']['backend'] != p['backend'] or
            rows['validation']['result']['inference_backends'] != p['inference_backends'] or
            rows['audit']['result']['numerical_status'] != p['audit_status']):
            raise RuntimeError('Preserved qualification differs from source receipts')
        reused[c.key] = p
    if [c.key for c, *_ in pending] != POLICY['remaining_qualifications']:
        raise RuntimeError('D8 remaining matrix changed')
    return executions, selection, reused, pending, names


def develop(root):
    from qstreams_v2_32.stages import preflight
    root = Path(root); auth, _ = authorization(root); ledger = Ledger(root); ledger.check()
    env = preflight(root); lineage = read_json(root/'lineage-d8.json')
    executions, selection, reused, pending, pilots = restore(root, lineage)
    per = qualification_bound(root, lineage)
    ledger.affordability(len(pending)*per+POLICY['tail_reserve_seconds'])
    with stage(root, 'development-d8'):
        science = identity(root); immutable(root/'development-d8/identity.json', science)
        atomic_json(root/'development-d8/environment.json', env)
        atomic_json(root/'development-d8/execution-selection.json', executions)
        atomic_json(root/'development-d8/learning-rate-selection.json', selection)
        atomic_json(root/'development-d8/reuse.json', {'pilot_jobs': pilots, 'new_pilot_runs': 0,
            'inherited_qualifications': list(reused), 'repeated_impact_diagnostic': False})
        result = {'status': 'complete', 'identity': science, 'conditions': reused,
            'learning_rates': selection, 'at': utc(), 'recovery': 'D8 bounded budget continuation',
            'policy': POLICY, 'resource_authorization_sha256': sha(root/'authorization-d8.json'),
            'operations_source': auth['resume_source'], 'inherited_qualifications': list(reused)}
        atomic_json(root/'development-d8/qualification-progress.json', result)
        for index, (c, lr, ex, weights, checksum) in enumerate(pending):
            ledger.check(); args = {'condition': c.key, 'runtime': ex['runtime'], 'checkpoint': weights}
            v = run_job(root, f'd8-selected-validation-{c.key}', {**args, 'mode': 'validate'},
                        timeout=600 if ex['runtime']['compiled'] else None)
            audit_file = f'development-d8/audits/{c.key}.json'
            a = run_job(root, f'd8-selected-audit-{c.key}', {**args, 'mode': 'audit', 'receipt': audit_file})
            p = run_job(root, f'd8-selected-performance-{c.key}',
                        {**args, 'mode': 'profile', 'warmup': 20, 'steps': 80, 'repeats': 3})
            o = run_job(root, f'd8-selected-overhead-{c.key}', {**args, 'mode': 'overhead',
                        'run_setup_seconds': max(0, p['job_wall_seconds']-300*p['mean_step_seconds'])})
            result['conditions'][c.key] = {'lr': lr, 'runtime': ex['runtime'], 'checkpoint': weights,
                'checkpoint_sha256': checksum, 'performance': p, 'backend': v['backend'],
                'inference_backends': v['inference_backends'], 'audit_file': audit_file,
                'audit_status': a['numerical_status'], 'execution_tolerance': v.get('execution_tolerance_policy'),
                'original_execution_gradient_passed': v.get('original_execution_gradient_passed'),
                'audit_seconds': a['seconds']+v['seconds'], 'overhead': o}
            per = max(per, sum(x['job_wall_seconds'] for x in (v, a, p, o)))
            atomic_json(root/'development-d8/qualification-progress.json', result)
            ledger.affordability((len(pending)-index-1)*per+POLICY['tail_reserve_seconds'])
        if identity(root) != science: raise RuntimeError('Scientific identity changed')
        verify_lineage(root, lineage)
        atomic_json(root/'development-d8/result.json', result)
        immutable(root/'development/result.json', result)
        q = quote(root, result)
        atomic_json(root/'development-d8/quote-completeness.json', {'quote_complete': False,
            'base_quote_sha256': q['sha256'], 'pending': ['depth GPU correctness/time/resident AdamW/integration',
            'complete quote and delivery backup'], 'formal_authorized': False})
        atomic_json(root/'status.json', {'status': 'awaiting_depth_diagnostics_and_delivery',
            'quote_sha256': q['sha256'], 'depth_gpu': 'not_run', 'formal_authorized': False, 'at': utc()})
        return q
