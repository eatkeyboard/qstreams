from pathlib import Path
from datetime import datetime, timezone
import argparse
import inspect
import os
import shlex
import sys

from qstreams_test_v1.common import read, save, sha
from qstreams_test_t1run import pipeline

NETWORK_KEYS = {'http_proxy', 'https_proxy', 'no_proxy', 'REQUESTS_CA_BUNDLE', 'SSL_CERT_FILE'}

def configure_network(path=Path('/etc/network_turbo')):
    keys = []
    for token in shlex.split(Path(path).read_text(), comments=True):
        key, separator, value = token.partition('=')
        if separator and key in NETWORK_KEYS:
            os.environ[key] = value
            keys.append(key)
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '60'
    return keys

def verify_exclusions(output, config):
    output = Path(output)
    if {x.name for x in output.iterdir()} != {'excluded.sqlite', 'excluded.json'}:
        raise RuntimeError('NF1 requires no test document/token attempt')
    result = read(output / 'excluded.json')
    if result['sha256'] != sha(output / 'excluded.sqlite'):
        raise RuntimeError('Completed exclusion union changed')
    expected = config['exclusions']
    if len(result['inputs']) != len(expected):
        raise RuntimeError('Exclusion inventory count changed')
    for old, bound in zip(result['inputs'], expected):
        if {k: old[k] for k in bound} != bound:
            raise RuntimeError('Exclusion inventory identity changed')
    return result

def resumed_preparation_function():
    """Reuse the complete frozen preparation body after its two completed actions.

    Only directory creation and the already completed exclusion union are replaced.
    The tokenizer/source revisions, shard order, hashing, encoder, writer and audit
    remain the original function body, byte-for-byte outside these two statements.
    """
    from qstreams_test_v1 import prepare_data
    source = inspect.getsource(prepare_data.prepare)
    replacements = {
        '    output.mkdir(parents=True, exist_ok=False)\n': '',
        "    exclusions = exclusion_index(ex, config['exclusions'], lambda: guard.check('exclusions'))\n":
        '    exclusions = verify_exclusions(output, config)\n',
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise RuntimeError('Frozen preparation source does not match NF1')
        source = source.replace(old, new, 1)
    namespace = dict(vars(prepare_data))
    namespace['verify_exclusions'] = verify_exclusions
    exec(compile(source, '<T1 NF1 completed-prefix continuation>', 'exec'), namespace)
    return namespace['prepare']

def validate(root, supplement_sha):
    root = Path(root)
    path = root / 'network-nf1.json'
    if sha(path) != supplement_sha:
        raise RuntimeError('NF1 supplement identity changed')
    supplement = read(path)
    for name, expected in supplement['fixed_inputs'].items():
        if sha(root / name) != expected:
            raise RuntimeError('NF1 fixed input changed: ' + name)
    source = Path(supplement['source_directory'])
    for name, expected in supplement['source_files'].items():
        if sha(source / name) != expected:
            raise RuntimeError('NF1 source changed: ' + name)
    plan, auth, guard, binding = pipeline.validate_deployment(root)
    guard.check('NF1 continuation')
    stop = read(root / 'PIPELINE_STOP.json')
    if stop['message'] != 'data exited 1; saved, no automatic retry':
        raise RuntimeError('NF1 only handles the recorded pre-data network failure')
    log = (root / 'jobs/data/output.log').read_text(errors='replace')
    if 'LocalEntryNotFoundError' not in log or 'Network is unreachable' not in log:
        raise RuntimeError('NF1 requires the recorded network exception')
    if (root / 'qualifications').exists() or (root / 'scores').exists():
        raise RuntimeError('No scientific job may have been attempted before NF1')
    verify_exclusions(root / 'data', plan['data'])
    return plan, auth, guard, binding, supplement

def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['data', 'pipeline'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--supplement-sha', required=True)
    args = p.parse_args()
    root = args.root.resolve()
    plan, auth, guard, binding, supplement = validate(root, args.supplement_sha)
    if args.action == 'data':
        keys = configure_network()
        save(root / 'NETWORK_NF1_ENVIRONMENT.json', {
            'keys_only': keys, 'secrets_logged': False, 'original_clock_sha256': sha(root / 'clock.json'),
            'completed_exclusions_reused_sha256': sha(root / 'data/excluded.sqlite')})
        resumed_preparation_function()(plan, root / 'data', auth['source_cache_directory'], guard)
        return
    original_job, original_save = pipeline.run_job, pipeline.save
    def run_job(directory, name, command, bound_guard, **kwargs):
        if name == 'data':
            # The two-hour data stage starts at the original attempt, not recovery.
            start = datetime.fromisoformat(read(root / 'jobs/data/start.json')['at'])
            elapsed = (datetime.now(timezone.utc) - start).total_seconds()
            kwargs['stage_deadline'] = pipeline.time.monotonic() + 7200 - elapsed
            name = 'data-network-nf1'
            command = [sys.executable, '-B', '-m', 'qstreams_test_t1_nf1.entry', 'data',
                       '--root', str(root), '--supplement-sha', args.supplement_sha]
        return original_job(directory, name, command, bound_guard, **kwargs)
    def preserve_save(path, value):
        path = Path(path)
        if path.parent == root and path.name in {'PIPELINE_START.json', 'PIPELINE_STOP.json', 'PIPELINE_COMPLETE.json'}:
            path = path.with_name(path.stem + '_NF1.json')
        return original_save(path, value)
    pipeline.run_job, pipeline.save = run_job, preserve_save
    sys.argv = ['qstreams_test_t1run.pipeline', '--root', str(root),
                '--authorization-sha', sha(root / 'authorization.json')]
    pipeline.main()

if __name__ == '__main__':
    main()
