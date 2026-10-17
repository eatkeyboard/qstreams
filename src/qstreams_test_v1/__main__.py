"""Explicit, single-job entries. Deployment controller supplies a bound new clock."""
import argparse
from pathlib import Path
from .common import ResourceGuard, read, save, verify_plan

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare-data', 'qualify', 'score'])
    for name in ('plan', 'authorization', 'clock', 'output'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--cache')
    parser.add_argument('--identities')
    parser.add_argument('--run')
    parser.add_argument('--artifacts')
    parser.add_argument('--dev-directory')
    parser.add_argument('--test-directory')
    parser.add_argument('--admission')
    args = parser.parse_args()
    plan = verify_plan(read(args.plan))
    guard = ResourceGuard(plan, read(args.authorization), read(args.clock))
    guard.check(args.action)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('Successful or partial output must never be overwritten or silently retried')
    if args.action == 'prepare-data':
        if not args.cache:
            parser.error('--cache required')
        from .prepare_data import prepare
        prepare(plan, output, args.cache, guard)
        return
    entry = next((r for r in plan['models'] if r['run'] == args.run), None)
    if entry is None or not args.artifacts:
        parser.error('Bound run and artifacts required')
    from qstreams_v2_32.training import configure_numerics
    from .loader import load_model
    configure_numerics(entry['seed'], 'cuda')
    model = load_model(args.artifacts, entry, guard)
    if args.action == 'qualify':
        from qstreams_v2_32.data import TokenDataset
        from .evaluation import qualify
        if not args.dev_directory:
            parser.error('--dev-directory required')
        result = qualify(model, TokenDataset(Path(args.dev_directory), 'dev', 8192), entry, plan, guard)
    else:
        from .data import TestDataset
        from .evaluation import evaluate
        if not args.admission or not args.test_directory:
            parser.error('Test and admission paths required')
        admission = read(args.admission)
        dataset = TestDataset(args.test_directory, admission['test_manifest_sha256'], admission)
        result = evaluate(model, dataset, entry, plan, admission, guard)
    save(output, result)
    if result.get('status') == 'failed':
        raise SystemExit('T1 reproduction failed; saved and stopped')

if __name__ == '__main__':
    main()
