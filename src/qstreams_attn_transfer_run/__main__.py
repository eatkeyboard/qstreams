"""Only the plan command is usable without separately bound GPU authorization."""
from pathlib import Path
import argparse
from .identity import source_manifest
from .storage import write_json, outside_repo
from .plan import qualification_plan, storage_estimate


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('plan'); prepare.add_argument('--output', type=Path, required=True)
    for name in ('qualify', '_candidate', '_full-dev'):
        item = sub.add_parser(name)
        item.add_argument('--root', type=Path, required=True)
        item.add_argument('--authorization', type=Path, required=True)
        item.add_argument('--authorization-sha', required=True)
        item.add_argument('--binding', type=Path, required=True)
        if name == 'qualify':
            item.add_argument('--f1-acceptance', type=Path, required=True)
            item.add_argument('--f1-acceptance-sha', required=True)
        else:
            item.add_argument('--job-index', type=int, required=True)
    args = parser.parse_args()
    if args.command == 'plan':
        outside_repo(args.output.parent)
        write_json(args.output, {'plan': qualification_plan(), 'source': source_manifest(),
                   'storage': storage_estimate(), 'GPU_executed': False,
                   'resource_authorized': False}, exclusive=True)
        return
    from .qualification import run_suite, run_candidate, full_dev_cost
    root = outside_repo(args.root)
    if args.command == 'qualify':
        run_suite(root, args.authorization, args.authorization_sha, args.binding,
                  args.f1_acceptance, args.f1_acceptance_sha)
    elif args.command == '_candidate':
        run_candidate(root, args.authorization, args.authorization_sha, args.binding, args.job_index)
    else:
        full_dev_cost(root, args.authorization, args.authorization_sha, args.binding, args.job_index)


if __name__ == '__main__': main()
