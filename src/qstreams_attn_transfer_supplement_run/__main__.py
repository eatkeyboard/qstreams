"""Preparation and bounded qualification only; never automatically trains45."""
import argparse
from pathlib import Path
from .identity import source_manifest
from .plan import qualification_plan, storage_estimate
from .storage import outside_repo, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('plan'); p.add_argument('--output',type=Path,required=True)
    for name in ('qualify','_candidate','_full-dev'):
        p=sub.add_parser(name)
        for flag in ('root','authorization','binding'): p.add_argument('--'+flag,type=Path,required=True)
        p.add_argument('--authorization-sha',required=True)
        if name!='qualify': p.add_argument('--job-index',type=int,required=True)
    args=parser.parse_args()
    if args.action=='plan':
        root=outside_repo(args.output)
        write_json(root/'qualification-plan.json',qualification_plan(),exclusive=True)
        write_json(root/'source-manifest.json',source_manifest(),exclusive=True)
        write_json(root/'storage-estimate.json',storage_estimate(),exclusive=True)
        print('S45 plan written; resource approval absent; no CUDA launched'); return
    from .qualification import run_suite,run_candidate,full_dev_cost
    fn={'qualify':run_suite,'_candidate':run_candidate,'_full-dev':full_dev_cost}[args.action]
    arguments=[outside_repo(args.root),args.authorization,args.authorization_sha,args.binding]
    if args.action!='qualify': arguments.append(args.job_index)
    fn(*arguments)


if __name__=='__main__': main()
