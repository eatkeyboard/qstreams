from pathlib import Path
import argparse, json

def main():
    parser=argparse.ArgumentParser(description='Independent mechanism-v1 plan, guarded evaluation and CPU recomputation')
    sub=parser.add_subparsers(dest='action',required=True)
    g=sub.add_parser('plan');g.add_argument('--artifacts',type=Path,required=True);g.add_argument('--paper',type=Path,required=True);g.add_argument('--output',type=Path,required=True)
    for name in ('execute','_worker'):
        p=sub.add_parser(name)
        for key in ('plan','authorization','binding','output'):p.add_argument('--'+key,type=Path,required=True)
        p.add_argument('--phase',choices=('qualify','interventions'),required=True)
        if name=='execute':p.add_argument('--qualification-review',type=Path)
        else:p.add_argument('--index',type=int,required=True);p.add_argument('--owner',type=int,required=True)
    p=sub.add_parser('recompute');p.add_argument('--plan',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--phase',choices=('qualify','interventions'),required=True)
    a=parser.parse_args()
    if a.action=='plan':
        from .plan import generate
        result=generate(a.artifacts,a.paper,a.output)
        print(json.dumps({'models':result['model_count'],'passes':result['passes'],'quote':result['quote']},ensure_ascii=True))
    elif a.action=='recompute':
        from .recompute import review_qualification,review_results
        result=(review_qualification if a.phase=='qualify' else review_results)(a.plan,a.input,a.output)
        print(json.dumps({'status':result['status'],'pid':result['pid'],'checks':result['checks']},ensure_ascii=True))
    else:
        from .runner import execute,worker
        if a.action=='execute':execute(a.plan,a.authorization,a.binding,a.phase,a.output,a.qualification_review)
        else:worker(a.plan,a.authorization,a.binding,a.phase,a.output,a.index,a.owner)

if __name__=='__main__':main()
