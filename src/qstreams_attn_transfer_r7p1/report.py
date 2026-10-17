"""Append18 outcomes to accepted144, preserving every earlier failure and amendment."""
from pathlib import Path
import html,math,statistics,zipfile
from qstreams_attn_transfer_r7run.storage import read_json as read,write_json as write,utc
from qstreams_attn_transfer_r7run.identity import file_sha
from qstreams_attn_transfer_r7run.catalog import run_order
from qstreams_attn_transfer_r7.config import combined_order,contrasts

SEEDS=(1001,2002,3003)


def summary(values):
    if len(values)!=3 or not all(math.isfinite(x) for x in values):raise RuntimeError('Three finite seed values required')
    return {'by_seed':dict(zip(map(str,SEEDS),values)),'mean':statistics.mean(values),'sample_sd':statistics.stdev(values)}


def aggregate(rows,old):
    index={(r['condition'],r['seed']):r for r in rows}
    if len(rows)!=162 or len(index)!=162 or set(index)!={(r['condition'],r['seed']) for r in combined_order()}:
        raise RuntimeError('Exact combined162 inventory required')
    if rows[:144]!=old['rows']:raise RuntimeError('Accepted144 rows or numerical labels changed')
    cells=dict(old['cells'])
    for c in dict.fromkeys(r['condition'] for r in run_order()):
        cells[c]=summary([index[c,s]['ce'] for s in SEEDS])
    effects={'accepted144_unchanged':old['paired_contrasts'],'R7_readout':{}}
    for name,weights in contrasts().items():
        effects['R7_readout'][name]={'weights':weights,**summary([sum(w*index[c,s]['ce'] for c,w in weights.items()) for s in SEEDS])}
    return cells,effects


def make_report(o,freeze,guard):
    o=Path(o);old=read(o/'accepted144-report.json');rows=list(old['rows']);bindings={}
    if len(rows)!=144:raise RuntimeError('Accepted144 scores missing')
    for row in run_order():
        name=f"{row['seed']}-{row['family']}-{row['mode']}";p=o/'scores'/name/'result.json';score=read(p)
        training=read(o/'runs'/name/'result.json');audit=read(o/'audits'/name/'result.json')
        if score['status']!='complete' or audit['status']!='passed' or score['tokens']!=8388608:raise RuntimeError('Incomplete R7 score/audit input')
        rows.append({**row,'ce':score['ce'],'ppl':score['ppl'],'parameters':training['parameters'],
            'train_seconds_including_overhead':training['elapsed_seconds'],'dev_seconds':score['seconds'],
            'peak_allocated_bytes':training['peak_allocated_bytes'],'numeric_status':audit['status'],
            'score_admission':'R7-original-numerical-criteria'})
        bindings[name]={'train':file_sha(o/'runs'/name/'result.json'),'audit':file_sha(o/'audits'/name/'result.json'),
            'score':file_sha(p),'windows':score['windows_sha256'],'final':training['final_sha256']}
    cells,effects=aggregate(rows,old);out=o/'report';out.mkdir(exist_ok=False)
    disclosure={'accepted144':old['disclosure'],
        'new18':'Original R7 D6/CE/logits/cache thresholds; no SA1/SA2/CE1/EA1 inheritance.',
        'scope':'R7 is the last exploratory addition after observing earlier results;162 runs are not retrospectively preregistered.',
        'parameter_matching':'Main-head models physically prune terminal dead FFN/controller parameters. Sum and main storage counts differ. All last attention side outputs remain.',
        'mHC':'Original20 Sinkhorn iterations and original initializer retained, not a Sinkhorn repair.',
        'uncertainty':'3 seeds as replication units; nine readout/background contrasts within host and seed; no window pseudoreplication or host pooling. Descriptive mean and sample SD, no p values.'}
    value={'at':utc(),'scope':'54 conditions x3 seeds; unified8Mdev eager batch1; accepted144 reused by SHA without GPU rerun',
        'freeze_sha256':file_sha(o/'freeze.json'),'rows':rows,'cells':cells,'paired_contrasts':effects,'new18_bindings':bindings,
        'accepted144_report_sha256':file_sha(o/'accepted144-report.json'),'disclosure':disclosure,'budget':guard.snapshot(),'delivery_complete':False}
    write(out/'report.json',value,exclusive=True)
    lines=['# AT1 combined162 report','',value['scope'],'','## Disclosure','',str(disclosure),'',
        '| Condition | Mean dev CE | Seed SD | Actual parameters |','|---|---:|---:|---:|']
    index={r['condition']:r for r in rows}
    for c,v in cells.items():lines.append(f"| {c} | {v['mean']:.9f} | {v['sample_sd']:.9f} | {index[c]['parameters']} |")
    lines+=['','## R7 readout comparisons','','| Contrast | Mean delta CE | Seed SD |','|---|---:|---:|']
    for n,v in effects['R7_readout'].items():lines.append(f"| {n} | {v['mean']:+.9f} | {v['sample_sd']:.9f} |")
    lines+=['','All earlier comparisons, numerical failures and separate post-hoc SA1/SA2 admissions are preserved in report.json.',
        'Independent CPU statistics,18 unique complete-final backups+second SHA, figures/HTML visual QA and final acceptance remain required.']
    text='\n'.join(lines)+'\n';(out/'RESULTS.md').write_text(text,encoding='utf-8')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>AT1 combined162</title><style>body{font:16px system-ui;max-width:1280px;margin:32px auto;padding:16px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>AT1 combined162</h1><pre>'+html.escape(text)+'</pre>',encoding='utf-8')
    files=[p for p in o.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.log','.md','.html','.xml') and 'cpu-temp' not in str(p)]
    inventory={p.relative_to(o).as_posix():{'sha256':file_sha(p),'bytes':p.stat().st_size} for p in files}
    write(out/'evidence-manifest.json',inventory,exclusive=True);guard.check()
    with zipfile.ZipFile(o/'evidence.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,p.relative_to(o).as_posix())
        z.write(out/'evidence-manifest.json','report/evidence-manifest.json')
    write(o/'package.json',{'at':utc(),'sha256':file_sha(o/'evidence.zip'),'bytes':(o/'evidence.zip').stat().st_size,
        'members':len(files)+1,'weights_included':False,'delivery_complete':False},exclusive=True)
