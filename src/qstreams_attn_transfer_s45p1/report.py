"""Combine accepted99 scalar scores with new45, retaining distinct audit histories."""
from pathlib import Path
import html, math, statistics, zipfile
from qstreams_attn_transfer_supplement_run.storage import read_json as read,write_json as write,utc
from qstreams_attn_transfer_supplement_run.identity import file_sha
from qstreams_attn_transfer_supplement_run.catalog import run_order
from qstreams_attn_transfer_r6.config import combined_order,reference_contrasts
from qstreams_attn_transfer_r5.config import planned_contrasts
from qstreams_attn_transfer_r3.config import planned_comparisons
from qstreams_attn_transfer_r2.config import marginal_contrasts,simple_contrasts

SEEDS=(1001,2002,3003)

def summary(values):
    if len(values)!=3 or not all(math.isfinite(x) for x in values):raise RuntimeError('Three finite seed values required')
    return {'by_seed':dict(zip(map(str,SEEDS),values)),'mean':statistics.mean(values),'sample_sd':statistics.stdev(values)}

def aggregate(rows,old):
    index={(r['condition'],r['seed']):r for r in rows}
    if len(index)!=144 or set(index)!={(r['condition'],r['seed']) for r in combined_order()}:
        raise RuntimeError('Exact combined144 identity inventory required')
    conditions=list(dict.fromkeys(r['condition'] for r in combined_order()))
    cells={c:summary([index[c,s]['ce'] for s in SEEDS]) for c in conditions}
    def calc(weights):return {'weights':weights,**summary([sum(w*index[c,s]['ce'] for c,w in weights.items()) for s in SEEDS])}
    effects={'original_R1_unchanged':old['paired_contrasts']}
    for family in ('HC','MHC','GR'):
        effects['R2_'+family]={name:calc({family+'_'+m:w for m,w in weights.items()})
            for name,weights in {**marginal_contrasts(),**simple_contrasts()}.items()}
    effects['R3_whole_architecture']={x['treatment']+'-minus-'+x['reference']:calc({x['treatment']:1.,x['reference']:-1.}) for x in planned_comparisons()}
    effects['R4_readout']={'joint_main_minus_sum':calc({'JOINT_FFN_qkv_o_bottleneck_main':1.,'JOINT_FFN_qkv_o_bottleneck':-1.})}
    effects['R5_organization']={n:calc(w) for n,w in planned_contrasts().items()}
    effects['R6_standard_reference']={n:calc(w) for n,w in reference_contrasts().items()}
    return cells,effects

def make_report(o,freeze,guard):
    o=Path(o);old=read(o/'original99-report.json');rows=list(old['rows']);bindings={}
    if len(rows)!=99:raise RuntimeError('Accepted99 summaries missing')
    for row in run_order():
        name=f"{row['seed']}-{row['family']}-{row['mode']}";p=o/'scores'/name/'result.json';score=read(p)
        training=read(o/'runs'/name/'result.json');audit=read(o/'audits'/name/'result.json')
        if score['status']!='complete' or audit['status']!='passed' or score['tokens']!=8388608:raise RuntimeError('Incomplete final report input')
        rows.append({**row,'ce':score['ce'],'ppl':score['ppl'],'parameters':training['parameters'],
            'train_seconds_including_overhead':training['elapsed_seconds'],'dev_seconds':score['seconds'],
            'peak_allocated_bytes':training['peak_allocated_bytes'],'numeric_status':audit['status'],
            'score_admission':'S45-original-numerical-criteria'})
        bindings[name]={'train':file_sha(o/'runs'/name/'result.json'),'audit':file_sha(o/'audits'/name/'result.json'),
            'score':file_sha(p),'windows':score['windows_sha256'],'final':training['final_sha256']}
    cells,effects=aggregate(rows,old);out=o/'report';out.mkdir(exist_ok=False)
    disclosure={'original99':old['disclosure'],'original99_full_numerical_admission_passed':old['original_full_numerical_admission_passed'],
        'original99_statuses':old['original_statuses'],'new45':'Original D6/CE/logits/cache thresholds, no automatic SA1/CE1/EA1 inheritance.',
        'scope':'Original99 plus exploratory additions to144; not144 originally preregistered. Different readout and terminal pruning identities explicit.',
        'parameter_matching':'TC1 main variants have pruned parameter counts;1408 single baseline strictly matches unpruned/sum storage only.',
        'uncertainty':'Paired differences within seed;3 seeds, no window pseudoreplication or family pooling. Descriptive means and SD; no p values.'}
    value={'at':utc(),'scope':'48 conditions x3 seeds, unified8Mdev eager batch1; accepted99 reused without GPU rerun',
        'freeze_sha256':file_sha(o/'freeze.json'),'rows':rows,'cells':cells,'paired_contrasts':effects,'new45_bindings':bindings,
        'original99_report_sha256':file_sha(o/'original99-report.json'),'disclosure':disclosure,'budget':guard.snapshot(),'delivery_complete':False}
    write(out/'report.json',value,exclusive=True)
    lines=['# AT1 combined144 report','',value['scope'],'','## Disclosure','',str(disclosure),'',
        '| Condition | Mean dev CE | Seed SD | Actual parameters |','|---|---:|---:|---:|']
    index={r['condition']:r for r in rows}
    for c,v in cells.items():lines.append(f"| {c} | {v['mean']:.9f} | {v['sample_sd']:.9f} | {index[c]['parameters']} |")
    for family,values in effects.items():
        if family=='original_R1_unchanged':continue
        lines+=['',f'## {family}','','| Contrast | Mean delta CE | Seed SD |','|---|---:|---:|']
        for n,v in values.items():lines.append(f"| {n} | {v['mean']:+.9f} | {v['sample_sd']:.9f} |")
    lines+=['','Original R1 effects are preserved in report.json. Original numerical failures and post-hoc SA1 scoring admission remain disclosed.',
        'Independent CPU statistics,45 unique full-state backups+second SHA, figures/HTML visual QA and final acceptance remain required.']
    text='\n'.join(lines)+'\n';(out/'RESULTS.md').write_text(text,encoding='utf-8')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>AT1 combined144</title><style>body{font:16px system-ui;max-width:1280px;margin:32px auto;padding:16px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>AT1 combined144</h1><pre>'+html.escape(text)+'</pre>',encoding='utf-8')
    files=[p for p in o.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.log','.md','.html','.xml') and 'cpu-temp' not in p.parts]
    inventory={p.relative_to(o).as_posix():{'sha256':file_sha(p),'bytes':p.stat().st_size} for p in files}
    write(out/'evidence-manifest.json',inventory,exclusive=True);guard.check()
    with zipfile.ZipFile(o/'evidence.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,p.relative_to(o).as_posix())
        z.write(out/'evidence-manifest.json','report/evidence-manifest.json')
    write(o/'package.json',{'at':utc(),'sha256':file_sha(o/'evidence.zip'),'bytes':(o/'evidence.zip').stat().st_size,
        'members':len(files)+1,'weights_included':False,'delivery_complete':False},exclusive=True)
