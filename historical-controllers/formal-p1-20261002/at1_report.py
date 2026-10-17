"""Fixed99 seed-level summaries and all predeclared contrasts; no model/token reads."""
from pathlib import Path
import html, math, statistics, zipfile
from qstreams_attn_transfer.config import FAMILIES, MODES, SEEDS, run_order
from qstreams_attn_transfer.factorial import factorial_contrasts
from qstreams_attn_transfer_run.storage import read_json as read,write_json as write,utc
from qstreams_attn_transfer_run.identity import file_sha

def summarize(values):
    if len(values)!=3 or not all(math.isfinite(x) for x in values):raise RuntimeError('Three finite seed values required')
    return {'by_seed':dict(zip(map(str,SEEDS),values)),'mean':statistics.mean(values),'sample_sd':statistics.stdev(values),'min':min(values),'max':max(values)}

def contrasts(protocol):
    out={f'factorial:{k}':v for k,v in factorial_contrasts().items()}
    ev=protocol['evaluation']
    for name in ('primary_paired_deltas','secondary_paired_deltas','lora_paired_deltas','ffn_lora_paired_deltas'):
        for label in ev[name]:
            on,off=label.split('-');out[label]={on:1.,off:-1.}
    out['full_output_read_interaction']={'qkv_o':1.,'qkv':-1.,'o':-1.,'base':1.}
    out['attention_lora_read_interaction']={'qkv_lora':1.,'qkv':-1.,'o_lora':-1.,'base':1.}
    out['ffn_lora_read_interaction_given_attention_lora']={'qkv_ffn_lora':1.,'qkv_lora':-1.,'o_ffn_lora':-1.,'o_lora':1.}
    return out

def aggregate(rows,weights):
    index={(r['family'],r['mode'],r['seed']):r for r in rows}
    if len(index)!=99 or set(index)!={(f,m,s) for f in FAMILIES for m in MODES for s in SEEDS}:raise RuntimeError('Complete99 unique score matrix required')
    cells={f:{m:summarize([index[f,m,s]['ce'] for s in SEEDS]) for m in MODES} for f in FAMILIES}
    effects={f:{label:{'weights':w,**summarize([sum(v*index[f,m,s]['ce'] for m,v in w.items()) for s in SEEDS])} for label,w in weights.items()} for f in FAMILIES}
    return cells,effects

def make_report(o,freeze,guard):
    o=Path(o);rows=[];bindings={}
    for row in run_order():
        name=f"{row['seed']}-{row['family']}-{row['mode']}";p=o/'scores'/name/'result.json';score=read(p)
        training=read(o/'runs'/name/'result.json');audit=read(o/'audits'/name/'result.json')
        if score['status']!='complete' or audit['status']!='passed' or score['tokens']!=8388608:raise RuntimeError('Incomplete final report input')
        rows.append({**row,'ce':score['ce'],'ppl':score['ppl'],'parameters':training['parameters'],
                     'train_seconds_including_overhead':training['elapsed_seconds'],'dev_seconds':score['seconds'],
                     'peak_allocated_bytes':training['peak_allocated_bytes'],'numeric_status':audit['status']})
        bindings[name]={'train':file_sha(o/'runs'/name/'result.json'),'audit':file_sha(o/'audits'/name/'result.json'),'score':file_sha(p),'windows':score['windows_sha256'],'final':training['final_sha256']}
    weights=contrasts(read(Path(freeze['protocol_path'])));cells,effects=aggregate(rows,weights)
    out=o/'report';out.mkdir(exist_ok=False)
    result={'at':utc(),'scope':'33 conditions x3 seeds, complete8Mdev, eager batch1; seed is replication unit',
        'freeze_sha256':file_sha(o/'freeze.json'),'rows':rows,'cells':cells,'paired_contrasts':effects,'bindings':bindings,
        'uncertainty':'Sample SD of three seed means/differences; no window pseudoreplication or pooled-family effect',
        'MX1_resource_amendment':'Original26/28GiB failure retained, authorized28/30GiB; no numerical amendment inherited',
        'budget':guard.snapshot(),'delivery_complete':False}
    write(out/'report.json',result,exclusive=True)
    lines=['# AT1 99-run report','',result['scope'],'','Mean ± sample SD across3 seeds. CE lower is better. All contrast signs are on-minus-off.','']
    for family in FAMILIES:
        lines += [f'## {family}','','| Mode | Dev CE mean | Seed SD | Seeds1001/2002/3003 |','|---|---:|---:|---|']
        for mode,v in cells[family].items():lines.append(f"| {mode} | {v['mean']:.9f} | {v['sample_sd']:.9f} | "+' / '.join(f'{x:.9f}' for x in v['by_seed'].values())+' |')
        lines += ['','| Contrast | Mean delta CE | Seed SD | Seed deltas |','|---|---:|---:|---|']
        for label,v in effects[family].items():lines.append(f"| {label} | {v['mean']:+.9f} | {v['sample_sd']:.9f} | "+' / '.join(f'{x:+.9f}' for x in v['by_seed'].values())+' |')
        lines += ['']
    lines += ['## Qualification and delivery boundary','','Uniform MX1 memory resource amendment only; original failure is retained. This report does not claim unmodified26GiB qualification passed or broad generality from3 seeds.','', 'Independent CPU arithmetic, unique99final backup and second SHA, figures/HTML visual verification and final acceptance remain required.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>AT1 results</title><style>body{font:16px system-ui;max-width:1280px;margin:32px auto;padding:16px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>AT1 results</h1><pre>'+html.escape('\n'.join(lines))+'</pre>',encoding='utf-8')
    files=[p for p in o.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.log','.md','.html','.xml') and 'cpu-temp' not in p.parts]
    # No pt/checkpoint/token bodies. This one package is a future unique capture source.
    manifest={p.relative_to(o).as_posix():{'sha256':file_sha(p),'bytes':p.stat().st_size} for p in files}
    write(out/'evidence-manifest.json',manifest,exclusive=True)
    guard.check()
    with zipfile.ZipFile(o/'evidence.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,p.relative_to(o).as_posix())
        z.write(out/'evidence-manifest.json','report/evidence-manifest.json')
    write(o/'package.json',{'at':utc(),'sha256':file_sha(o/'evidence.zip'),'bytes':(o/'evidence.zip').stat().st_size,'members':len(files)+1,'weights_included':False,'delivery_complete':False},exclusive=True)
