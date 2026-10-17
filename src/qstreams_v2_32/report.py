"""Preregistered paired analysis; complete data arrays remain independently reviewable."""
import csv,html,json,math,statistics
from pathlib import Path
import numpy as np
from scipy.stats import t
from .artifacts import read_json,atomic_json,file_hash,utc
from .config import CONDITIONS,BY_KEY,SEEDS,formal_order
from .workflow import require_evaluation_admission,formal_directory

def paired(values):
    x=np.asarray(values,dtype=np.float64)
    if x.shape!=(3,) or not np.isfinite(x).all():raise ValueError('Three finite training-seed differences required')
    mean=float(x.mean());se=float(x.std(ddof=1)/math.sqrt(3))
    p=float(t.sf(mean/se,2)) if se else 0. if mean>0 else 1.
    half=float(t.ppf(.975,2))*se
    return {'differences':x.tolist(),'mean':mean,'ci95':[mean-half,mean+half],'one_sided_p':p,
            'all_positive':bool((x>0).all())}

def holm(rows):
    order=sorted(range(len(rows)),key=lambda i:rows[i]['one_sided_p']);previous=0.
    for rank,i in enumerate(order):
        adjusted=max(previous,min(1.,(len(rows)-rank)*rows[i]['one_sided_p']));previous=adjusted
        rows[i]['holm_p']=adjusted
        rows[i]['confirmed_practical_gain']=rows[i]['all_positive'] and rows[i]['mean']>=.005 and adjusted<=.05
    return rows

def analyze(root):
    require_evaluation_admission(root)
    if read_json(root/'evaluation-complete.json')['status']!='complete':raise RuntimeError('Uniform final evaluation incomplete')
    rows=[];lookup={};costs=[]
    for item in formal_order():
        key,seed=item['condition'],item['seed'];c=BY_KEY[key];d=formal_directory(root,item)
        audit=read_json(d/'audit.json');training=read_json(d/'result.json');freeze=read_json(root/'freeze.json')['conditions'][key]
        for split in ('dev','holdout'):
            receipt=read_json(root/'evaluation'/f'{seed}-{key}-{split}.json')
            array=root/'evaluation'/f'{seed}-{key}-{split}.npz'
            if file_hash(array)!=receipt['arrays_sha256']:raise RuntimeError('CE array checksum mismatch')
            with np.load(array) as z:
                ce=z['sample_ce'];ids=z['window_ids']
                if len(ce)!=8192 or not np.array_equal(ids,np.arange(8192)) or abs(float(ce.mean())-receipt['ce'])>1e-10:
                    raise RuntimeError('CE arrays disagree with scoring receipt')
            row={'condition':key,'label':c.label,'layers':c.layers,'variant':c.variant,'seed':seed,'split':split,
                 'ce':receipt['ce'],'numerical_status':audit['numerical_status'],
                 'numerical_failures':';'.join(audit['numerical_failures'])}
            rows.append(row);lookup[key,seed,split]=row['ce']
        costs.append({'condition':key,'label':c.label,'seed':seed,'parameters':c.model_config().parameters(c.variant),
                'theoretical_train_ops':c.model_config().train_ops(c.variant)*training['tokens'],
                'training_seconds_including_overhead':training['elapsed_seconds'],
                'tokens_per_second_including_overhead':training['tokens']/training['elapsed_seconds'],
                'peak_allocated_bytes':training['peak_allocated_bytes'],'tokens':training['tokens'],
                'runtime':freeze['runtime']})
    primary=holm([{**paired([lookup[base,s,'holdout']-lookup['L32_F_B_bal',s,'holdout'] for s in SEEDS]),
                    'baseline':base,'candidate':'L32_F_B_bal','split':'holdout'} for base in ('L32_B_FULL','L32_F_I_bal')])
    comparisons=[]
    for layers in (32,16):
        keys=[c.key for c in CONDITIONS if c.layers==layers]
        for i,a in enumerate(keys):
            for b in keys[i+1:]:
                comparisons.append({'baseline':a,'candidate':b,**paired([lookup[a,s,'holdout']-lookup[b,s,'holdout'] for s in SEEDS]),
                                    'status':'secondary_descriptive_no_confirmatory_selection'})
    interaction=[(lookup['L32_F_I_bal',s,'holdout']-lookup['L32_F_B_bal',s,'holdout'])-
                 (lookup['L16_F_I_bal',s,'holdout']-lookup['L16_F_B_bal',s,'holdout']) for s in SEEDS]
    return {'at':utc(),'rows':rows,'primary':primary,'secondary':comparisons,'depth_broadcast_interaction':paired(interaction),
            'costs':costs,'primary_endpoint':'new holdout; dev is descriptive','independent_unit':'training seed',
            'numerical_scope':'13 full7 final seed1001; 26 basic3; complete is not full numerical qualification'}

def write_table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def plot(root,report,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names={'B':'Standard','B_FULL':'Wider FFN','F_B_bal':'Broadcast','F_I_bal':'Independent',
           'F_G_bal':'Gated broadcast','HC':'HC','MHC':'mHC','GR':'GR','MUDD':'MUDDFormer','F_B_merge':'Merged read'}
    figures=[]
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/f'{name}.png',dpi=150);plt.close(fig);figures.append(name+'.png')
    for layers in (32,16):
        cs=[c for c in CONDITIONS if c.layers==layers];fig,ax=plt.subplots(figsize=(10,5))
        for j,s in enumerate(SEEDS):
            ys=[next(r['ce'] for r in report['rows'] if r['condition']==c.key and r['seed']==s and r['split']=='holdout') for c in cs]
            ax.plot(range(len(cs)),ys,'o-',label=f'Seed {s}',alpha=.8)
        ax.set_xticks(range(len(cs)),[names[c.variant] for c in cs],rotation=25,ha='right')
        ax.set_ylabel('New holdout CE (nat/token; lower is better)');ax.set_title(f'{layers}-layer fixed matrix');ax.legend()
        save(fig,f'holdout-{layers}')
        fig,ax=plt.subplots(figsize=(10,5))
        for c in cs:
            lines=[]
            for s in SEEDS:
                p=root/'formal'/f'{s}-{c.key}'/'dev.jsonl'
                entries=[json.loads(v) for v in p.read_text().splitlines()]
                lines.append([e['ce'] for e in entries])
            ax.plot([e['step']*32768/1e9 for e in entries],np.mean(lines,axis=0),label=names[c.variant])
        ax.set_xlabel('Training targets (billions)');ax.set_ylabel('Fixed dev-prefix CE');ax.legend(ncol=2,fontsize=8)
        save(fig,f'learning-{layers}')
    fig,ax=plt.subplots(figsize=(8,4));p=report['primary']
    for i,row in enumerate(p):
        ax.scatter(row['differences'],[i]*3,label=f'Comparison {i+1}')
        ax.errorbar([row['mean']],[i],xerr=[[row['mean']-row['ci95'][0]],[row['ci95'][1]-row['mean']]],fmt='s',color='black',capsize=5)
    ax.axvline(0,color='gray');ax.axvline(.005,color='gray',linestyle=':');ax.set_yticks([0,1],['vs wider FFN','vs independent'])
    ax.set_xlabel('Baseline CE - broadcast CE; mean and 95% t interval');save(fig,'primary-pairs')
    fig,ax=plt.subplots(figsize=(10,5))
    for c in CONDITIONS:
        costs=[r for r in report['costs'] if r['condition']==c.key]
        ce=np.mean([r['ce'] for r in report['rows'] if r['condition']==c.key and r['split']=='holdout'])
        seconds=np.mean([r['training_seconds_including_overhead'] for r in costs])
        ax.scatter(seconds/3600,ce);ax.annotate(f'{c.layers}L {names[c.variant]}',(seconds/3600,ce),fontsize=7)
    ax.set_xlabel('Training hours/run, including periodic overhead');ax.set_ylabel('Holdout CE');save(fig,'quality-cost')
    fig,ax=plt.subplots(figsize=(11,6));matrix=[]
    for c in CONDITIONS:
        matrix.append([{'passed':0,'passed_measured':1,'failed':2}[next(r['numerical_status'] for r in report['rows'] if r['condition']==c.key and r['seed']==s)] for s in SEEDS])
    im=ax.imshow(matrix,vmin=0,vmax=2,cmap=matplotlib.colors.ListedColormap(['#41956a','#e4bf51','#bd655c']),aspect='auto')
    ax.set_yticks(range(13),[f'{c.layers}L {names[c.variant]}' for c in CONDITIONS]);ax.set_xticks(range(3),SEEDS)
    ax.set_title('0 full passed; 1 passed measured/basic only; 2 finite numerical failure')
    for i,row in enumerate(matrix):
        for j,value in enumerate(row):ax.text(j,i,str(value),ha='center',va='center')
    save(fig,'numerical-status')
    for c in CONDITIONS:
        if c.variant!='F_G_bal':continue
        fig,axes=plt.subplots(1,3,figsize=(14,4))
        for s in SEEDS:
            row=read_json(root/'diagnostics'/f'gates-{s}.json')
            values=np.asarray(row['constant_gates'])
            for r,ax in enumerate(axes):ax.plot(np.arange(1,len(values)+1),values[:,r],label=f'Seed {s}');ax.set_title(['Q','K','V'][r]);ax.set_ylim(0,2)
        axes[0].set_ylabel('Fitted mean broadcast gate');axes[-1].legend();save(fig,'gate-depth')
    return figures

def report(root):
    root=Path(root);value=analyze(root);folder=root/'report';folder.mkdir(parents=True,exist_ok=True)
    atomic_json(folder/'statistics.json',value);write_table(folder/'per-seed-ce.csv',value['rows'])
    write_table(folder/'costs.csv',value['costs']);figures=plot(root,value,folder)
    lines=['# Qstreams v2：深层广播与角色机制对照','',
           '固定 13 个规模×结构配置、三个新训练种子、每次 999,981,056 targets。主要终点为新 holdout；开发集只作描述性对照。',
           '','## 两个预注册主要比较','']
    for r in value['primary']:
        label=BY_KEY[r['baseline']].label;verdict='满足本轮确认条件' if r['confirmed_practical_gain'] else '未满足本轮确认条件'
        lines.append(f"- 广播相对{label}：差值 {r['differences']}，平均 {r['mean']:.6f}，95% 区间 {r['ci95']}，Holm p={r['holm_p']:.6g}；{verdict}。")
    lines+=['','## 全部条件','', '| 条件 | seed1001 | seed2002 | seed3003 | 平均新 holdout CE |','|---|---:|---:|---:|---:|']
    for c in CONDITIONS:
        scores=[next(r['ce'] for r in value['rows'] if r['condition']==c.key and r['seed']==s and r['split']=='holdout') for s in SEEDS]
        lines.append('| '+c.label+' | '+' | '.join(f'{x:.6f}' for x in scores+[sum(scores)/3])+' |')
    lines+=['','## 范围与限制','',
            'HC、mHC、GR、MUDDFormer 是统一稠密主干上的公式适配，初始化、尾部读取和控制器成本均按协议披露。方案比较不能单独证明角色绑定的因果作用。',
            '最终数值覆盖是 13 份完整七组件、26 份基础三组件；未运行项为 not_run。有限数值失败随逐种子结果保留，统计改善不等于通过更高精度资格。',
            '门控替换仅检验训练后的动态变化是否有用，不能推断只训练静态系数与从头训练动态门等价。旧 Qread、Qroles、S7 和 D1 不合并进本轮统计。',
            '','## English title and abstract','',
            '**Broadcasting Feed-Forward Updates Across Role-Specific Residual Streams: A Controlled Depth Study**','',
            'We study role-specific residual streams in dense causal Transformers using a preregistered matrix of 13 depth–architecture configurations, three training seeds, and one billion targets per run. The primary comparisons test balanced feed-forward broadcast against a resource-matched single stream and independent per-stream updates. Gated broadcast, merged reads, and formula-adapted HC, mHC, Gated Residuals, and MUDDFormer provide secondary comparisons. All numerical deviations and unmeasured precision components are disclosed separately from statistical outcomes. The results apply to this model, data, and training recipe.',
            '', 'Outline: Introduction; Role-specific residual computation; Related residual/depth mixing methods; Preregistered protocol; Primary results; Gate and depth diagnostics; Numerical and resource limitations.','',
            '图表清单：'+', '.join(figures)]
    text='\n'.join(lines)+'\n';(folder/'RESULTS.md').write_text(text,encoding='utf-8')
    body='<pre style="white-space:pre-wrap">'+html.escape(text)+'</pre>'+''.join(f'<figure><img width="100%" src="{name}"/><figcaption>{name}</figcaption></figure>' for name in figures)
    (folder/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Qstreams v2</title><main style="max-width:1100px;margin:auto;font:16px/1.7 sans-serif">'+body+'</main>',encoding='utf-8')
    atomic_json(folder/'visual-review.json',{'status':'not_run','required_files':figures+['index.html']})
    return {'status':'report_generated','visual_review':'not_run','figures':figures,'report':str(folder/'RESULTS.md')}

def independent_verify(root):
    """Separate CPU process uses Python fsum/stdev and raw CE arrays, not analyze()."""
    root=Path(root);v=read_json(root/'report/statistics.json');checks=0
    means={};elements=0
    for row in v['rows']:
        path=root/'evaluation'/f"{row['seed']}-{row['condition']}-{row['split']}.npz"
        with np.load(path) as z:values=[float(x) for x in z['sample_ce']]
        if len(values)!=8192 or not all(math.isfinite(x) for x in values):raise RuntimeError('Independent CE array shape/finite check failed')
        expected=math.fsum(values)/len(values)
        if abs(expected-row['ce'])>1e-10:raise RuntimeError('Independent array mean mismatch')
        means[row['condition'],row['seed'],row['split']]=expected;checks+=3;elements+=len(values)
    for row in v['primary']+v['secondary']:
        values=[means[row['baseline'],s,'holdout']-means[row['candidate'],s,'holdout'] for s in SEEDS]
        average=statistics.mean(values);se=statistics.stdev(values)/math.sqrt(3)
        expected_p=float(t.sf(average/se,2)) if se else 0. if average>0 else 1.
        if max(abs(a-b) for a,b in zip(values,row['differences']))>1e-10 or abs(average-row['mean'])>1e-10 or abs(expected_p-row['one_sided_p'])>1e-8:
            raise RuntimeError('Independent paired statistics mismatch')
        half=float(t.ppf(.975,2))*se
        if max(abs(a-b) for a,b in zip([average-half,average+half],row['ci95']))>1e-10:raise RuntimeError('Independent t interval mismatch')
        checks+=6
    previous=0.
    for rank,row in enumerate(sorted(v['primary'],key=lambda r:r['one_sided_p'])):
        p=max(previous,min(1.,(2-rank)*row['one_sided_p']));previous=p
        confirmed=min(row['differences'])>0 and row['mean']>=.005 and p<=.05
        if abs(p-row['holm_p'])>1e-10 or confirmed!=row['confirmed_practical_gain']:
            raise RuntimeError('Independent Holm/practical-gain decision mismatch')
        checks+=2
    for row in v['costs']:
        raw=read_json(root/'formal'/f"{row['seed']}-{row['condition']}"/'result.json')
        if row['tokens']!=raw['tokens'] or row['training_seconds_including_overhead']!=raw['elapsed_seconds']:
            raise RuntimeError('Independent cost input mismatch')
        if abs(row['tokens_per_second_including_overhead']-raw['tokens']/raw['elapsed_seconds'])>1e-8:raise RuntimeError('Cost division mismatch')
        checks+=3
    result={'status':'passed','checks':checks,'ce_values_verified':elements,'at':utc(),'process_id':__import__('os').getpid(),'statistics_sha256':file_hash(root/'report/statistics.json')}
    atomic_json(root/'report/independent-verification.json',result);return result
