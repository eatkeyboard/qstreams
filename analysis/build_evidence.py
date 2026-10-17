"""CPU-only paper v3 derivation from accepted, hash-bound scalar records."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, shutil, statistics as st
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import mechanism_figures as mechanism
from training_evidence import finish, escape

SEEDS = [1001, 2002, 3003]
HOSTS = ['HC', 'MHC', 'GR']
COLORS = ['#236a8b', '#c35b38', '#55824a']
T1 = Path('test-t1-execution-20261013/closing-20261014')
SD1 = Path('signed-ffn-sd1-lf1-execution-20261013/closing-20261013')
T1_SHA = '23d04ef2a10905fb35953871f05ca4819ce7adae5c318ac61fade5fb8085f815'
SD1_SHA = 'ef39a640c3325ca1718ac62ce6b22af4a5a351a58cf08bb71f9df984fdd30b65'
V2_SHA = '56836ea43c0959cf48f9d3e7b0c668f62aa0cd02c6fd7a71098e632b115082ad'
BACKGROUND = [('JOINT_FFN','sum'),('JOINT_FFN','main'),('INDEPENDENT_FFN','sum'),('INDEPENDENT_FFN','main')]
BG_LABELS = ['Joint / sum','Joint / main','Independent / sum','Independent / main']

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v): Path(p).write_text(json.dumps(v,ensure_ascii=True,indent=2),encoding='utf-8')
def summary(v): return dict(values=list(v),mean=st.mean(v),sample_sd=st.stdev(v))
def prefix(f): return 'accepted144_unchanged/original_R1_unchanged/'+f+'/'

def derive(root, out):
    if (out.parent/'FREEZE.json').exists(): raise ValueError('Frozen output')
    out.mkdir(parents=True,exist_ok=True)
    oldroot=root/'paper-v2-20261013'
    assert sha(oldroot/'FREEZE.json')==V2_SHA
    for rel,h in read(oldroot/'FREEZE.json')['files'].items():
        assert sha(oldroot/rel)==h, ('v2 changed',rel)
    old=read(oldroot/'generated/paper-data.json')
    inputs=list(old['inputs'])
    for x in inputs: assert sha(x['path'])==x['sha256'],x['path']
    def bind(p):
        inputs.append(dict(path=str(p.resolve()),sha256=sha(p)))
        return read(p)
    bind(oldroot/'FREEZE.json');bind(oldroot/'generated/paper-data.json')
    archive=bind(root/'expansion-126-20261004/references/manifest.json')
    for item in archive['files']:
        p=Path(item['local_path']);assert sha(p)==item['sha256'],p
        inputs.append(dict(path=str(p.resolve()),sha256=item['sha256']))
    def accepted(folder,h,analysis_path,review_path):
        base=root/folder
        assert sha(base/'ACCEPTANCE.json')==h
        acc=bind(base/'ACCEPTANCE.json')
        assert acc['delivery_complete'] and acc['status']=='accepted'
        for rel in ['terminal-independent-review.json',review_path]:
            assert sha(base/rel)==acc['files'][rel]
            rev=bind(base/rel)
            assert rev['status']=='passed'
        assert sha(base/analysis_path)==rev['analysis_sha256']
        return bind(base/analysis_path)
    test=accepted(T1,T1_SHA,'report/analysis.json','report-independent-review.json')
    sd=accepted(SD1,SD1_SHA,'analysis/analysis.json','analysis/independent-review.json')
    train={(x['family'],x['mode'],x['seed']):x for x in old['training']['rows']}
    runs=[]
    for x in test['runs']:
        t=train[(x['family'],x['mode'],x['seed'])]
        assert x['dev_ce']==t['ce'] and x['parameters']==t['parameters']
        assert x['original_numeric_status']==t['numeric_status']
        runs.append(dict(x,train_seconds_including_overhead=t['train_seconds_including_overhead']))
    assert len(runs)==162 and len(test['cells'])==54 and len(test['contrasts'])==279
    # Recompute all saved contrasts, preserving their original names and directions.
    lookup={(x['condition'],x['seed']):x for x in runs}
    contrasts={}
    for name,c in test['contrasts'].items():
        vals={split:[sum(w*lookup[(cond,s)][split+'_ce'] for cond,w in c['weights'].items()) for s in SEEDS] for split in ['dev','test']}
        contrasts[name]=dict(weights=c['weights'],dev=summary(vals['dev']),test=summary(vals['test']),
            test_minus_dev=summary([a-b for a,b in zip(vals['test'],vals['dev'])]))
        for split in ['dev','test','test_minus_dev']:
            assert abs(contrasts[name][split]['mean']-c[split]['mean'])<1e-12
    cells=[]
    for condition,c in test['cells'].items():
        rr=[lookup[(condition,s)] for s in SEEDS]
        cells.append(dict(condition=condition,family=c['family'],mode=c['mode'],parameters=c['parameters'],
            dev=summary([r['dev_ce'] for r in rr]),test=summary([r['test_ce'] for r in rr]),
            train_hours=summary([r['train_seconds_including_overhead']/3600 for r in rr]),
            test_seconds=summary([r['test_seconds'] for r in rr]),numeric_passed=sum(r['original_numeric_status']=='passed' for r in rr)))
    # New SD1 summaries: average separate single-layer interventions within seed first.
    destination=[]; depth=[]; dose=[]
    for family,readout in BACKGROUND:
        for slot in range(4):
            vals=[]
            for seed in SEEDS:
                rr=[r for r in sd['responses'] if (r['family'],r['readout'],r['seed'],r['gain'],r['target'])==(family,readout,seed,0.,str(slot)) and r['layer']<=15]
                assert len(rr)==15
                vals.append(st.mean(r['delta'] for r in rr))
            destination.append(dict(family=family,readout=readout,slot=slot,**summary(vals)))
        for layer in range(1,17):
            for slot in range(4):
                rr=[r for r in sd['responses'] if (r['family'],r['readout'],r['layer'],r['gain'],r['target'])==(family,readout,layer,0.,str(slot))]
                if not rr: continue
                rr=sorted(rr,key=lambda r:r['seed']);assert len(rr)==3
                depth.append(dict(family=family,readout=readout,layer=layer,slot=slot,**summary([r['delta'] for r in rr])))
        for gain in [0.,.5,.9,1.,1.1,1.5,2.]:
            vals=[]
            for seed in SEEDS:
                rr=[r for r in sd['responses'] if (r['family'],r['readout'],r['seed'],r['gain'],r['target'])==(family,readout,seed,gain,'all') and r['layer']<=15]
                if gain==1.: vals.append(0.);continue
                assert len(rr)==15
                vals.append(st.mean(r['delta'] for r in rr))
            dose.append(dict(family=family,readout=readout,gain=gain,**summary(vals)))
    large=[r for r in sd['response_groups'] if r['gain'] in [0.,.5,1.5,2.]]
    neg=[r for r in sd['response_groups'] if r['delta']['mean']<0]
    census=dict(large_groups=len(large),large_positive=sum(r['delta']['mean']>0 for r in large),
        negative_mean_groups=len(neg),negative_all_seed_groups=sum(all(v<0 for v in r['delta']['by_seed'].values()) for r in neg),
        positive_signs=sum(r['S_three_seeds_positive'] for r in sd['census']),
        negative_signs=sum(r['S_three_seeds_negative'] for r in sd['census']),
        mixed_signs=sum(r['S_mixed_or_zero'] for r in sd['census']))
    assert census==dict(large_groups=1248,large_positive=1248,negative_mean_groups=60,negative_all_seed_groups=13,positive_signs=34,negative_signs=51,mixed_signs=165)
    d=dict(schema='qstreams-paper-v3',creator_pid=os.getpid(),seed_order=SEEDS,runs=runs,cells=cells,
        contrasts=contrasts,test_metrics=test['metrics'],key_comparisons=test['key_comparisons'],readout_comparisons=test['readout_comparisons'],
        training=old['training'],mechanism_rows=old['mechanism_rows'],mechanism_groups=old['mechanism_groups'],
        rms_minus_raw=old['rms_minus_raw'],geometry=old['geometry'],counts=old['counts'],
        sd1=sd,sd1_destination=destination,sd1_depth=depth,sd1_dose=dose,sd1_census=census,
        populations=dict(architecture='T1: 8192 x 1024 new test targets per model; development separate',
            read_write='dev windows 16-271, 256 x 1024, frozen weights',sd1='dev windows 16-47, 32 x 1024, frozen weights',
            cost='original training wall time includes validation/save/diagnostics; test score time separate'),
        inputs=inputs,raw_activations_recomputed=False)
    write(out/'paper-data.json',d)
    write(out/'all-279-contrasts.json',contrasts)
    write(out/'sd1-complete-scan.json',sd)
    write(out/'literature-provenance.json',read(Path(__file__).with_name('literature.json')))
    write(out/'figure-data.json', {k:d[k] for k in ['cells','contrasts','mechanism_groups','rms_minus_raw','geometry','sd1_destination','sd1_depth','sd1_dose','sd1_census','populations']})
    with (out/'all-162-models.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(runs[0]));w.writeheader();w.writerows(runs)
    with (out/'all-279-contrasts.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['name','seed','dev_delta','test_delta','test_minus_dev','weights_json'])
        for name,c in contrasts.items():
            for i,s in enumerate(SEEDS):w.writerow([name,s,c['dev']['values'][i],c['test']['values'][i],c['test_minus_dev']['values'][i],json.dumps(c['weights'],sort_keys=True)])
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
    architecture(out);paired(d,out);readout_figure(d,out);cost(d,out);sd1_figure(d,out)
    mechanism.effect_figures(d,out);mechanism.supplemental(d,out)
    tables(d,out)
    # Already reviewed SD1 supplements retain the accepted figures and scalar provenance.
    for name in ['native-directions','native-directions-seeds','dose-response','layer-ablation','joint-nonlinearity','native-geometry']:
        for ext in ['pdf','png']:
            p=root/SD1/'report/figures'/f'{name}.{ext}'
            assert p.is_file(),p
            inputs.append(dict(path=str(p.resolve()),sha256=sha(p)))
            shutil.copyfile(p,out/f'sd1-{name}.{ext}')
    write(out/'paper-data.json',d)
    print(json.dumps(dict(status='built',pid=os.getpid(),models=len(runs),contrasts=len(contrasts),sd1_conditions=len(sd['responses']))))
    return d

def architecture(out):
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(10,5.2));ax.set(xlim=(0,10),ylim=(0,5.2));ax.axis('off')
    def box(x,y,t,w=2.05,fc='#edf3f6'):
        ax.add_patch(FancyBboxPatch((x-w/2,y-.34),w,.68,boxstyle='round,pad=.06',ec='#526b7c',fc=fc))
        ax.text(x,y,t,ha='center',va='center',fontsize=9)
    def arr(x,y,xx,yy):ax.annotate('',xy=(xx,yy),xytext=(x,y),arrowprops=dict(arrowstyle='->',lw=1.1,color='#526b7c'))
    ax.text(.15,4.95,'A   Retrieve from history: sources are retained; each new read selects a view',weight='bold',fontsize=10.5)
    box(1.3,4.3,'Historical states\nselected anchors / bank')
    box(4.5,4.3,'Role-sensitive retrieval\nV; QK / V; Q / K / V / R',2.8)
    box(8.3,4.3,'Current computation\nthen append / retain',2.5)
    arr(2.38,4.3,3.04,4.3);arr(5.96,4.3,6.98,4.3)
    ax.text(5,3.7,'SATFormer: first V   |   Depth Attention: anchored K / mixed V   |   MUDD: Q / K / V / R',ha='center',fontsize=8.7)
    ax.text(.15,3.15,'B   Maintain working states: four residual streams are updated through depth',weight='bold',fontsize=10.5)
    box(1.3,2.5,'Persistent H\nh₀, h₁, h₂, h₃')
    box(4.5,2.5,'Explicit role connections\nN(h₁) → Q; N(h₂) → K; N(h₃) → V',3.45)
    box(8.35,2.5,'Attention → output writes\nshared / LoRA / full',2.5)
    arr(2.38,2.5,2.71,2.5);arr(6.28,2.5,7.04,2.5)
    box(4.5,1.3,'Host mixing + post-scaled writes\nH⁺ = C(H)H + p(H) ⊙ U',3.65,fc='#f5eee5')
    arr(8.35,2.1,8.35,1.3);arr(8.35,1.3,6.4,1.3)
    ax.plot([1.3,1.3,2.6],[2.1,1.3,1.3],color='#526b7c');arr(2.4,1.3,2.6,1.3)
    ax.text(8.0,.53,'FFN read / transform / write\nthen the next layer',ha='center',fontsize=9)
    arr(6.4,1.12,7.7,.94)
    ax.text(2.65,.5,'Final readout: sum or main (h₀)\nA separately tested prediction interface',ha='center',fontsize=9)
    ax.text(5,.06,'Roles specify access. Host mixing and learned writes can move information between destinations.',ha='center',fontsize=9)
    finish(fig,out,'architecture')

def paired(d,out):
    keys=['qkv-merged','qkv_o-qkv','qkv_lora-qkv_o']
    titles=['Split − merged\nmatched parameters','Full − shared output\n+3.146M parameters','LoRA − full output\n−2.753M parameters']
    fig,axs=plt.subplots(1,3,figsize=(10,3.1))
    for ax,key,title in zip(axs,keys,titles):
        ax.axhline(0,color='.6',lw=.8)
        for i,fam in enumerate(HOSTS):
            c=d['contrasts'][prefix(fam)+key]
            for j,split in enumerate(['dev','test']):
                x=i+(j-.5)*.26;color='#a8b0b5' if split=='dev' else COLORS[i]
                ax.scatter(x+np.array([-.038,0,.038]),c[split]['values'],color=color,s=21 if split=='test' else 12,marker='o' if split=='test' else 'x')
                ax.errorbar(x,c[split]['mean'],yerr=c[split]['sample_sd'],fmt='_',color=color,capsize=3,lw=1.1)
        ax.set(xticks=range(3),xticklabels=['HC','mHC','GR'],title=title);ax.grid(axis='y',alpha=.15)
    axs[0].set_ylabel('Paired CE difference (nats)')
    fig.text(.5,.01,'Colored circles: independent test     Gray crosses: development     Bars: three-seed mean ± sample SD',ha='center',fontsize=8.5)
    fig.tight_layout(rect=(0,.065,1,1));finish(fig,out,'paired_effects')

def readout_figure(d,out):
    fig,ax=plt.subplots(figsize=(10,3.3));ax.axhline(0,color='.6',lw=.8)
    comps=d['readout_comparisons']
    for i,(label,name) in enumerate(comps):
        for j,split in enumerate(['dev','test']):
            c=d['contrasts'][name][split];x=i+(j-.5)*.24;color='#a8b0b5' if j==0 else '#236a8b'
            ax.scatter(x+np.array([-.035,0,.035]),c['values'],color=color,s=18,marker='x' if j==0 else 'o')
            ax.errorbar(x,c['mean'],yerr=c['sample_sd'],fmt='_',color=color,capsize=3)
    ax.set(xticks=range(len(comps)),xticklabels=[x[0].replace('MHC','mHC').replace(' ','\n',1) for x in comps],ylabel='Main − sum CE (nats)')
    ax.grid(axis='y',alpha=.15);ax.text(.01,.98,'Test: blue circles    Dev: gray crosses',transform=ax.transAxes,va='top',fontsize=8.5)
    fig.tight_layout();finish(fig,out,'readout_interaction')

def cost(d,out):
    fig,axs=plt.subplots(1,2,figsize=(10,3.7))
    palette={**dict(zip(HOSTS,COLORS)),'MUDD':'#8462a0','ATTNRES_FULL':'#be9742','DEPTH_ATTN':'#6d7b87',
        'JOINT_FFN':'#c46e9b','INDEPENDENT_FFN':'#528b86','SINGLE_STANDARD':'#252525','SINGLE_MATCHED':'#777777'}
    for ax,key,denom,label in [(axs[0],'parameters',1e6,'Parameters (millions)'),(axs[1],'train_seconds_including_overhead',3600,'Measured training wall time per run (hours)')]:
        for fam,col in palette.items():
            rr=[r for r in d['runs'] if r['family']==fam]
            ax.scatter([r[key]/denom for r in rr],[r['test_ce'] for r in rr],s=15,color=col,alpha=.65,label=fam.replace('MHC','mHC').replace('_',' '))
        ax.set(xlabel=label,ylabel='Independent test CE (nats)');ax.grid(alpha=.15)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=5,fontsize=7.3,frameon=False)
    fig.tight_layout(rect=(0,.16,1,1));finish(fig,out,'quality_cost')

def sd1_figure(d,out):
    fig,axs=plt.subplots(2,2,figsize=(10,6.0));colors=['#236a8b','#c35b38','#55824a','#83639e']
    for i,bg in enumerate(BACKGROUND):
        rs=[r for r in d['sd1_dose'] if (r['family'],r['readout'])==bg]
        for s in range(3):axs[0,0].plot([r['gain'] for r in rs],[r['values'][s] for r in rs],color=colors[i],lw=.7,alpha=.35)
        axs[0,0].plot([r['gain'] for r in rs],[r['mean'] for r in rs],color=colors[i],marker='o',ms=3,label=BG_LABELS[i])
        for slot in range(4):
            r=next(r for r in d['sd1_destination'] if (r['family'],r['readout'],r['slot'])==(*bg,slot))
            x=slot+(i-1.5)*.17
            axs[0,1].scatter(x+np.array([-.025,0,.025]),r['values'],color=colors[i],s=13)
            axs[0,1].errorbar(x,r['mean'],yerr=r['sample_sd'],fmt='_',color=colors[i],capsize=2)
    axs[0,0].set(title='A  Gain response: all destinations',xlabel='FFN write multiplier α',ylabel='Mean single-layer ΔCE (layers 1–15)')
    axs[0,0].legend(fontsize=7,frameon=False)
    axs[0,1].set(title='B  Remove one destination',xticks=range(4),xticklabels=['Main','Q','K','V'],ylabel='Mean single-layer ΔCE (layers 1–15)')
    zoom=axs[1,0].inset_axes([.41,.27,.55,.38])
    for fi,fam in enumerate(['JOINT_FFN','INDEPENDENT_FFN']):
        for slot,ls in [(0,'-'),(3,'--')]:
            rs=[r for r in d['sd1_depth'] if (r['family'],r['readout'],r['slot'])==(fam,'main',slot) and r['layer']<=15]
            col=colors[1 if fi==0 else 3]
            for s in range(3):axs[1,0].plot([r['layer'] for r in rs],[r['values'][s] for r in rs],ls,color=col,alpha=.25,lw=.7)
            axs[1,0].plot([r['layer'] for r in rs],[r['mean'] for r in rs],ls,color=col,lw=1.3,label=f"{'Joint' if fi==0 else 'Independent'}: {'main' if slot==0 else 'V'}")
            late=[r for r in rs if r['layer']>=12]
            for s in range(3):zoom.plot([r['layer'] for r in late],[r['values'][s] for r in late],ls,color=col,alpha=.25,lw=.6)
            zoom.plot([r['layer'] for r in late],[r['mean'] for r in late],ls,color=col,lw=1.2)
    axs[1,0].set(title='C  Main-read models: depth response',xlabel='Intervened layer',ylabel='Single-destination ablation ΔCE',xticks=[1,5,10,14,15])
    axs[1,0].legend(fontsize=6.5,frameon=False,loc='upper right',ncol=2)
    zoom.set(xticks=[12,13,14,15],title='Late layers');zoom.tick_params(labelsize=6)
    zoom.title.set_fontsize(7);zoom.grid(alpha=.15)
    cc=d['sd1']['census'];left=np.zeros(4)
    for key,color,label in [('S_three_seeds_positive','#236a8b','All positive'),('S_three_seeds_negative','#c35b38','All negative'),('S_mixed_or_zero','#a3abb0','Mixed / zero')]:
        v=[c[key] for c in cc];axs[1,1].barh(range(4),v,left=left,color=color,label=label)
        for i,n in enumerate(v):axs[1,1].text(left[i]+n/2,i,str(n),ha='center',va='center',fontsize=8,color='white' if color!='#a3abb0' else 'black')
        left+=v
    axs[1,1].set(title='D  Local direction S across seeds',yticks=range(4),yticklabels=BG_LABELS,xlabel='Live layer–slot groups');axs[1,1].invert_yaxis()
    axs[1,1].legend(fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.23),ncol=3,frameon=False)
    for ax in axs.flat:ax.grid(axis='y',alpha=.13);ax.set_axisbelow(True)
    fig.tight_layout();finish(fig,out,'sd1_overview')

def tables(d,out):
    lines=[]
    for c in d['cells']:
        values=' / '.join(f'{v:.5f}' for v in c['test']['values'])
        lines.append(f"{escape(c['condition'])} & {c['parameters']/1e6:.3f} & {values} & {c['test']['mean']:.5f} $\\pm$ {c['test']['sample_sd']:.5f} & {c['dev']['mean']:.5f} & {c['numeric_passed']}/3 \\\\")
    (out/'all_conditions.tex').write_text('\n'.join(lines),encoding='utf-8')
    lines=[]
    for name in d['key_comparisons']:
        c=d['contrasts'][name];fam,key=name.split('/')[-2:]
        lines.append(f"{fam.replace('MHC','mHC')} & {escape(key)} & "+' & '.join(f"{c[s]['mean']:+.5f} $\\pm$ {c[s]['sample_sd']:.5f}" for s in ['dev','test'])+r' \\')
    (out/'key_contrasts.tex').write_text('\n'.join(lines),encoding='utf-8')
    lines=[]
    for label,name in d['readout_comparisons']:
        c=d['contrasts'][name]
        lines.append(escape(label)+' & '+' & '.join(f"{c[s]['mean']:+.5f} $\\pm$ {c[s]['sample_sd']:.5f}" for s in ['dev','test'])+r' \\')
    (out/'readout_contrasts.tex').write_text('\n'.join(lines),encoding='utf-8')
    mechanism.tables(d,out)
    lines=[]
    for c in d['sd1']['census']:
        label=('Joint' if c['family']=='JOINT_FFN' else 'Independent')+' / '+c['readout']
        lines.append(f"{label} & {c['live_layer_slots']} & {c['S_three_seeds_positive']} & {c['S_three_seeds_negative']} & {c['S_mixed_or_zero']} & {c['conditions_negative_mean_delta']} & {c['conditions_all_seeds_negative_delta']} \\\\")
    (out/'sd1_sign_table.tex').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--artifacts',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();derive(a.artifacts,a.out)
