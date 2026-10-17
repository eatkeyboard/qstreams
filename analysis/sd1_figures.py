"""Independent SD1 figures and derived figure data, using saved scalars only."""
import json,statistics,os,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path
import hashlib
from types import SimpleNamespace
def write(p,v): p.write_text(json.dumps(v,ensure_ascii=True,indent=2),encoding="utf-8")
op=SimpleNamespace(sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest())
MODES=['qkv_o_bottleneck','qkv_o_bottleneck_main','qkv_o_independent','qkv_o_independent_main']
LABELS=['Joint FFN / sum','Joint FFN / main','Independent FFN / sum','Independent FFN / main']
SHORT=['Joint/sum','Joint/main','Independent/sum','Independent/main']
SLOTS=['0 (main)','1 (Q)','2 (K)','3 (V)']
COLORS=['#193c68','#c16b25','#008e92','#a94562']
SEEDS=['1001','2002','3003']


def summary(vals):return {'by_seed':dict(zip(SEEDS,vals)),'mean':statistics.mean(vals),'sample_sd':statistics.stdev(vals)}


def render(a,figs):
    repair=False
    figs=Path(figs);figs.mkdir(parents=True,exist_ok=False)
    out=figs
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42})
    inputs={'pid':os.getpid(),'figures':{}}
    def save(fig,name,description,data):
        if repair and name not in ('dose-response','destination-ablation'):
            plt.close(fig);return
        fig.savefig(figs/(name+'.png'),dpi=170,bbox_inches='tight');fig.savefig(figs/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
        inputs['figures'][name]={'description':description,'data':data,'png_sha256':op.sha(figs/(name+'.png')),'pdf_sha256':op.sha(figs/(name+'.pdf'))}
    native=a['native_groups'];cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#dddddd')
    for by_seed,name in [(False,'native-directions'),(True,'native-directions-seeds')]:
        lim=max(abs(r['S']) for r in a['native']) if by_seed else max(abs(r['S']['mean']) for r in native)
        fig,axes=plt.subplots(3 if by_seed else 1,4,figsize=(12,10 if by_seed else 5.4),layout='constrained',squeeze=False,sharex=True,sharey=True)
        for row,seed in enumerate((1001,2002,3003) if by_seed else (None,)):
            for col,mode in enumerate(MODES):
                ax=axes[row,col];mat=np.full((16,4),np.nan)
                for r in a['native'] if by_seed else native:
                    if r['mode']!=mode or (by_seed and r['seed']!=seed):continue
                    mat[r['layer']-1,r['slot']]=r['S'] if by_seed else r['S']['mean']
                    if not by_seed and (min(r['S']['by_seed'].values())>0 or max(r['S']['by_seed'].values())<0):ax.text(r['slot'],r['layer']-1,'*',ha='center',va='center',fontsize=13)
                im=ax.imshow(mat,cmap=cmap,norm=TwoSlopeNorm(vcenter=0,vmin=-lim,vmax=lim),aspect='auto')
                ax.set_title(SHORT[col]+(f' | {seed}' if by_seed else ''),fontsize=10);ax.set_xticks(range(4),['0','1/Q','2/K','3/V']);ax.set_yticks(range(16),range(1,17));ax.set_xlabel('Destination')
            axes[row,0].set_ylabel('Layer')
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.75,label='Signed utility S (CE units)')
        fig.suptitle('All trained-seed native directions' if by_seed else 'Native write direction at unit gain\n* Same sign in all three seeds; gray = structurally pruned',fontsize=13)
        save(fig,name,'Native direction maps; absent final slots are gray. Asterisk is raw sign agreement, not significance.',a['native'] if by_seed else native)
    fig,axes=plt.subplots(2,2,figsize=(11,7.3),layout='constrained',sharex=True,sharey=True)
    for ax,mode,label in zip(axes.flat,MODES,LABELS):
        baseline={'mode':mode,'gain':1.,'layer_mean_delta':summary([0.,0.,0.]),'layer_mean_prediction':summary([0.,0.,0.])}
        rows=sorted([r for r in a['dose_layer_mean_groups'] if r['mode']==mode]+[baseline],key=lambda x:x['gain']);xx=[r['gain'] for r in rows]
        ax.errorbar(xx,[r['layer_mean_delta']['mean'] for r in rows],yerr=[r['layer_mean_delta']['sample_sd'] for r in rows],color=COLORS[0],marker='o',label='Measured mean +/- seed SD',capsize=3)
        for seed in SEEDS:ax.plot(xx,[r['layer_mean_delta']['by_seed'][seed] for r in rows],color=COLORS[0],alpha=.30,lw=.8,marker='.',ms=4)
        ax.plot(xx,[r['layer_mean_prediction']['mean'] for r in rows],color=COLORS[1],marker='x',ls='--',label='Local linear prediction')
        ax.scatter([1],[0],color='black',s=22,zorder=8);ax.axhline(0,color='gray',lw=.7);ax.set_yscale('symlog',linthresh=1e-4)
        ax.set_title(label);ax.set_xticks([0,.5,1,1.5,2]);ax.set_xlabel('Gain alpha');ax.set_ylabel('Mean single-layer Delta CE')
    axes[0,0].legend(fontsize=8);fig.suptitle('Scaling all writes within one layer\nSeparate layer effects averaged over layers 1-15; symmetric-log y axis',fontsize=13)
    save(fig,'dose-response','Separate single-layer all-write interventions averaged over layers1-15; all seeds and sample SD.',a['dose_layer_mean_groups'])
    ablations=[]
    for mode in MODES:
        for s in range(4):
            vals=[]
            for seed in (1001,2002,3003):
                rr=[r['delta'] for r in a['responses'] if r['mode']==mode and r['seed']==seed and r['gain']==0 and r['target']==str(s) and r['layer']<=15]
                assert len(rr)==15;vals.append(statistics.mean(rr))
            ablations.append({'mode':mode,'slot':s,**summary(vals)})
    fig,axes=plt.subplots(2,2,figsize=(10.5,6.4),layout='constrained',sharey=True)
    for ax,mode,label in zip(axes.flat,MODES,LABELS):
        rr=[r for r in ablations if r['mode']==mode];ax.bar(range(4),[r['mean'] for r in rr],color=COLORS,alpha=.75)
        ax.errorbar(range(4),[r['mean'] for r in rr],yerr=[r['sample_sd'] for r in rr],fmt='none',color='#202020',capsize=3)
        for i,seed in enumerate(SEEDS):ax.scatter(np.arange(4)+(i-1)*.09,[r['by_seed'][seed] for r in rr],s=21,color='black',marker=['o','s','^'][i],label=seed)
        ax.set_xticks(range(4),SLOTS);ax.set_title(label);ax.set_ylabel('Mean single-layer ablation Delta CE')
    top=max(max(r['by_seed'].values()) for r in ablations)
    top=max(top,max(r['mean']+r['sample_sd'] for r in ablations))
    axes[0,0].set_ylim(0,top*1.12)
    axes[0,0].legend(fontsize=8);fig.suptitle('Removing one destination write (alpha = 0)\nAverage over separate interventions at layers 1-15',fontsize=13)
    save(fig,'destination-ablation','Single-destination ablations over common layers1-15; all seed points and sample SD.',ablations)
    for interaction,name in [(False,'layer-ablation'),(True,'joint-nonlinearity')]:
        fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained',sharex=True)
        for ax,mode,label in zip(axes.flat,MODES,LABELS):
            for target,color in zip([0.,.5,2.] if interaction else ['0','1','2','3','all'],COLORS+['#777777']):
                rows=[r for r in (a['interaction_groups'] if interaction else a['response_groups']) if r['mode']==mode and ((r['gain']==target) if interaction else (r['gain']==0 and r['target']==target))]
                rows.sort(key=lambda x:x['layer']);metric='interaction' if interaction else 'delta';labelcurve=f'alpha={target:g}' if interaction else (SLOTS[int(target)] if target!='all' else 'All live')
                ax.plot([r['layer'] for r in rows],[r[metric]['mean'] for r in rows],color=color,label=labelcurve)
                for seed in SEEDS:ax.scatter([r['layer'] for r in rows],[r[metric]['by_seed'][seed] for r in rows],color=color,s=9,alpha=.35)
            ax.set_yscale('symlog',linthresh=.001);ax.axhline(0,color='gray',lw=.7);ax.set_title(label);ax.set_xlabel('Layer');ax.set_xticks([1,4,8,12,16]);ax.set_ylabel('Joint Delta CE - sum of individual Delta CE' if interaction else 'Ablation Delta CE')
        axes[0,0].legend(ncol=2,fontsize=8);fig.suptitle('Finite responses interact downstream\nSigned nonadditivity; all seed points' if interaction else 'Layer-resolved removals; all seed points\nTerminal main all-live condition aliases destination 0',fontsize=13)
        save(fig,name,'Full layer-resolved values; symmetric-log axes, all seeds and actual terminal inventory.',a['interaction_groups'] if interaction else [r for r in a['response_groups'] if r['gain']==0])
    fig,axes=plt.subplots(2,4,figsize=(13,6.4),layout='constrained',sharex=True)
    for col,mode in enumerate(MODES):
        for s,color in enumerate(COLORS):
            rows=sorted([r for r in native if r['mode']==mode and r['slot']==s],key=lambda r:r['layer'])
            for row,metric in enumerate(['write_rms','benefit_cosine']):
                ax=axes[row,col];ax.plot([r['layer'] for r in rows],[r[metric]['mean'] for r in rows],color=color,label=SLOTS[s])
                for seed in SEEDS:ax.scatter([r['layer'] for r in rows],[r[metric]['by_seed'][seed] for r in rows],color=color,s=7,alpha=.3)
                ax.set_xticks([1,8,16]);ax.set_xlabel('Layer')
        axes[0,col].set_title(SHORT[col]);axes[1,col].axhline(0,color='gray',lw=.7)
    axes[0,0].set_ylabel('Native write RMS');axes[1,0].set_ylabel('Cosine with negative loss gradient');axes[0,0].legend(fontsize=7)
    fig.suptitle('Write size and task alignment are distinct measurements',fontsize=13)
    save(fig,'native-geometry','Native RMS and defined benefit cosine, all seed points and actual slots.',native)
    if repair:
        inputs['presentation_repair_pid']=os.getpid()
        inputs['dose_native_baseline']={'gain':1.,'delta':0.,'by_seed':{s:0. for s in SEEDS},'source':'Shared measured native baseline, already in analysis.responses.'}
        (out/'figure-data.json').write_text(json.dumps(inputs,ensure_ascii=True,indent=2,allow_nan=False),'ascii')
        print(json.dumps({'status':'repaired','figures':['dose-response','destination-ablation']}));return
    write(out/'figure-data.json',inputs)
    large=[r for r in a['response_groups'] if r['gain'] in(0.,.5,1.5,2.)];assert all(r['delta']['mean']>0 for r in large)
    pairs=[]
    for family in ('JOINT_FFN','INDEPENDENT_FFN'):
        vals=[]
        for seed in (1001,2002,3003):
            rr={r['readout']:r['baseline_ce'] for r in a['models'] if r['family']==family and r['seed']==seed};vals.append(rr['main']-rr['sum'])
        pairs.append({'family':family,**summary(vals)})
    claims={'large_gain_conditions':len(large),'large_gain_mean_delta_all_positive':True,
      'near_native_improving_conditions':sum(r['conditions_negative_mean_delta'] for r in a['census']),
      'all_seeds_improving_conditions':sum(r['conditions_all_seeds_negative_delta'] for r in a['census']),
      'total_unique_nonbaseline_conditions':1872,'mixed_sign_slots':sum(r['S_mixed_or_zero'] for r in a['census']),
      'total_live_slots':250,'native_cosine_undefined_windows':sum(r['undefined_cosine_windows'] for r in a['native']),
      'readout_baseline_pairs':pairs,'slot_ablation':ablations}
    write(out/'claims.json',claims)
    print(json.dumps({'figures':len(inputs['figures']),'claims_sha256':op.sha(out/'claims.json')}))


