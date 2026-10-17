"""Figure functions copied from frozen v2; invoked only with v3 hash-bound evidence."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import training_evidence as training

HOSTS = ['HC', 'MHC', 'GR']
SEEDS = [1001, 2002, 3003]
SCOPES = ['early', 'middle', 'late', 'all']
SCOPE_LABELS = ['1–5', '6–10', '11–16', 'All 16']
MECH = Path('mechanism-v1-execution-20261012/closing-20261012')
ACCEPTANCE_SHA = '679088d821606abaab64c5b4ff103ce98b5a474607f1d466f17ee53abf38b1fc'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p, x): Path(p).write_text(json.dumps(x, ensure_ascii=True, indent=2), encoding='utf-8')
def summary(v): return dict(values=v, mean=st.mean(v), sample_sd=st.stdev(v))


def effect_figures(d, out):
    colors=['#be693a','#247a9b']
    for modes,filename in [(['qkv','merged'],'read_interventions'),(['qkv_o'],'write_interventions')]:
        fig, axs=plt.subplots(len(modes),3,figsize=(10,3.0*len(modes)),squeeze=False)
        for j,mode in enumerate(modes):
            for i,fam in enumerate(HOSTS):
                ax=axs[j,i];ax.axhline(0,color='.55',lw=.8)
                for c,control in enumerate(['raw','rms']):
                    for k,scope in enumerate(SCOPES):
                        r=next(g for g in d['mechanism_groups'] if (g['family'],g['mode'],g['scope'],g['control'])==(fam,mode,scope,control))
                        center=k+(c-.5)*.27
                        ax.scatter(center+np.array([-.045,0,.045]),r['values'],s=17,color=colors[c],alpha=.85,
                                   label=('Raw' if c==0 else 'RMS matched') if k==0 else None)
                        ax.errorbar(center,r['mean'],yerr=r['sample_sd'],fmt='_',color=colors[c],capsize=3,lw=1)
                subtitle={'qkv':'Split → merged','merged':'Merged → split','qkv_o':'Four outputs → mean'}[mode]
                ax.set(xticks=range(4),xticklabels=SCOPE_LABELS,title=f"{fam.replace('MHC','mHC')}: {subtitle}",xlabel='Intervened layers')
                ax.set_ylim(bottom=min(0,ax.get_ylim()[0]));ax.grid(axis='y',alpha=.15)
                if i==0:ax.set_ylabel('Intervention − baseline CE (nats)')
        axs[0,0].legend(frameon=False,fontsize=8)
        fig.tight_layout();training.finish(fig,out,filename)


def supplemental(d, out):
    fig,axs=plt.subplots(1,3,figsize=(10,3))
    for ax,mode in zip(axs,['qkv','merged','qkv_o']):
        ax.axhline(0,color='.5',lw=.8)
        for i,fam in enumerate(HOSTS):
            r=next(r for r in d['rms_minus_raw'] if (r['family'],r['mode'],r['scope'])==(fam,mode,'all'))
            ax.scatter(i+np.array([-.1,0,.1]),r['values'],color=training.COLORS[i],s=23)
            ax.errorbar(i,r['mean'],yerr=r['sample_sd'],fmt='_',color='black',capsize=3)
        ax.set(xticks=range(3),xticklabels=['HC','mHC','GR'],title={'qkv':'Split → merged','merged':'Merged → split','qkv_o':'Four outputs → mean'}[mode])
    axs[0].set_ylabel('RMS matched − raw ΔCE (nats)')
    fig.tight_layout();training.finish(fig,out,'rms_contrasts')
    fig,axs=plt.subplots(2,3,figsize=(10,5.2),sharex=True,sharey=True)
    for j,site in enumerate(['residual_before','read_original']):
        for i,fam in enumerate(HOSTS):
            ax=axs[j,i]
            for s in SEEDS:
                rs=sorted([r for r in d['geometry'] if r['family']==fam and r['seed']==s and r['mode']=='qkv' and r['site']==site and r['arm']=='baseline'],key=lambda r:r['layer'])
                ax.plot([r['layer'] for r in rs],[r['cosine'] if r['cosine'] is not None else np.nan for r in rs],lw=1.1,alpha=.85,label=str(s))
            ax.set(title=f"{fam.replace('MHC','mHC')} / {'incoming residual' if j==0 else 'normalized Q/K/V reads'}",ylim=(-1.05,1.05),xticks=[1,5,10,16]);ax.grid(alpha=.15)
            if i==0:ax.set_ylabel('Mean defined-pair cosine')
            if j==1:ax.set_xlabel('Layer')
    axs[0,0].legend(frameon=False,fontsize=7)
    fig.tight_layout();training.finish(fig,out,'baseline_geometry')
    fig,axs=plt.subplots(2,3,figsize=(10,5.1),sharex=True)
    for j,site in enumerate(['output_used','attention_update']):
        for i,fam in enumerate(HOSTS):
            ax=axs[j,i]
            for arm,color in zip(['baseline','write-all-raw','write-all-rms'],['#596775','#be693a','#247a9b']):
                for si,s in enumerate(SEEDS):
                    rs=sorted([r for r in d['geometry'] if (r['family'],r['mode'],r['seed'],r['site'],r['arm'])==(fam,'qkv_o',s,site,arm)],key=lambda r:r['layer'])
                    ax.plot([r['layer'] for r in rs],[r['difference_energy'] for r in rs],color=color,alpha=.6,lw=.9,label={'baseline':'Baseline','write-all-raw':'Raw mean','write-all-rms':'RMS mean'}[arm] if si==0 else None)
            ax.set(title=f"{fam.replace('MHC','mHC')} / {'before post' if j==0 else 'after post'}",xticks=[1,5,10,16]);ax.set_ylim(bottom=0);ax.grid(alpha=.15)
            if i==0:ax.set_ylabel('Stream-difference energy')
            if j==1:ax.set_xlabel('Layer')
    axs[0,0].legend(frameon=False,fontsize=7)
    fig.tight_layout();training.finish(fig,out,'write_geometry')


def tables(d, out):
    lines=[]
    for r in d['mechanism_groups']:
        label={'qkv':'split to merged','merged':'merged to split','qkv_o':'outputs to mean'}[r['mode']]
        lines.append(f"{r['family'].replace('MHC','mHC')} & {label} & {r['scope']} & {r['control']} & "+
            ' / '.join(f"{x:+.5f}" for x in r['values'])+f" & {r['mean']:+.5f} $\\pm$ {r['sample_sd']:.5f} \\\\")
    (out/'mechanism_table.tex').write_text('\n'.join(lines),encoding='utf-8')
    lines=[]
    for fam in HOSTS:
        for mode in ['qkv','merged','qkv_o']:
            rs=[next(r for r in d['mechanism_groups'] if (r['family'],r['mode'],r['scope'],r['control'])==(fam,mode,'all',c)) for c in ['raw','rms']]
            lines.append(f"{fam.replace('MHC','mHC')} & "+{'qkv':'Split $\\to$ merged','merged':'Merged $\\to$ split','qkv_o':'Outputs $\\to$ mean'}[mode]+ ' & '+
                ' & '.join(f"{r['mean']:+.4f} $\\pm$ {r['sample_sd']:.4f}" for r in rs)+r' \\')
    (out/'mechanism_all_table.tex').write_text('\n'.join(lines),encoding='utf-8')
    lines=[]
    for r in d['training']['contrasts']:
        lines.append(f"{r['family'].replace('MHC','mHC')} & {training.escape(r['on'])} -- {training.escape(r['off'])} & "+
                     f"{r['ce']['mean']:+.5f} $\\pm$ {r['ce']['sample_sd']:.5f} & {r['parameter_difference']:+,} & {r['total_train_time_ratio']:.4f} \\\\")
    (out/'training_contrasts.tex').write_text('\n'.join(lines),encoding='utf-8')


