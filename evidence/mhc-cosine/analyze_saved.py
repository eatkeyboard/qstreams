"""Read already captured JSON diagnostics; no weights, tokens, cloud, or model execution."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import itertools
import json
import zipfile
import numpy as np

ROOT = Path('D:/project/codex/i_love_encoder_artifacts/qstreams-attn-transfer')
OUT = Path(__file__).resolve().parent
REPO = Path('D:/project/codex/i_love_encoder')
DATA = ROOT / 'closing-20261008/delivery-data.json'
EXPECTED = '8102ef5b04ad965000f010cf21bedc2fbb2ea091a051140f8be693e79cd0eb3d'
def sha(b): return hashlib.sha256(b).hexdigest()

def main():
    body = DATA.read_bytes()
    assert sha(body) == EXPECTED
    delivered = json.loads(body)
    catalog = delivered['source_bindings']
    zips, bindings, records = {}, {}, []
    perms = [np.eye(4)[list(p)] for p in itertools.permutations(range(4))]
    for run in delivered['rows']:
        if run['family'] != 'MHC':
            continue
        for step in (0, 916, 4578, 9155):
            name = f"runs/{run['run']}/analysis-{step}.json"
            entry = catalog[name]
            archive = entry['archive']
            if archive not in zips:
                zips[archive] = zipfile.ZipFile(archive)
            raw = zips[archive].read(entry['member'])
            assert len(raw) == entry['bytes'] and sha(raw) == entry['sha256']
            diag = json.loads(raw)
            assert diag['family'] == 'MHC' and diag['mode'] == run['mode']
            assert diag['step'] == step and diag['identity_sha256'] == run['identity_sha256']
            assert [w['dev_window'] for w in diag['windows']] == list(range(8))
            report = next(d for d in run['depth'] if d['step'] == step)
            layers = []
            for layer in range(16):
                rows = [w['layers'][layer] for w in diag['windows']]
                assert all(r['layer'] == layer and r['zero_norm_fraction'] == [0.0]*4 for r in rows)
                cos = np.array([r['stream_cosine_mean'] for r in rows])[:, *np.triu_indices(4, 1)].mean()
                assert abs(cos - report['layers'][layer]['pairwise_cosine_mean']) < 1e-12
                ctrls = {}
                for kind in ('attention_controller', 'ffn_controller'):
                    c = np.array([r['controllers'][kind]['mix']['coordinate_mean'] for r in rows])
                    s = [r['controllers'][kind]['mix']['summary'] for r in rows]
                    assert c.shape == (8, 4, 4) and np.isfinite(c).all()
                    # Exact pooled second moment from saved population std and mean.
                    rms_uniform = np.sqrt(np.mean([v['std']**2 + (v['mean']-.25)**2 for v in s]))
                    # Distance to one fixed best permutation per window, not E[min_P distance(C_t,P)].
                    nearest = [min(float(np.abs(m-p).mean()) for p in perms) for m in c]
                    ctrls[kind] = {
                        'mean_matrix': c.mean(0).tolist(),
                        'identity_distance_of_window_mean_matrices': float(np.abs(c-np.eye(4)).mean()),
                        'nearest_fixed_permutation_distance_per_window': float(np.mean(nearest)),
                        'rms_distance_from_uniform_over_saved_tokens_and_entries': float(rms_uniform),
                        'max_row_sum_error_of_window_mean_matrices': float(np.abs(c.sum(2)-1).max()),
                        'max_column_sum_error_of_window_mean_matrices': float(np.abs(c.sum(1)-1).max()),
                        'entry_min_over_all_saved_tokens': min(v['min'] for v in s),
                        'entry_max_over_all_saved_tokens': max(v['max'] for v in s),
                        'read_coordinate_mean': np.mean([r['controllers'][kind]['read']['coordinate_mean'] for r in rows],0).tolist() if 'read' in rows[0]['controllers'][kind] else None,
                        'write_coordinate_mean': np.mean([r['controllers'][kind]['write']['coordinate_mean'] for r in rows],0).tolist(),
                    }
                layers.append({'layer_zero_based': layer, 'after_ffn_cosine': float(cos), 'controllers': ctrls})
            records.append({'run':run['run'], 'seed':run['seed'], 'mode':run['mode'], 'step':step, 'layers':layers})
            bindings[name] = entry
    for z in zips.values(): z.close()
    base_summary=[]
    for step in (0,916,4578,9155):
        rr=[r for r in records if r['mode']=='base' and r['step']==step]
        arr=np.array([[l['after_ffn_cosine'] for l in r['layers']] for r in rr])
        base_summary.append({'step':step,'cosine_mean_by_layer':arr.mean(0).tolist(),
                             'cosine_min_seed_by_layer':arr.min(0).tolist(),
                             'cosine_max_seed_by_layer':arr.max(0).tolist(),
                             'mean_excluding_terminal':float(arr[:,:15].mean())})
    terminal=[]
    for mode in sorted(set(r['mode'] for r in records)):
        rr=[r for r in records if r['mode']==mode and r['step']==9155]
        terminal.append({'mode':mode,'cosine_mean':float(np.mean([r['layers'][15]['after_ffn_cosine'] for r in rr])),
            'ffn_uniform_rms_max_seed':max(r['layers'][15]['controllers']['ffn_controller']['rms_distance_from_uniform_over_saved_tokens_and_entries'] for r in rr),
            'ffn_column_mean_error_max_seed':max(r['layers'][15]['controllers']['ffn_controller']['max_column_sum_error_of_window_mean_matrices'] for r in rr)})
    worst=max(({'run':r['run'],'step':r['step'],'layer':l['layer_zero_based'],'kind':k,'error':c['max_column_sum_error_of_window_mean_matrices']}
               for r in records if r['step']==9155 for l in r['layers'] for k,c in l['controllers'].items()),key=lambda x:x['error'])
    result={'schema':'mhc-cosine-local-review-v1','at':datetime.now(timezone.utc).isoformat(),
        'scope':'Existing original99 MHC saved diagnostics only; no model/token body read, cloud calls, GPU tasks, or frozen-file modification',
        'source_delivery_sha256':EXPECTED,'members_verified':len(bindings),'records':records,'source_bindings':bindings,
        'base_summary':base_summary,'terminal_summary':terminal,'worst_final_mean_column_residual':worst,
        'source_code_sha256':{n:sha((REPO/n).read_bytes()) for n in ['src/qstreams_attn_transfer_run/diagnostics.py','src/qstreams_attn_transfer/model.py','src/qstreams_v2_32/model.py','src/qstreams_v2_32/controllers.py']},
        'paper':'https://arxiv.org/html/2609.05309',
        'official_0731_code':'https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/main/inference/model.py',
        'limitations':['Our cosine is after FFN. Paper Eq9 uses incoming sublayer X_l, per Eq1; its exact hook source revision was not supplied.',
            'Only saved moments/matrices are recomputed. No activation, Jacobian, causal effect, or trained-weight gradient reconstruction.',
            'Mean column-sum residual is a lower bound on maximum token-wise residual, not that maximum itself.',
            'Ideal doubly stochastic final mixing cancels under sum readout. Finite20 Sinkhorn is not exact; do not generalize cancellation to all measured matrices.',
            'Nearest fixed permutation metric is based on window means; it does not estimate mean token-wise nearest-permutation distance.',
            'Final original99 numerical statuses and SA1 remain unchanged. This is not a new qualification or acceptance.'],
        'analysis_sha256':sha(Path(__file__).read_bytes())}
    with (OUT/'findings.json').open('x',encoding='ascii') as f:
        json.dump(result,f,ensure_ascii=True,indent=2,allow_nan=False)
        f.write('\n')
    print(json.dumps({'members':len(bindings),'base_summary':base_summary,'terminal':terminal,'worst_column':worst},ensure_ascii=True))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(12,4.4),constrained_layout=True)
    for v in base_summary:
        ax[0].plot(range(1,17),v['cosine_mean_by_layer'],label=f"step {v['step']}")
    ax[0].set(xlabel='Block (1-based)',ylabel='Mean six-pair cosine after FFN',ylim=(.6,1.01),title='MHC base: stream separation develops during training')
    ax[0].legend(fontsize=9);ax[0].grid(alpha=.2)
    for ix,layer in enumerate((14,15)):
        matrices=[r['layers'][layer]['controllers']['ffn_controller']['mean_matrix'] for r in records if r['step']==9155 and r['mode']=='base']
        # Single-seed example preserves learned slot assignment; cross-seed matrix means would mix permutations.
        rr=next(r for r in records if r['step']==9155 and r['mode']=='base' and r['seed']==1001)
        m=np.array(rr['layers'][layer]['controllers']['ffn_controller']['mean_matrix'])
        inner=ax[1].inset_axes([ix*.51, .16,.45,.72]);inner.imshow(m,vmin=0,vmax=1,cmap='viridis')
        inner.set_title(f'FFN block {layer+1}',fontsize=10);inner.set_xticks(range(4));inner.set_yticks(range(4))
        for i in range(4):
            for j in range(4):inner.text(j,i,f'{m[i,j]:.2f}',ha='center',va='center',color='white' if m[i,j]<.55 else 'black',fontsize=9)
    ax[1].set_axis_off();ax[1].set_title('Final trained mixer: block 16 remains almost uniform\nSeed 1001; token/window means, not activation replay',fontsize=10)
    fig.savefig(OUT/'mhc-cosine-local-review.png',dpi=170)
    plt.close(fig)

if __name__=='__main__': main()
