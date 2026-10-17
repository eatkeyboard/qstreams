"""CPU-only artifact verification and separate source identity; no model IO."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                    separators=(',',':'),allow_nan=False).encode()).hexdigest()


def addon_manifest():
    root=Path(__file__).resolve().parents[2]
    files=[]
    for folder in ('src/qstreams_v2_32_depth','tests/qstreams_v2_32_depth'):
        files.extend((root/folder).glob('*.py'))
    files += [root/'protocol/qstreams-v2-32-depth-v1.json',root/'docs/DEPTH_DIAGNOSTICS_QSTREAMS_V2_32.md']
    hashes={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    return {'files':hashes,'sha256':canonical_hash(hashes)}


def verify_file(path):
    """Recompute derived arithmetic with NumPy; never replaces backward tests."""
    path=Path(path);value=json.loads(path.read_text(encoding='utf-8'));checks=0
    tolerance=(1e-7,1e-9) if value['body_precision']=='fp64' else (1e-4,1e-5)
    def check(ok):
        nonlocal checks
        checks+=1
        if not ok:raise AssertionError(f'Depth evidence check {checks}: {path}')
    def near(a,b):
        return math.isclose(a,b,rel_tol=tolerance[0],abs_tol=tolerance[1])
    def norm(row):
        b,t,n,d=row['shape'];r=row['rms_per_stream']
        check(len(r)==n and len(row['zero_fraction_per_stream'])==n)
        check(near(math.sqrt(math.fsum(x*x*b*t*d for x in r)),row['l2_total']))
        check(all(math.isfinite(x) and x>=0 for x in r))
    check(value['status']=='complete' and value['parameter_updates'] is False)
    check(canonical_hash(value['spec'])==value['spec_sha256'])
    check([x['dev_window'] for x in value['windows']]==value['spec']['windows'])
    for window in value['windows']:
        check(len(window['layers'])==value['layers'])
        check(math.isfinite(window['ce_mean_nat_per_token']))
        norm(window['embedding_gradient'])
        count=len(value['spec']['token_positions'])
        product=np.broadcast_to(np.eye(4),(count,4,4)).copy()
        log_scale=np.zeros(count)
        dead=np.zeros(count,dtype=bool)
        for index,layer in enumerate(window['layers']):
            check(layer['layer']==index)
            for state in layer['states'].values():
                norm(state['activation']);norm(state['gradient'])
                products=state['activation_rms_times_gradient_rms_per_stream']
                check(all(near(a*g,p) for a,g,p in zip(state['activation']['rms_per_stream'],
                          state['gradient']['rms_per_stream'],products)))
            a=layer['states']['before']['gradient']['l2_total']
            b=layer['states']['after']['gradient']['l2_total']
            check(layer['backward_l2_gain_before_over_after'] is None if b==0 else near(a/b,layer['backward_l2_gain_before_over_after']))
            for sub in ('attention_controller','ffn_controller'):
                controller=layer.get(sub)
                if controller is None:continue
                for name in ('read_contribution','read_sum','residual_remapping_change'):
                    norm(controller[name])
                if 'residual_chain' not in controller:continue
                chain=controller['residual_chain']
                check(chain['positions']==value['spec']['token_positions'])
                matrix=np.asarray(chain['matrix_row_destination_column_source'],dtype=np.float64)
                check(matrix.shape==(count,4,4) and np.isfinite(matrix).all())
                product=np.einsum('tij,tjk->tik',matrix,product)
                mag=np.sqrt(np.sum(product*product,axis=(1,2)));dead|=mag==0
                divisor=np.where(mag==0,1.,mag)
                product/=divisor[:,None,None];log_scale+=np.log(divisor)
                singular=np.linalg.svd(product,compute_uv=False)
                check(dead.tolist()==chain['prefix_is_zero'])
                for token in range(count):
                    for j,s in enumerate(singular[token]):
                        recorded=chain['prefix_log10_singular_values'][token][j]
                        if dead[token]:
                            check(recorded is None)
                        else:
                            # Compare singular VALUES in normalized units using
                            # the fixed CPU atol/rtol. Comparing logarithms near
                            # numerical rank loss spuriously magnifies roundoff.
                            represented=0. if recorded is None else math.exp(recorded*math.log(10.)-log_scale[token])
                            check(near(s,represented))
    return {'status':'passed','checks':checks,'path':str(path),
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'scope':'stored norm/ratio and same-token matrix-chain arithmetic; no model/weight/token IO'}
