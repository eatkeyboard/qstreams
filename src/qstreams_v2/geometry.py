"""Descriptive gradient geometry; no new pass threshold or optimizer-harm claim."""
from collections import defaultdict
import math
import torch
def summarize(a2, r2, dot, delta2, *, clip_scales=None):
    an, rn = math.sqrt(a2), math.sqrt(r2)
    cosine = max(-1., min(1., dot/(an*rn))) if an and rn else (1. if not an and not rn else None)
    sa, sr = clip_scales or (min(1., 1./(an+1e-6)), min(1., 1./(rn+1e-6)))
    clipped2 = max(0.,sa*sa*a2+sr*sr*r2-2*sa*sr*dot) if delta2 else 0.
    return {'actual_norm':an,'reference_norm':rn,'delta_norm':math.sqrt(delta2),
            'norm_ratio':an/rn if rn else None,'cosine':cosine,
            'angle_degrees':math.degrees(math.acos(cosine)) if cosine is not None else None,
            'parallel_scale':dot/r2 if r2 else None,
            'orthogonal_error_over_reference':math.sqrt(max(0.,a2-dot*dot/r2))/rn if r2 else None,
            'relative_l2':math.sqrt(delta2)/rn if rn else None,
            'clip_threshold':1.,'clip_scope':'whole_model','actual_clip_scale':sa,'reference_clip_scale':sr,
            'clipped_gradient_relative_l2':math.sqrt(clipped2)/(sr*rn) if rn else None}
def gradient_geometry(actual, reference, original_rows=None):
    if actual.keys()!=reference.keys() or not actual:
        raise ValueError('Matching nonempty gradients required')
    groups=defaultdict(lambda:[0.,0.,0.,0.])
    for name,r in reference.items():
        a=actual[name]
        if a.shape!=r.shape:raise ValueError('Gradient shape mismatch')
        x,y=a.detach().double().flatten(),r.detach().double().flatten()
        if not bool(torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise FloatingPointError('Nonfinite gradient geometry')
        a2=float(torch.dot(x,x));dot=float(torch.dot(x,y))
        if original_rows is None:
            r2=float(torch.dot(y,y));delta2=float(torch.dot(x-y,x-y))
        else:
            r2=original_rows[name]['reference_norm']**2;delta2=original_rows[name]['delta_norm']**2
        group='.'.join(name.split('.')[:2]) if name.startswith('layers.') else name.split('.')[0]
        for key in ('whole_model',group):
            groups[key]=[v+w for v,w in zip(groups[key],(a2,r2,dot,delta2))]
    total=groups['whole_model'][3]
    whole=summarize(*groups['whole_model'])
    scales=(whole['actual_clip_scale'],whole['reference_clip_scale'])
    summaries={key:{**summarize(*row,clip_scales=scales),'squared_error_share':row[3]/total if total else 0.} for key,row in groups.items()}
    return {'purpose':'descriptive direction, scale and concentration; not an AdamW update comparison',
            'new_acceptance_threshold':None,'raw_gradient_error_retained':True,
            'global':summaries.pop('whole_model'),'groups':summaries,
            'largest_error_groups':sorted(summaries,key=lambda key:summaries[key]['squared_error_share'],reverse=True)[:5]}
