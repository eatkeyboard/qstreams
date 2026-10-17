"""Actual retained blocks and trace slots; never synthesize missing side streams."""
from __future__ import annotations
import time
import numpy as np
import torch
from qstreams_attn_transfer_run.diagnostics import observational
from .state import finite_tree


def block_inventory(model):
    """Views of live Q/K/V/O/FFN blocks plus LoRA and AttnRes read parameters."""
    d = model.config.width
    rows = {}
    def add(name, parameter, axis=None, start=None, stop=None, units=None):
        key = name if axis is None else f'{name}[axis{axis}:{start}:{stop}]'
        rows[key] = {'parameter': name, 'axis': axis, 'start': start, 'stop': stop,
                     'hidden_unit_axis': units}
    for name, p in model.named_parameters():
        if name.endswith('.qkv.weight'):
            for i in range(3): add(name, p, 0, i*d, (i+1)*d)
        elif '.joint_ffn.read.weight' in name:
            for i in range(p.shape[1]//d): add(name, p, 1, i*d, (i+1)*d)
        elif '.joint_ffn.write.weight' in name:
            for i in range(p.shape[0]//d): add(name, p, 0, i*d, (i+1)*d)
        elif (name.endswith('.output.weight') or '.side_outputs.' in name or
              '.ffn_lora.' in name or '.output_lora.' in name or name.startswith('depth_reads.')):
            add(name, p)
        elif '.ffns.' in name and name.endswith(('.up.weight', '.down.weight')):
            add(name, p, units=0 if name.endswith('.up.weight') else 1)
    if not rows: raise RuntimeError('Missing live block inventory')
    return rows


def _view(p, row):
    if row['axis'] is None: return p
    slices = [slice(None)]*p.ndim
    slices[row['axis']] = slice(row['start'], row['stop'])
    return p[tuple(slices)]


def opening_snapshot(model):
    params = dict(model.named_parameters())
    record = {}
    for key, spec in block_inventory(model).items():
        value = _view(params[spec['parameter']], spec).detach().cpu().clone()
        units = value.shape[spec['hidden_unit_axis']] if spec['hidden_unit_axis'] is not None else 0
        record[key] = {**spec, 'initial': value, 'initial_norm': float(value.double().norm()),
            'gradient_open': False, 'updated': False, 'first_A_zero': None,
            'unit_gradient_open': [False]*units, 'unit_updated': [False]*units}
    return record


def observe_opening(model, record, completed_step):
    params = dict(model.named_parameters())
    if set(record) != set(block_inventory(model)):
        raise RuntimeError('Live block inventory changed, including terminal pruning')
    for key, row in record.items():
        p = params[row['parameter']]
        if p.grad is None: raise RuntimeError(f'Missing retained gradient: {key}')
        g, value = _view(p.grad, row), _view(p, row).detach()
        finite_tree([g, value])
        nonzero = bool(torch.count_nonzero(g))
        row['gradient_open'] |= nonzero
        current = value.cpu()
        row['updated'] |= not torch.equal(current, row['initial'])
        if completed_step == 1 and row['parameter'].endswith('.down_projection'):
            row['first_A_zero'] = not nonzero
        axis = row['hidden_unit_axis']
        if axis is not None:
            other = 1-axis
            seen = g.detach().ne(0).any(dim=other).cpu().tolist()
            updated = current.ne(row['initial']).any(dim=other).tolist()
            row['unit_gradient_open'] = [a or b for a,b in zip(row['unit_gradient_open'], seen)]
            row['unit_updated'] = [a or b for a,b in zip(row['unit_updated'], updated)]
    return record


def opening_report(record, completed_step):
    rows = {key: {k:v for k,v in row.items() if k != 'initial'} for key,row in record.items()}
    passed = completed_step >= 2 and all(row['gradient_open'] and row['updated'] and
        row['first_A_zero'] is not False and all(row['unit_gradient_open']) and all(row['unit_updated'])
        for row in rows.values())
    return {'parameters': rows, 'completed_step': completed_step, 'passed': passed,
            'required_live_blocks': len(rows), 'removed_blocks_exempted': 0,
            'decay_alone_is_not_opening': True, 'A_zero_on_first_backward_expected': True}


def _summary(t):
    t = t.detach().double(); finite_tree(t)
    return {'shape': list(t.shape), 'mean': float(t.mean()), 'std': float(t.std(unbiased=False)),
            'min': float(t.min()), 'max': float(t.max()), 'l2': float(t.norm())}


def _slots(trace, key, tensor):
    if tensor.ndim != 4: raise RuntimeError(f'{key} must expose [batch,token,slot,D]')
    slot_key = {'attention_updates': 'attention_output_slots', 'ffn_updates': 'ffn_output_slots'}.get(key, key+'_slots')
    slots = list(trace.get(slot_key, range(tensor.shape[-2])))
    if len(slots) != tensor.shape[-2] or len(set(slots)) != len(slots):
        raise RuntimeError('Trace tensor and live slot labels disagree')
    return slots


def expected_output_slots(model, index):
    family, mode, _ = model._supplement_choice
    last = index == model.config.layers-1
    if mode.endswith('_main') and last:
        return list(range(4)) if family == 'JOINT_FFN' else [0], [0]
    if family in ('JOINT_FFN', 'INDEPENDENT_FFN', 'HC', 'MHC', 'GR'):
        return list(range(4)), list(range(4))
    return [0], [0]


@torch.no_grad()
def measure(model, dataset, *, windows=8, check=lambda: None):
    started = time.perf_counter(); rows = []
    family, mode, _ = model._supplement_choice
    device = model.embedding.weight.device
    if windows < 1 or len(dataset) < windows: raise ValueError('Diagnostic windows unavailable')
    with observational(model):
        for window in range(windows):
            check()
            ids = torch.as_tensor(np.asarray(dataset.window(window)[0], dtype=np.int64).copy(), device=device)[None]
            observed, handles = {}, []
            for index, layer in enumerate(model.layers):
                modules = [('attention_main', layer.output)]
                modules += [(f'attention_full_{i+1}', m) for i,m in enumerate(getattr(layer,'side_outputs',[]))]
                modules += [(f'ffn_delta_{i+1}', m) for i,m in enumerate(getattr(layer,'ffn_lora',[]))]
                if hasattr(layer,'joint_ffn'): modules += [('ffn',layer.joint_ffn)]
                else: modules += [('ffn_up',layer.ffns['0'].up),('ffn_down',layer.ffns['0'].down)]
                for name, module in modules:
                    key = (index, name)
                    def hook(_module, _inputs, output, key=key):
                        observed.setdefault(key, []).append(_summary(output))
                    handles.append(module.register_forward_hook(hook))
            try: out = model(ids, trace=True)
            finally:
                for handle in handles: handle.remove()
            if out.traces is None or len(out.traces) != model.config.layers:
                raise RuntimeError('Missing actual per-layer traces')
            layers = []
            for index, trace in enumerate(out.traces):
                maps = {name: {'calls':len(values), 'outputs':values} for (layer,name),values in observed.items() if layer==index}
                expected_names = {'attention_main'} | ({'ffn'} if hasattr(model.layers[index],'joint_ffn') else {'ffn_up','ffn_down'})
                if not expected_names.issubset(maps) or any(v['calls'] != 1 for v in maps.values()):
                    raise RuntimeError('Declared attention/FFN module call count changed')
                fields, streams, controllers = {}, {}, {}
                for key,value in trace.items():
                    if key in ('streams_before','streams_after_attention','streams_after','attention_updates','ffn_updates'):
                        z = value.detach().double(); slots = _slots(trace,key,z); finite_tree(z)
                        norm = z.norm(dim=-1); unit = z/norm.clamp_min(1e-30)[...,None]
                        streams[key] = {'slots': slots, 'shape': list(z.shape),
                            'rms': z.square().mean(-1).sqrt().mean((0,1)).cpu().tolist(),
                            'mean_norm': norm.mean((0,1)).cpu().tolist(),
                            'zero_norm_fraction': norm.eq(0).double().mean((0,1)).cpu().tolist(),
                            'cosine_mean': (unit@unit.transpose(-1,-2)).mean((0,1)).cpu().tolist()}
                    elif key in ('attention_controller','ffn_controller'):
                        controllers[key] = {n:_summary(v) for n,v in value.items() if isinstance(v,torch.Tensor)}
                    elif key in ('depth_weights','attnres_attention_weights','attnres_ffn_weights','attnres_final_weights'):
                        fields[key] = {**_summary(value), 'coordinate_mean': value.double().mean(tuple(range(value.ndim-1))).cpu().tolist()}
                    elif key == 'depth_sources': fields[key] = list(value)
                if family not in ('ATTNRES_FULL','DEPTH_ATTN'):
                    a, f = expected_output_slots(model,index)
                    if streams['attention_updates']['slots'] != a or streams['ffn_updates']['slots'] != f:
                        raise RuntimeError('Attention/FFN slot contract changed')
                    if mode.endswith('_main') and index==model.config.layers-1 and streams['streams_after']['slots'] != [0]:
                        raise RuntimeError('TC1 terminal side streams were not physically pruned')
                if family=='DEPTH_ATTN':
                    expected = list(range(0,index,max(1,model.config.layers//2)))+[index]
                    if fields.get('depth_sources') != expected: raise RuntimeError('DC1 fixed anchors changed')
                if family=='ATTNRES_FULL':
                    if fields['attnres_attention_weights']['shape'][-1] != 2*index+1 or fields['attnres_ffn_weights']['shape'][-1] != 2*index+2:
                        raise RuntimeError('Full AttnRes depth source inventory changed')
                layers.append({'layer':index,'streams':streams,'controllers':controllers,'depth':fields,'output_maps':maps})
            rows.append({'dev_window':window,'layers':layers}); del out
    if device.type=='cuda': torch.cuda.synchronize()
    return {'family':family,'mode':mode,'windows':rows,'seconds':time.perf_counter()-started,
            'execution':'actual eager trace and hooks; no backward; RNG/training restored',
            'cosine_zero_norm_convention':'zero has numerical cosine0, not orthogonality evidence',
            'claim':'descriptive values; no fixed role or causal mechanism inference'}
