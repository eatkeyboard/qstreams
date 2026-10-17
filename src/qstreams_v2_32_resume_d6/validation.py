"""D6 execution-only tolerance amendment. Original and amended metrics coexist."""
from dataclasses import asdict, replace
import torch
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.config import protocol
from qstreams_v2_32.numerical_helpers import tensor_errors, gradient_errors, ce_errors, _window_ce
from qstreams_v2_32.backend import backend_receipt
from qstreams_v2_32.compile_guard import compilation_guard
from qstreams_v2_32.validation import CandidateRejected
from qstreams_v2_32_logging.evidence import record
from .policy import POLICY, execution_limits, reclassify


class ExplainedRejection(CandidateRejected):
    def __init__(self, message, reason_code):
        self.reason_code = reason_code
        super().__init__(message)


def comparison_summary(gradient, limits):
    rows = gradient['parameters']
    failures = {n: {**r, 'allowed_delta_norm': limits['gradient_relative'] * r['reference_norm']
                   + limits['gradient_absolute_sqrt_n'] * r['elements'] ** .5}
                for n, r in rows.items() if r['bound_ratio'] > 1}
    worst = max(rows, key=lambda n: rows[n]['bound_ratio'])
    return {'whole_model_relative_l2': gradient['whole_model_relative_l2'],
            'whole_model_limit': limits['gradient_global_relative_l2'],
            'whole_model_passed': gradient['whole_model_relative_l2'] <= limits['gradient_global_relative_l2'],
            'tensor_exceedance_count': len(failures), 'exceeding_tensors': failures,
            'worst_tensor': worst, 'maximum_bound_ratio': gradient['maximum_bound_ratio'],
            'passed': gradient['passed']}


def execution_check(model, x, y, check=lambda: None):
    # Order and arithmetic deliberately match the frozen original validation.py.
    model.train(); check()
    record('execution_start', runtime=asdict(model.runtime), variant=str(model.variant),
           model=asdict(model.config), input_shape=list(x.shape), target_shape=list(y.shape),
           dtype=str(model.embedding.weight.dtype), device=str(x.device), torch=torch.__version__)

    def gradient(m, label):
        record(label + '_start')
        m.zero_grad(set_to_none=True)
        with compilation_guard(m.runtime.compiled):
            loss = m.loss(x, y).loss; loss.backward()
        g = {n: p.grad.detach().cpu().clone() for n, p in m.named_parameters() if p.grad is not None}
        nonfinite = [n for n, v in g.items() if not bool(torch.isfinite(v).all())]
        value = float(loss.detach())
        record(label + '_measured', loss=value, tensors=len(g), elements=sum(v.numel() for v in g.values()),
               missing_gradients=[n for n, p in m.named_parameters() if p.grad is None],
               nonfinite_gradients=nonfinite, loss_finite=bool(torch.isfinite(loss)))
        if not bool(torch.isfinite(loss)) or nonfinite:
            raise FloatingPointError('Nonfinite execution-check loss or gradients: ' + ', '.join(nonfinite[:20]))
        return value, g

    first, g = gradient(model, 'gradient_first'); check()
    second, h = gradient(model, 'gradient_repeat')
    repeated = first == second and g.keys() == h.keys() and all(torch.equal(g[k], h[k]) for k in g)
    record('gradient_repeat_comparison', passed=repeated, first_loss=first, repeated_loss=second,
           missing=sorted(g.keys() - h.keys()), unexpected=sorted(h.keys() - g.keys()),
           differing_tensors=[n for n in g.keys() & h.keys() if not torch.equal(g[n], h[n])])
    del h
    if not repeated:
        raise ExplainedRejection('Identical-input repeated loss/gradients differ', 'gradient_repeat')
    reference = Decoder(model.config, model.variant, 19, replace(model.runtime, compiled=False)).to(x.device)
    reference.load_state_dict(model.state_dict())
    refce, refg = gradient(reference, 'gradient_eager')
    settings = protocol()['audits']
    limits = execution_limits(settings['gpu_bf16'])
    record('gradient_comparison_start', limits=limits, original_limits=settings['gpu_bf16'], strict_limits=settings['cpu_fp32'], amendment=POLICY['version'])
    original_gradient = gradient_errors(g, refg, settings['gpu_bf16'], settings['cpu_fp32'])
    gradient_result = reclassify(original_gradient)
    summary = comparison_summary(gradient_result, limits)
    record('gradient_comparison', compiled_loss=first, eager_loss=refce,
           summary=summary, gradients=gradient_result, limits=limits, original_gradients=original_gradient,
           original_summary=comparison_summary(original_gradient, settings['gpu_bf16']))
    del g, refg
    rows = []; model.eval(); reference.eval()
    with torch.no_grad():
        for count in sorted({1, min(8, len(x)), len(x)}):
            check(); ids = x[:count]; target = y[:count].cpu()
            record('inference_start', batch=count)
            with compilation_guard(model.runtime.compiled): full = model(ids, return_logits=True).logits.cpu()
            record('inference_full', batch=count)
            repeat = model(ids, return_logits=True).logits.cpu()
            modified = ids.clone(); middle = ids.shape[1] // 2
            modified[:, middle:] = (modified[:, middle:] + 13) % model.config.vocab
            future = model(modified, return_logits=True).logits[:, :middle].cpu()
            ref = reference(ids, return_logits=True).logits.cpu()
            causal = torch.equal(future, full[:, :middle]); exact = torch.equal(full, repeat)
            record('inference_properties', batch=count, repeat_exact=exact, causality_exact=causal)
            errors = tensor_errors(full, ref, **settings['cpu_fp32'])
            ce = ce_errors(_window_ce(full, target), _window_ce(ref, target), settings['gpu_bf16']['mean_CE_abs'])
            row = {'batch': count, 'repeat_exact': exact, 'causality_exact': causal, 'logits': errors, 'CE': ce}
            record('inference_comparison', **row, limits=settings['gpu_bf16'])
            if not causal or not exact:
                raise ExplainedRejection('Repeated inference or future-prefix causality differs', 'inference_repeat_or_causality')
            if errors['logits_relative_l2'] > settings['gpu_bf16']['logits_relative_l2'] or not ce['passed']:
                raise ExplainedRejection('Execution differs from trusted same-precision eager reference', 'inference_numerical')
            rows.append(row)
    del reference
    if not gradient_result['passed']:
        raise ExplainedRejection(
            'Compiled backward differs from trusted same-precision eager: '
            f"global={summary['whole_model_relative_l2']:.9g}/{summary['whole_model_limit']:.9g}; "
            f"tensor_exceedances={summary['tensor_exceedance_count']}; worst={summary['worst_tensor']}; "
            f"bound_ratio={summary['maximum_bound_ratio']:.9g}", 'gradient_vs_eager')
    model.train(); model.zero_grad(set_to_none=True)
    record('training_backend_start')
    backend = backend_receipt(model, x, y)
    result = {'passed': True, 'repeated_gradients_exact': True, 'loss': first, 'eager_loss': refce,
              'gradients_vs_eager': gradient_result, 'inference': rows, 'backend': backend,
              'original_gradients_vs_eager': original_gradient, 'execution_tolerance_policy': POLICY,
              'original_execution_gradient_passed': original_gradient['passed']}
    record('execution_complete', passed=True, backend=backend)
    return result
