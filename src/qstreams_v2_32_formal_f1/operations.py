"""Worker operations; no legacy scheduler or scientific-module imports."""
from dataclasses import asdict,replace
from pathlib import Path
import os,time
import numpy as np
import torch
from qstreams_v2_32.artifacts import atomic_json,atomic_checkpoint,load_checkpoint,file_hash,read_json,Ledger,source_manifest
from qstreams_v2_32.config import BY_KEY,RuntimeConfig,TrainConfig,DEV_TARGETS,PILOT_TOKENS,FORMAL_TOKENS,digest,protocol
from qstreams_v2_32.data import TokenDataset,BatchStream
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.training import configure_numerics,run_training,score,eager_evaluation,optimizer_for,train_step
from qstreams_v2_32.profiling import measure,inference_benchmark
from qstreams_v2_32.validation import execution_check,inference_backend
from qstreams_v2_32.backend import backend_receipt
from qstreams_v2_32.diagnostics import mechanism

def checkpoint(root,relative):
    p=(root/relative).resolve()
    if root.resolve() not in p.parents:raise RuntimeError('Checkpoint path outside this v2 artifact root')
    return load_checkpoint(p)

def backend_comparable(row):
    return {k:row[k] for k in ('operators','compiled','precision','head_precision','deterministic')}

def validate_checkpoint_identity(root,state,condition,seed):
    from qstreams_v2_32.workflow import identity
    recorded=state.get('identity',{})
    if (recorded.get('source')!=source_manifest()['sha256'] or recorded.get('protocol')!=digest(protocol()) or
        recorded.get('model')!=asdict(condition.model_config()) or recorded.get('train',{}).get('seed')!=seed or
        recorded.get('train',{}).get('variant')!=condition.variant or recorded.get('workflow')!=identity(root)):
        raise RuntimeError('Checkpoint does not belong to this source/data/condition/seed')

from qstreams_v2_32_depth_runner.measurement import training_callback
from qstreams_v2_32_resume_d6.validation import execution_check


def dispatch(root,args):
    from qstreams_v2_32_formal_f1.resource import require_frozen
    require_frozen(root)
    if args.get('phase') != 'formal' or args['mode'] not in ('train','validate','audit','evaluate','inference','gate-diagnostic'):
        raise PermissionError('F1 only dispatches the authorized formal matrix')
    mode=args['mode'];condition=BY_KEY[args['condition']];config=condition.model_config()
    formal=args.get('phase')=='formal';ledger=Ledger(root,'formal' if formal else 'development')
    check=lambda:ledger.check('train' if mode=='train' else 'evaluate')
    check()
    runtime=RuntimeConfig(**args['runtime']);configure_numerics(args.get('seed',19),'cuda')
    state=checkpoint(root,args['checkpoint']) if args.get('checkpoint') else None
    if state is not None:validate_checkpoint_identity(root,state,condition,args.get('seed',19))
    if mode=='profile':
        return measure(root,condition,runtime,state=None if state is None else state['model'],
                       warmup=args['warmup'],steps=args['steps'],repeats=args['repeats'],check=check,validate=args.get('validate',False))
    data=TokenDataset(root/'data','dev',DEV_TARGETS)
    if mode=='train':
        run=root/args['run_directory']
        def observed_backend(model,x,y):
            actual=backend_receipt(model,x,y)
            if args.get('expected_backend') and backend_comparable(actual)!=backend_comparable(args['expected_backend']):
                raise RuntimeError('Frozen training attention backend changed')
            return actual
        def affordability(step):
            check()
            if args.get('remaining_seconds') is not None:
                remaining=max(0,args['remaining_seconds']-step*args.get('step_seconds',0))
                ledger.affordability(remaining)
        return run_training(root,run,TrainConfig(variant=condition.variant,seed=args.get('seed',19),lr=args['lr'],
                            nominal_tokens=args['tokens']),runtime,model_config=config,ledger=ledger,
                            phase='train' if formal else 'development',resume=args.get('resume',False),
                            model_only_final=not formal,branch_check=not formal,
                            mechanism=training_callback(data,check=check,snapshot_kind='formal_training'),
                            affordability=affordability,backend_check=observed_backend)
    if state is None:raise ValueError('This operation requires a verified checkpoint')
    model=Decoder(config,condition.variant,args.get('seed',19),runtime).cuda();model.load_state_dict(state['model'])
    if mode=='validate':
        started=time.perf_counter()
        train=TokenDataset(root/'data','train',128*32768);x,y,_=BatchStream(train,19,32)._read(0)
        result=execution_check(model,x.token_ids[:runtime.micro_batch].cuda(),y.token_ids[:runtime.micro_batch].cuda(),check)
        result['inference_backends']=inference_backend(model,x.token_ids[:1].cuda())
        result['seconds']=time.perf_counter()-started;return result
    if mode=='audit':
        from qstreams_v2_32.full_numerical import run_numerical_audit
        del model;torch.cuda.empty_cache()
        return run_numerical_audit(config,condition.variant,state['model'],runtime,data,root/args['receipt'],
                    weights_kind='final' if formal else 'development',
                    checkpoint_identity={'sha256':read_json((root/args['checkpoint']).with_suffix('.sha256.json'))['sha256'],
                                         'condition':condition.key,'seed':args.get('seed',19)},check=check)
    if mode=='overhead':return overhead(root,model,data,args,check)
    if mode=='evaluate':
        from qstreams_v2_32.workflow import require_evaluation_admission
        from qstreams_v2_32.holdout import HoldoutDataset
        require_evaluation_admission(root)
        from qstreams_v2_32.config import FINAL_TARGETS
        target=TokenDataset(root/'data','dev',FINAL_TARGETS) if args['split']=='dev' else HoldoutDataset(root)
        with eager_evaluation(model):result=score(model,BatchStream(target,0,1,shuffle=False),ledger=ledger,collect=True)
        output=root/args['receipt'];output.parent.mkdir(parents=True,exist_ok=True)
        arrays=output.with_suffix('.npz')
        np.savez(arrays,sample_ce=result.pop('sample_ce'),window_ids=result.pop('window_ids'))
        result.update(split=args['split'],arrays_sha256=file_hash(arrays),execution='eager',micro_batch=1,
                      checkpoint_sha256=read_json((root/args['checkpoint']).with_suffix('.sha256.json'))['sha256'])
        atomic_json(output,result);return result
    if mode=='inference':return inference_benchmark(model,data,check=check)
    if mode=='gate-diagnostic':
        from qstreams_v2_32.diagnostics import gate_diagnostic
        return gate_diagnostic(model,data,root/args['receipt'],check=check)
    raise ValueError('Unknown v2 worker operation')
