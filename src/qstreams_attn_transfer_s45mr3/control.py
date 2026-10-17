"""MR3: one allocator-qualified candidate; no retry, then missing full-dev costs."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import time
import traceback
from qstreams_attn_transfer_s45mr2_run import control as previous
from qstreams_attn_transfer_s45mr1 import runtime as mr1
from qstreams_attn_transfer_supplement_run.storage import read_json, write_json, writer, utc
from qstreams_attn_transfer_supplement_run.identity import file_sha
from qstreams_attn_transfer_supplement_run.plan import qualification_plan
from . import runtime as r

MR2_AUTH = '88580194b247650b89798fd8a7a105a3eeda5f6bf892684a4ad0fd5300af5a74'
OLD_SOURCE, PLAN = previous.OLD_SOURCE, previous.PLAN

def guard(root, authorization, expected_sha):
    r.APPROVED.set(None)
    if file_sha(authorization) != expected_sha: raise RuntimeError('MR3 approval SHA changed')
    a = read_json(authorization)
    if (a.get('approved') is not True or a.get('human_authorization') != '测试一下' or
            a.get('project') != 'qstreams-s45mr3' or a.get('source') != r.manifest()['sha256'] or
            a.get('policy') != r.policy() or a.get('MR2_authorization_sha256') != MR2_AUTH or
            a.get('replacement_indices') != [7] or a.get('candidate_seconds') != 600 or a.get('full_dev_seconds') != 2400 or
            a.get('cap_hours') != 205 or a.get('phase_cap_hours') != 15 or
            a.get('phase_start') != '2026-10-08T02:29:13.706115+00:00' or
            a.get('allocated_bytes') != 28*2**30 or a.get('reserved_bytes') != 30*2**30 or
            a.get('automatic_train45_authorized') is not False or a.get('automatic_retry') is not False):
        raise RuntimeError('No matching explicit MR3 allocator approval')
    old = read_json(Path(a['MR2_authorization']))
    for key in ('old_root','MR1_root','old_source','plan_sha256','data_binding_sha256'):
        if a[key] != old[key]: raise RuntimeError('Bound MR2 input changed: '+key)
    g = previous.guard(root,Path(a['MR2_authorization']),MR2_AUTH)
    if (Path(a['MR2_root'])/'writer.lock').exists(): raise RuntimeError('MR2 writer still active')
    for name,h in a['MR2_fixed_inputs'].items():
        if file_sha(Path(a['MR2_root'])/name) != h: raise RuntimeError('MR2 receipt changed: '+name)
    r.APPROVED.set(expected_sha)
    return g

class AllocatorContext(previous.FailureContext):
    def __init__(self, folder):
        super().__init__(); self.folder = folder

    def train(self, *args, **kwargs):
        value = super().train(*args, **kwargs)
        # First warmup step is outside the three timed repeats. No trace hooks,
        # allocator reconfiguration, empty_cache, or extra peak resets.
        if self.train_calls == 1:
            write_json(self.folder/'allocator-first-step.json',r.allocator_receipt(),exclusive=True)
        return value

    def snapshot(self):
        value = super().snapshot()
        try: value['allocator'] = r.allocator_receipt(require_expandable=False)
        except Exception as exc: value['allocator_probe_error'] = repr(exc)
        return value

    def write(self, path, value, **kwargs):
        if Path(path).name == 'result.json' and value.get('status') in ('passed','finite_numerical_failure'):
            write_json(Path(path).parent/'allocator-final.json',r.allocator_receipt(),exclusive=True)
        return super().write(path,value,**kwargs)

def candidate(root, authorization, auth_sha, binding, index):
    if index != 7: raise RuntimeError('Only one Full AttnRes allocator candidate may run')
    r.require_environment(index)
    folder = root/'qualification'/qualification_plan()['jobs'][index]['job_key']
    function = mr1.bind_function(previous.candidate, guard=guard, r=r,
                                FailureContext=lambda:AllocatorContext(folder))
    return function(root,authorization,auth_sha,binding,index)

def effective(root, a):
    rows = mr1.bind_function(previous.effective,r=r)(root,a)
    return [{**row,'MR3_allocator':i==7} for i,row in enumerate(rows)]

def full_dev(root, authorization, auth_sha, binding, index):
    r.require_environment(index)
    def save(path,value,**kwargs):
        if Path(path).name == 'cost.json':
            allocator = r.allocator_receipt(require_expandable=index==7)
            if index != 7 and allocator['settings'].get('expandable_segments') is not False:
                raise RuntimeError('Reused condition unexpectedly changed its allocator')
            write_json(Path(path).parent/'allocator.json',allocator,exclusive=True)
            value = {**value,'MR3_allocator':index==7,'allocator_backend':allocator['backend'],
                     'expandable_segments':allocator['settings'].get('expandable_segments')}
        return write_json(path,value,**kwargs)
    function = mr1.bind_function(previous.full_dev,guard=guard,r=r,effective=effective,write_json=save)
    return function(root,authorization,auth_sha,binding,index)

def _worker(action,root,auth,auth_sha,binding,index,g):
    timeout = min(600 if action=='candidate' else 2400,g.remaining_seconds())
    env = r.environment_for(index,os.environ)
    command = [sys.executable,'-B','-m','qstreams_attn_transfer_s45mr3',action,
        '--root',str(root),'--authorization',str(auth),'--authorization-sha',auth_sha,
        '--binding',str(binding),'--index',str(index)]
    write_json(root/'active.json',{'action':action,'index':index,'at':utc(),'timeout_seconds':timeout,
        'allocator_environment':{k:env.get(k) for k in r.ENV_KEYS}})
    with (root/f'{action}-{index:02d}.log').open('xb') as log:
        result = subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
    if result.returncode: raise RuntimeError(f'MR3 worker failed {action}/{index}; no retry')

def control(root,auth,auth_sha,binding):
    g = guard(root,auth,auth_sha); a = read_json(auth)
    r.environment_for(0,os.environ)
    if (root/'control-start.json').exists(): raise FileExistsError('MR3 already dispatched')
    with writer(root,'s45mr3-qualification'):
        write_json(root/'control-start.json',{'at':utc(),'source':r.manifest(),'authorization_sha256':auth_sha,
            'replacements':[7],'allocator_policy':r.policy()},exclusive=True)
        try:
            g.check(); _worker('candidate',root,auth,auth_sha,binding,7,g)
            rows = effective(root,a)
            write_json(root/'qualification-summary.json',{'receipts':rows,'micro_batch':32,'at':utc(),
                'original_failures_preserved':True,'automatic_train45_authorized':False},exclusive=True)
            for index in range(15):
                g.check(); _worker('full-dev',root,auth,auth_sha,binding,index,g)
                rows[index] = {**rows[index],'full_dev_seconds':read_json(root/'full-dev'/rows[index]['job_key']/'cost.json')['seconds']}
            final = {'at':utc(),'status':'qualification_and_measured_cost_inputs_complete','receipts':rows,
                'micro_batch':32,'source':r.manifest()['sha256'],'authorization_sha256':auth_sha,
                'qualification_elapsed_hours':(time.time()-g.start.timestamp())/3600,'automatic_train45_authorized':False}
            write_json(root/'qualification-cost-inputs.json',final,exclusive=True)
            return final
        except BaseException as exc:
            write_json(root/'controller-stop.json',{'at':utc(),'error':type(exc).__name__+': '+str(exc),
                'traceback':traceback.format_exc(),'automatic_retry':False},exclusive=True)
            raise

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['control','candidate','full-dev'])
    for field in ('root','authorization','binding'):parser.add_argument('--'+field,type=Path,required=True)
    parser.add_argument('--authorization-sha',required=True);parser.add_argument('--index',type=int)
    args=parser.parse_args()
    if args.action=='control':control(args.root,args.authorization,args.authorization_sha,args.binding)
    elif args.action=='candidate':candidate(args.root,args.authorization,args.authorization_sha,args.binding,args.index)
    else:full_dev(args.root,args.authorization,args.authorization_sha,args.binding,args.index)
