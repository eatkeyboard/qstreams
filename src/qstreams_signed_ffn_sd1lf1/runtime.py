"""Explicit, separately approved loading-only continuation of immutable SD1."""
import hashlib
import json
from pathlib import Path
from types import FunctionType
from qstreams_signed_ffn_v1 import execution, guards
from .loader import load_model

ORIGINAL_VALIDATE=guards.validate_authorization


def validate_authorization(plan_path,auth_path,phase,at=None):
    plan,auth,elapsed=ORIGINAL_VALIDATE(plan_path,auth_path,phase,at)
    repair=auth.get('loading_repair',{})
    if repair.get('version')!='sd1-lf1' or repair.get('approved') is not True:
        raise PermissionError('Explicit loading-only continuation approval required')
    if auth['started_at_utc']!=repair.get('original_started_at_utc') or auth['cap_hours']!=5:
        raise PermissionError('Original SD1 clock/cap must be preserved')
    repo=Path(__file__).resolve().parents[2]
    files=repair.get('source_files',{})
    if not files or 'src/qstreams_signed_ffn_sd1lf1/loader.py' not in files:
        raise PermissionError('Loading repair dependencies must be bound')
    for name,h in files.items():
        p=repo/name
        if repo not in p.resolve().parents or hashlib.sha256(p.read_bytes()).hexdigest()!=h:
            raise RuntimeError('Loading repair source changed: '+name)
    return plan,auth,elapsed


def rebound_execute():
    original=execution.execute
    constants=original.__code__.co_consts
    if constants.count('qstreams_signed_ffn_v1')!=1:
        raise RuntimeError('Unexpected original worker dispatch')
    # Keep original control flow and scientific code; children use this same
    # explicit loader entry, not the failed original checkpoint reader.
    code=original.__code__.replace(co_consts=tuple(
        'qstreams_signed_ffn_sd1lf1' if x=='qstreams_signed_ffn_v1' else x for x in constants))
    fn=FunctionType(code,original.__globals__,original.__name__,original.__defaults__,original.__closure__)
    fn.__kwdefaults__=original.__kwdefaults__
    return fn


def install():
    # Only called by the independently authorized new CLI process.
    execute=rebound_execute()
    execution.validate_authorization=validate_authorization
    execution.load_model=load_model
    execution.execute=execute
