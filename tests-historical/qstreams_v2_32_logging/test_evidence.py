import json
import math
import os
from pathlib import Path
from unittest.mock import patch
import pytest
from qstreams_v2_32_logging import evidence as e


def test_atomic_nan_and_evidence_identity(tmp_path):
    j=e.Journal(tmp_path/'attempt', {'condition':'gated'})
    j.record('measured', loss=float('nan'), finite=False)
    j.finish('failed')
    s=json.loads(j.path.read_text())
    assert s['status']=='failed'
    for row in s['events']:
        assert e.sha(j.directory/row['path'])==row['sha256']
    row=json.loads((j.directory/s['events'][1]['path']).read_text())
    assert row['loss']=={'nonfinite':'nan'}
    assert not list(j.directory.glob('*.tmp'))
    with pytest.raises(FileExistsError):e.Journal(j.directory,{})


def test_logging_failure_keeps_original_error(tmp_path,capsys):
    j=e.Journal(tmp_path/'attempt',{})
    original=ValueError('scientific mismatch')
    with patch.object(e,'atomic',side_effect=OSError('disk full')):
        j.failed(original)
    outputs=[json.loads(line) for line in capsys.readouterr().err.splitlines()]
    out=next(row for row in outputs if 'exception' in row['original'])
    assert out['event']=='diagnostic_write_failure'
    assert out['original']['exception']['message']=='scientific mismatch'
    assert 'disk full' in out['logging_error']


def test_atomic_failure_preserves_previous_snapshot(tmp_path):
    p=tmp_path/'state.json';e.atomic(p,{'old':True})
    with patch.object(e.os,'replace',side_effect=OSError('replace blocked')):
        with pytest.raises(OSError):e.atomic(p,{'new':True})
    assert json.loads(p.read_text())=={'old':True}
    assert not list(tmp_path.glob('*.tmp'))


def test_exception_chain_is_saved():
    try:
        try:raise ValueError('low level')
        except ValueError as cause:raise RuntimeError('worker failed') from cause
    except RuntimeError as exc:
        result=e.exception_record(exc)
    assert [r['type'] for r in result['chain']]==['RuntimeError','ValueError']
    assert 'low level' in result['traceback']


def test_tensors_are_not_accidentally_dumped(tmp_path):
    import torch
    with pytest.raises(TypeError):e.atomic(tmp_path/'bad.json',{'weight':torch.zeros(3)})
    assert not (tmp_path/'bad.json').exists()


def test_failed_metric_write_falls_back_with_the_actual_metric(tmp_path,capsys):
    j=e.Journal(tmp_path/'attempt',{})
    with patch.object(e,'atomic',side_effect=OSError('disk full')):
        with pytest.raises(OSError):j.record('gradient_comparison',global_error=.00725,worst_tensor='gate.bias')
    row=json.loads(capsys.readouterr().err)
    assert row['original']['attempted_event']['worst_tensor']=='gate.bias'
    assert row['original']['attempted_event']['global_error']==.00725
