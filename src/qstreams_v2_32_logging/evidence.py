"""Durable, bounded metadata for failures, including failures while logging."""
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

CURRENT = ContextVar('qstreams_d4_evidence', default=None)


def utc():
    return datetime.now(timezone.utc).isoformat()


def safe(value):
    # Do not silently JSON-serialize tensors/weights, or allow invalid NaN JSON.
    if isinstance(value, float) and not math.isfinite(value):
        return {'nonfinite': repr(value)}
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (bool, str, int, float)):
        return value
    raise TypeError(f'Unsupported diagnostic metadata type: {type(value).__name__}')


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    try:
        with tmp.open('x', encoding='utf-8', newline='\n') as f:
            json.dump(safe(value), f, ensure_ascii=True, allow_nan=False, indent=2)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exception_record(exc):
    chain = []; seen = set(); current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append({'type': type(current).__name__, 'message': str(current),
                      'reason_code': getattr(current, 'reason_code', None)})
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return {'type': type(exc).__name__, 'message': str(exc), 'chain': chain,
            'traceback': ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))}


def fallback_stderr(error, record):
    # If disk-full/permission failures prevent JSON, retain both errors in the
    # already-open worker log. Never swallow the original scientific exception.
    try:
        print(json.dumps({'event': 'diagnostic_write_failure', 'logging_error': repr(error),
                          'original': safe(record)}, ensure_ascii=True), file=sys.stderr, flush=True)
    except BaseException:
        # There is no durable destination if both disk and stderr fail. Do not
        # replace the original scientific exception with the fallback failure.
        pass


class Journal:
    def __init__(self, directory, context):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.context = safe(context)
        self.rows = []; self.stage = 'created'; self.status = 'running'
        self.record('created', context=self.context)

    @property
    def path(self):
        return self.directory / 'state.json'

    def record(self, stage, **values):
        row = {'sequence': len(self.rows), 'at': utc(), 'stage': stage,
               'pid': os.getpid(), **safe(values)}
        part = self.directory / f'{len(self.rows):03d}-{stage.replace("/", "_")}.json'
        try:
            atomic(part, row)
            self.stage = stage
            self.rows.append({'stage': stage, 'path': part.name, 'sha256': sha(part)})
            atomic(self.path, {'status': self.status, 'last_stage': stage, 'context': self.context,
                               'at': utc(), 'pid': os.getpid(), 'events': self.rows})
        except BaseException as exc:
            fallback_stderr(exc, {'last_good_stage': self.stage, 'attempted_event': row})
            raise
        return row

    def finish(self, status, **values):
        self.status = status
        self.record('terminal', status=status, **values)

    def failed(self, exc):
        original = exception_record(exc)
        last_stage = self.stage
        try:
            self.finish('failed', failed_stage=last_stage, exception=original)
        except BaseException as logging_error:
            fallback_stderr(logging_error, {'failed_stage': last_stage, 'exception': original})


def record(stage, **values):
    journal = CURRENT.get()
    if journal is not None:
        return journal.record(stage, **values)


def reference(journal):
    if journal is None:
        return None
    return {'path': str(journal.path), 'sha256': sha(journal.path),
            'last_stage': journal.stage, 'status': journal.status}
