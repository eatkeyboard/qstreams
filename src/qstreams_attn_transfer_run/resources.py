"""A distinct, explicit AT1 authorization and monotonic phase clock are mandatory."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time
from .identity import digest, file_sha, PROTOCOL_SHA
from .storage import read_json, write_json, utc


class ResourceGuard:
    def __init__(self, root: Path, authorization: Path, expected_sha: str,
                 *, source: str, plan_sha: str, phase: str) -> None:
        if file_sha(authorization) != expected_sha:
            raise RuntimeError('Authorization SHA differs')
        auth = read_json(authorization)
        if (auth.get('project') != 'qstreams-attn-transfer' or auth.get('phase') != phase or
            auth.get('approved') is not True or not auth.get('human_authorization') or
            auth.get('source') != source or auth.get('plan_sha256') != plan_sha or
            auth.get('protocol_sha256') != PROTOCOL_SHA or auth.get('F1_hours_transferred') != 0):
            raise RuntimeError('No matching explicit AT1 resource authorization')
        cap = auth.get('cap_hours')
        if type(cap) not in (int, float) or not 0 < cap < 1000:
            raise RuntimeError('Explicit finite AT1 cap required')
        self.root, self.authorization, self.cap_hours = root, expected_sha, float(cap)
        self.source, self.plan_sha, self.phase = source, plan_sha, phase
        self.path = root / f'{phase}-clock.json'
        self.started_monotonic = time.monotonic()
        if self.path.exists():
            clock = read_json(self.path)
            for key, value in [('source', source), ('authorization', expected_sha),
                               ('plan_sha256', plan_sha), ('cap_hours', cap), ('phase', phase)]:
                if clock.get(key) != value: raise RuntimeError('Existing clock binding changed')
        else:
            clock = {'phase': phase, 'source': source, 'authorization': expected_sha,
                'plan_sha256': plan_sha, 'cap_hours': cap, 'start': utc(),
                'no_idle_exclusions': True, 'F1_hours_transferred': 0}
            write_json(self.path, clock, exclusive=True)
        self.start = datetime.fromisoformat(clock['start'])
        self.initial_elapsed = (datetime.now(timezone.utc)-self.start).total_seconds()
        if self.initial_elapsed < 0:
            raise RuntimeError('Clock moved before original AT1 start')
        self.check()

    def check(self, *_args: object, reserve_seconds: float = 0) -> None:
        wall = (datetime.now(timezone.utc)-self.start).total_seconds()
        monotonic = self.initial_elapsed + time.monotonic()-self.started_monotonic
        if max(wall, monotonic) + reserve_seconds >= self.cap_hours * 3600:
            raise RuntimeError('AT1 phase cap exhausted; preserve evidence, no automatic extension')

    def remaining_seconds(self) -> float:
        elapsed = max((datetime.now(timezone.utc)-self.start).total_seconds(),
                      self.initial_elapsed + time.monotonic()-self.started_monotonic)
        return self.cap_hours * 3600-elapsed
