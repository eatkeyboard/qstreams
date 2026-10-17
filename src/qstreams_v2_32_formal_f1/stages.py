"""Formal-only orchestration; model, training, audit and evaluation formulas are reused."""
from pathlib import Path
from qstreams_v2_32.artifacts import read_json, atomic_json, require_disk, stage, Ledger, utc
from qstreams_v2_32.config import BY_KEY, FORMAL_TOKENS, formal_order
from qstreams_v2_32.workflow import formal_directory
from .resource import require_frozen, complete_quote, data_stat_check, start_formal, remaining_training_seconds


def preflight(root):
    from qstreams_v2_32.audits import require_cpu, require_gpu
    require_frozen(root); require_cpu(root); env = require_gpu()
    data_stat_check(root); require_disk(root)
    return env


def train_formal(root, *, resume=False):
    root = Path(root); f = require_frozen(root); preflight(root); q = complete_quote(root)
    expected = read_json(root/'quote.json')['formal_checkpoints_cloud_bytes']
    existing = sum(p.stat().st_size for p in (root/'formal').rglob('*.pt')) if (root/'formal').exists() else 0
    require_disk(root, max(0,expected-existing))
    with stage(root,'formal-train'):
        start_formal(root); ledger = Ledger(root,'formal'); ledger.check('train')
        from qstreams_v2_32.jobs import run_job
        order = formal_order()
        for index, row in enumerate(order):
            c = BY_KEY[row['condition']]; item = f['conditions'][c.key]
            remaining = remaining_training_seconds(q,order[index:])
            ledger.affordability(remaining)
            d = formal_directory(root,row)
            args = {'phase':'formal', 'mode':'train', 'condition':c.key, 'runtime':item['runtime'],
                'lr':item['lr'], 'tokens':FORMAL_TOKENS, 'seed':row['seed'],
                'run_directory':d.relative_to(root).as_posix(), 'remaining_seconds':remaining,
                'step_seconds':item['performance']['budget_step_seconds'],
                'expected_backend':item['backend'], 'resume':resume}
            run_job(root,f"formal-{row['seed']}-{c.key}",args)
        atomic_json(root/'formal-completion.json',{'status':'complete','runs':39,'freeze':f['sha256'],'at':utc()})
    return {'status':'complete','runs':39}
