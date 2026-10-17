"""Bound source download and fresh test construction, after resource authorization."""
from pathlib import Path
from .common import TARGETS, save, sha, verify_plan
from .data import Document, audit_test, build_test, exclusion_index

def prepare(plan, output, cache, guard):
    verify_plan(plan)
    guard.check('prepare-data')
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq
    output, cache = Path(output), Path(cache)
    output.mkdir(parents=True, exist_ok=False)
    config = plan['data']
    ex = output / 'excluded.sqlite'
    exclusions = exclusion_index(ex, config['exclusions'], lambda: guard.check('exclusions'))
    tokenizer_paths = {}
    for name, expected in config['tokenizer_files'].items():
        guard.check('tokenizer')
        path = Path(hf_hub_download(config['tokenizer'], name, revision=config['tokenizer_revision'], cache_dir=str(cache)))
        if sha(path) != expected:
            raise RuntimeError('Pinned tokenizer changed')
        tokenizer_paths[name] = path
    tokenizer = Tokenizer.from_file(str(tokenizer_paths['tokenizer.json']))
    provenance = {'plan_sha256': plan['sha256'], 'dataset': config['dataset'],
                  'data_revision': config['data_revision'], 'tokenizer_revision': config['tokenizer_revision'],
                  'shard_order': config['shard_order'], 'exclusions': exclusions, 'source_files_used': {}}
    def documents():
        for name in config['shard_order']:
            guard.check('source')
            path = Path(hf_hub_download(config['dataset'], name, repo_type='dataset',
                                       revision=config['data_revision'], cache_dir=str(cache)))
            spec = config['source_files'][name]
            if path.stat().st_size != spec['bytes'] or sha(path) != spec['sha256']:
                raise RuntimeError('Pinned corpus source changed')
            provenance['source_files_used'][name] = spec
            row = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=['text']):
                guard.check('source-rows')
                for text in batch.column(0).to_pylist():
                    yield Document(text, name, row)
                    row += 1
    result = build_test(output / 'test-data', documents(),
                        lambda text: tokenizer.encode(text, add_special_tokens=False).ids,
                        ex, provenance=provenance, targets=TARGETS, check=lambda: guard.check('test-build'))
    review = audit_test(output / 'test-data', ex)
    save(output / 'data-build-review.json', review)
    return result
