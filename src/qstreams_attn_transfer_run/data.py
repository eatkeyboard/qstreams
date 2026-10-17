"""Read only explicitly bound train/dev shards; no test, download, or old weights."""
from __future__ import annotations
from pathlib import Path
from qstreams_v2_32.data import TokenDataset
from .identity import file_sha, digest
from .storage import read_json


def validate_binding(path: Path) -> dict:
    binding = read_json(path)
    if binding.get('splits') != ['train', 'dev'] or binding.get('verified_twice') is not True:
        raise RuntimeError('Previously twice-verified train/dev identities required')
    directory = Path(binding['directory']).resolve()
    if file_sha(directory/'manifest.json') != binding['manifest_file_sha256']:
        raise RuntimeError('Bound data manifest changed')
    manifest = read_json(directory/'manifest.json')
    required = {f'{split}/{s["file"]}' for split in ('train', 'dev')
                for s in manifest['splits'][split]['shards']}
    if set(binding['files']) != required:
        raise RuntimeError('Train/dev shard inventory differs')
    for relative, row in binding['files'].items():
        raw_path = directory/relative
        shard = raw_path.resolve()
        if directory not in shard.parents or raw_path.is_symlink():
            raise RuntimeError('Data shard path escaped binding')
        st = shard.stat()
        if st.st_size != row['size'] or st.st_mtime_ns != row['mtime_ns']:
            raise RuntimeError('Data shard stat changed; stop, do not re-read automatically')
        split, filename = relative.split('/')
        expected = next(s['sha256'] for s in manifest['splits'][split]['shards'] if s['file'] == filename)
        if row['sha256'] != expected or not row.get('prior_double_sha_receipt'):
            raise RuntimeError('Missing prior data SHA provenance')
    return {'binding_file_sha256': file_sha(path), 'manifest_file_sha256': binding['manifest_file_sha256'],
            'files': binding['files'], 'directory': str(directory), 'splits': ['train', 'dev']}


def dataset(binding: dict, split: str, targets: int) -> TokenDataset:
    if split not in ('train', 'dev'):
        raise PermissionError('AT1 permits only train/dev')
    return TokenDataset(Path(binding['directory']), split, targets, context=1024)
