"""New document-disjoint test. Historical token bodies are never opened here."""
from pathlib import Path
import hashlib
import re
import sqlite3
import numpy as np
from qstreams_v2_32.data import Document, TokenDataset, TokenWriter, normalized_hash
from .common import VERSION, TARGETS, digest, read, safe_child, save, sha

def source_order(names):
    return sorted(names, key=lambda n: digest([20261013, VERSION, 'test-shard-order', n]))

def exclusion_index(destination, inputs, check=lambda: None):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Preserve prior test preparation')
    destination.parent.mkdir(parents=True, exist_ok=True)
    out = sqlite3.connect(destination)
    out.execute('CREATE TABLE excluded(hash TEXT PRIMARY KEY) WITHOUT ROWID')
    counts = []
    try:
        for row in inputs:
            check()
            path = Path(row['path'])
            if sha(path) != row['sha256'] or row['table'] not in ('docs', 'excluded'):
                raise RuntimeError('Historical document inventory mismatch')
            db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
            try:
                cursor = db.execute('SELECT hash FROM ' + row['table'])
                count = 0
                while batch := cursor.fetchmany(8192):
                    check()
                    if any(not re.fullmatch('[0-9a-f]{64}', x[0]) for x in batch):
                        raise RuntimeError('Invalid historical document hash')
                    out.executemany('INSERT OR IGNORE INTO excluded VALUES(?)', batch)
                    count += len(batch)
                out.commit()
                counts.append({**row, 'documents': count})
            finally:
                db.close()
        total = out.execute('SELECT COUNT(*) FROM excluded').fetchone()[0]
    finally:
        out.close()
    result = {'inputs': counts, 'documents': total, 'sha256': sha(destination)}
    save(destination.with_suffix('.json'), result)
    return result

def build_test(directory, documents, encoder, exclusions, *, provenance, targets=TARGETS, check=lambda: None):
    directory, exclusions = Path(directory), Path(exclusions)
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / 'PREPARING.json', {'targets': targets, 'version': VERSION})
    ex = sqlite3.connect(exclusions.resolve().as_uri() + '?mode=ro', uri=True)
    db = sqlite3.connect(directory / 'documents.sqlite')
    db.execute('CREATE TABLE docs(hash TEXT PRIMARY KEY,source TEXT,row_id INTEGER,raw_hash TEXT,encoded INTEGER,kept INTEGER)')
    writer = TokenWriter(directory / 'test', targets)
    seen = excluded = duplicate = 0
    try:
        for doc in documents:
            if seen % 512 == 0:
                check()
            seen += 1
            key = normalized_hash(doc.text)
            if ex.execute('SELECT 1 FROM excluded WHERE hash=?', (key,)).fetchone():
                excluded += 1
                continue
            if db.execute('SELECT 1 FROM docs WHERE hash=?', (key,)).fetchone():
                duplicate += 1
                continue
            encoded = encoder(doc.text) + [2]
            kept = writer.append(encoded)
            db.execute('INSERT INTO docs VALUES(?,?,?,?,?,?)', (key, doc.source, doc.row,
                       hashlib.sha256(doc.text.encode()).hexdigest(), len(encoded), kept))
            if seen % 512 == 0:
                db.commit()
            if writer.count == writer.limit:
                break
        if writer.count != writer.limit:
            raise RuntimeError('Insufficient unused documents; no fallback to old test/dev')
        db.commit()
        db.close()
        db = None
        value = {'version': VERSION, 'kind': 'independent_test', 'seed': 20261013,
                 'context': 1024, 'eos': 2, 'auto_special_tokens': False,
                 'normalization': 'NFC; CRLF/CR to LF; collapse whitespace for hash only',
                 'provenance': provenance, 'seen': seen, 'excluded': excluded, 'duplicates': duplicate,
                 'exclusion_index_sha256': sha(exclusions), 'document_index_sha256': sha(directory / 'documents.sqlite'),
                 'splits': {'test': writer.finish()}}
        value['sha256'] = digest(value)
        save(directory / 'manifest.json', value)
        # Keep the original preparation receipt; completion is the manifest.
        return value
    finally:
        ex.close()
        if db is not None:
            db.close()
        if writer.stream is not None:
            writer.stream.close()

def audit_test(directory, exclusions, *, targets=TARGETS):
    directory, exclusions = Path(directory), Path(exclusions)
    m = read(directory / 'manifest.json')
    if (m['kind'] != 'independent_test' or m['version'] != VERSION
            or m['sha256'] != digest({k: v for k, v in m.items() if k != 'sha256'})
            or m['document_index_sha256'] != sha(directory / 'documents.sqlite')
            or m['exclusion_index_sha256'] != sha(exclusions)):
        raise RuntimeError('New test identity changed')
    spec = m['splits']['test']
    if spec['tokens'] != targets + 1 or spec['target_tokens'] != targets:
        raise RuntimeError('Test quota changed')
    count = 0
    for item in spec['shards']:
        path = safe_child(directory / 'test', item['file'])
        if path.stat().st_size != item['tokens'] * 2 or sha(path) != item['sha256']:
            raise RuntimeError('New test tokens changed')
        tokens = np.memmap(path, mode='r', dtype='<u2')
        if int(tokens.max()) >= 32000:
            raise RuntimeError('Test token outside vocabulary')
        count += len(tokens)
        del tokens
    if count != spec['tokens']:
        raise RuntimeError('New test shard count mismatch')
    db = sqlite3.connect((directory / 'documents.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    try:
        db.execute('ATTACH DATABASE ? AS history', (exclusions.resolve().as_uri() + '?mode=ro',))
        overlap = db.execute('SELECT COUNT(*) FROM docs JOIN history.excluded USING(hash)').fetchone()[0]
        if overlap:
            raise RuntimeError('Test overlaps a previously observed document')
    finally:
        db.close()
    return {'status': 'passed', 'manifest_file_sha256': sha(directory / 'manifest.json'),
            'manifest_sha256': m['sha256'], 'targets': targets, 'overlapping_documents': overlap}

class TestDataset(TokenDataset):
    def __init__(self, directory, manifest_sha256, admission):
        directory = Path(directory)
        m = read(directory / 'manifest.json')
        if (admission.get('status') != 'passed' or admission.get('qualified_models') != 162
                or admission.get('test_manifest_sha256') != manifest_sha256
                or m['sha256'] != manifest_sha256 or m['kind'] != 'independent_test'
                or m['version'] != VERSION or m['sha256'] != digest({k: v for k, v in m.items() if k != 'sha256'})):
            raise PermissionError('All-model T1 admission required before reading test tokens')
        spec = m['splits']['test']
        if spec['target_tokens'] != TARGETS or spec['tokens'] != TARGETS + 1:
            raise RuntimeError('Invalid test size')
        self.split, self.context, self.targets = 'test-t1', 1024, TARGETS
        self.shards = []
        for s in spec['shards']:
            path = safe_child(directory / 'test', s['file'])
            if path.stat().st_size != s['tokens'] * 2 or sha(path) != s['sha256']:
                raise RuntimeError('Test shard changed after data audit')
            self.shards.append(np.memmap(path, mode='r', dtype='<u2'))
        self.ends = np.cumsum([len(s) for s in self.shards])
        self.starts = np.r_[0, self.ends[:-1]]
