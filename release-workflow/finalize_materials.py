"""Complete the new distributable; never touch frozen experiment outputs."""
from pathlib import Path
import argparse, hashlib, json, sqlite3, xml.etree.ElementTree as ET
from prepare import REPO, A, SOURCE, copy, text, write, read, sha

def main(out):
    r=out/'reproducibility'
    plan=read(r/'metadata/t1/plan.json')
    local=REPO.parent/'i_love_encoder_artifacts/qstreams-v2/stop-20260921/files/data'
    records=[]
    for spec,rel in zip(plan['data']['exclusions'],['excluded.sqlite','new-holdout/documents.sqlite']):
        source=local/rel
        # These contain document hashes and source-row coordinates, not token/text bodies.
        db=sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)
        schema=db.execute("select sql from sqlite_master where type='table'").fetchall()
        assert len(schema)==1 and 'hash TEXT PRIMARY KEY' in schema[0][0]
        count=db.execute('select count(*) from '+spec['table']).fetchone()[0]
        db.close()
        target=r/'data-indexes'/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        assert not target.exists()
        digest=hashlib.sha256()
        with source.open('rb') as i,target.open('wb') as o:
            for chunk in iter(lambda:i.read(8*1024*1024),b''):
                digest.update(chunk);o.write(chunk)
        assert digest.hexdigest()==spec['sha256'],source
        records.append(dict(id=spec['id'],path=target.relative_to(r).as_posix(),
            sha256=digest.hexdigest(),bytes=target.stat().st_size,rows=count,
            table=spec['table'],schema=schema[0][0]))
    write(r/'metadata/data-indexes.json',dict(scope='hashes and source coordinates only; no corpus text or token shards',files=records))
    mhc=A/'mhc-cosine-review-20261009'
    for name in ['findings.json','column-sum-crosscheck.json','mhc-cosine-local-review.png','analyze_saved.py']:
        copy(mhc/name,r/'evidence/mhc-cosine'/name)
    text(r/'evidence/mhc-cosine/README.md','''# Saved mHC diagnostic evidence

These are the historical saved-record review and its scalar cross-check, not a new
GPU diagnostic. The archived analysis script retains its original artifact paths.
`findings.json` records feature sites and populations; do not combine them with
post-intervention geometry without aligning those definitions.
''')
    p=r/'README.md';s=p.read_text(encoding='utf-8')
    s=s.replace('A current CPU-compatible PyTorch installation suffices\nfor the scalar verifier; figure regeneration additionally needs NumPy and Matplotlib.',
                'The scalar verifier needs only the Python standard library. Model construction needs\nPyTorch; figure regeneration additionally needs NumPy and Matplotlib.')
    s=s.replace('- `metadata/checkpoints/`: checkpoint filenames, sizes and accepted hashes only.',
                '- `metadata/checkpoints/`: checkpoint filenames, sizes and accepted hashes only.\n- `data-indexes/`: the two exact historical exclusion indexes (hashes/source coordinates,\n  no corpus text), bound to the accepted test plan.\n- `verification/`: the release CPU-test, saved-result and architecture checks.')
    text(p,s)
    p=r/'docs/REPRODUCTION.md';s=p.read_text(encoding='utf-8')
    s=s.replace('Those index bodies are not in this source-and-results archive. The included normalization,\nfixed shard order, seed namespace and exclusion code explain the selection; the recorded\nindependent audit confirms zero exact overlap for the accepted test. A fresh test built\nwithout those indexes must not be described as the identical accepted T1 split.',
    'Both exact index bodies are supplied under `data-indexes/`; their schemas, row counts,\naccepted SHA-256 and portable paths are in `metadata/data-indexes.json`. They contain hashes\nand source-row coordinates, not corpus text. Use those paths in an explicit new run\nconfiguration, leaving the accepted historical plan unchanged. The normalization, shard\norder, tokenizer and seed namespace remain fixed. Rebuilding the token set still requires\nthe original upstream source shards and must match the recorded token/index hashes.')
    text(p,s)
    p=r/'docs/RELEASE_GAPS.md';s=p.read_text(encoding='utf-8')
    s=s.replace('2. Corpus/token shards and historical exclusion-index bodies: upstream sources, hashes,\n   preparation code and accepted audits are supplied. Exact historical test reconstruction\n   additionally needs the specified indexes. Do not silently substitute a newly drawn set.',
    '2. Corpus/token shards: upstream sources, hashes, preparation code, accepted audits and\n   both exact exclusion-index bodies are supplied. Acquire the original source data under\n   its terms and verify a rebuilt set against the recorded identity. No corpus text or\n   token shard is redistributed here.')
    text(p,s)
    p=r/'pyproject.toml';s=p.read_text(encoding='utf-8')
    s=s.replace('[tool.setuptools.packages.find]',
    '[project.optional-dependencies]\ntest = ["pytest==9.1.1"]\ndata = ["tokenizers==0.20.3", "pyarrow==24.0.0", "huggingface-hub"]\n[tool.setuptools.packages.find]')
    text(p,s)
    xml=ET.parse(out/'verification/pytest.xml').getroot()
    suite=xml.find('testsuite') if xml.tag!='testsuite' else xml
    assert int(suite.attrib['tests'])==680 and int(suite.attrib['failures'])==0 and int(suite.attrib['errors'])==0
    write(out/'verification/cpu-tests.json',dict(status='passed',tests=680,failures=0,errors=0,
        seconds=float(suite.attrib['time']),junit_sha256=sha(out/'verification/pytest.xml'),
        warning='One historical tensor-to-scalar warning; assertions passed.',
        scope='Unchanged scientific CPU tests executed from the exported tree. No trained model or GPU used.'))
    for name in ['scalar-review.json','models-54.json','cpu-tests.json']:
        copy(out/'verification'/name,r/'verification'/name)
    copy(SOURCE/'claims-zh.md',r/'docs/CLAIMS_ZH.md')
    copy(SOURCE/'CHANGELOG.md',r/'docs/CHANGELOG.md')
    text(r/'docs/RELEASE_ZH.md','''# 首次 arXiv 投稿开源材料

作者：Jianfeng Chen；Independent Researcher；gg.eat.keyboard@gmail.com。
本包以冻结内部论文 v3 为科学底稿，首次公开投稿编号为 v1。数值、图表和原失败标签未变。

包含36个科学/运行模块包、54条件与162模型身份、全部279比较、每窗口独立test、
243读写干预、5628 SD1条件、F1支持结果、mHC诊断、测试和生成工具。
两个历史排除索引也已提供，只有文档哈希和源行坐标，没有语料正文。
680项CPU测试通过，54种实际生产结构可构建，保存统计独立复算通过。

模型权重不在这个压缩包里：已附文件名、大小、SHA和加载器，避免在本地再次复制数十GB。
原语料和token分片从上游按固定版本取得。完整复跑还需相应GPU环境与外部输入；
本轮没有再训练或重新评分。请见英文REPRODUCTION与RELEASE_GAPS中的具体范围。

原创软件Apache-2.0；论文、原创图表和派生结果CC BY 4.0；第三方保留原条款。
本包可供作者发布，但本轮没有执行上传、建公开仓库、提交或推送。
''')
    # Maintain a new, explicitly independent publication source.
    p=SOURCE/'sections/09-appendix.tex';s=p.read_text(encoding='utf-8')
    s=s.replace('Reconstructing that exact test selection requires those indexes as well as the source shards; the public source-and-results package does not contain corpus text or token shards.',
        'Both exclusion indexes are included as document hashes and source-row coordinates. Reconstructing the exact test selection also requires the pinned upstream shards; corpus text and token shards are not redistributed.')
    text(p,s);copy(p,out/'manuscript/sections/09-appendix.tex')
    write(out/'verification/material-completion.json',dict(status='passed',data_indexes=records,
        no_model_or_token_body_read=True,local_notes=[
        'An earlier staging sync used relative paths from the output directory and failed; absolute-path sync succeeded before final compilation.',
        'One PDF text preview hit Windows GBK encoding; subsequent machine-readable checks use ensure_ascii=True.',
        'Index discovery reported inaccessible old CPU fixture directories; only the two explicit accepted read-only index paths were used.']))
    print(json.dumps({'status':'completed','indexes':len(records),'index_rows':[x['rows'] for x in records]}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
