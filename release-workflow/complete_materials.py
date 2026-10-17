"""Add portable release tools, licenses, documentation and submission metadata."""
from pathlib import Path
import argparse, hashlib, json, re, shutil, urllib.request
from prepare import REPO,A,V3,SOURCE,read,write,text,copy,sha

def main(out):
    if (out/'FREEZE.json').exists():raise RuntimeError('Frozen release')
    r=out/'reproducibility'
    for name,target in [('public_verify_results.py','verify_results.py'),('public_models.py','models.py'),('public_build_figures.py','build_figures.py')]:
        copy(Path(__file__).with_name(name),r/'tools'/target)
    # Preserve the plotting body; remove the original cloud/operator imports.
    body=(REPO/'ops/signed_ffn_execution_v1/build_report.py').read_text(encoding='utf-8')
    body=body.replace('from capture_complete import C,write\nimport operate_lf1 as lf\nop=lf.op',
        'from pathlib import Path\nimport hashlib\nfrom types import SimpleNamespace\ndef write(p,v): p.write_text(json.dumps(v,ensure_ascii=True,indent=2),encoding="utf-8")\nop=SimpleNamespace(sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest())')
    begin=body.index('def main():');finish=body.index("    plt.rcParams.update",begin)
    body=body[:begin]+'''def render(a,figs):
    repair=False
    figs=Path(figs);figs.mkdir(parents=True,exist_ok=False)
    out=figs
'''+body[finish:]
    body=body.replace("inputs=op.read(out/'figure-data.json') if repair else {'pid':os.getpid(),'analysis_sha256':op.sha(C/'analysis/analysis.json'),'figures':{}}", "inputs={'pid':os.getpid(),'figures':{}}")
    body=body[:body.index("if __name__=='__main__':")]
    text(r/'analysis/sd1_figures.py',body)
    write(r/'metadata/plotting-adaptation.json',{'original_sha256':sha(REPO/'ops/signed_ffn_execution_v1/build_report.py'),'public_sha256':sha(r/'analysis/sd1_figures.py'),'changes':'replace local operator imports and fixed directory with render(analysis, output); plotting/statistical body retained'})
    # The first qualification was already captured at startup, not repeated at close.
    start=A/'test-t1-execution-20261013/startup'
    for p in start.rglob('1001-ATTNRES_FULL-baseline.json'):
        if 'qualifications' in p.parts:copy(p,r/'evidence/t1/qualifications'/p.name);break
    # Attribution text is fetched from the license owners, not paraphrased.
    for name,url in [('Apache-2.0.txt','https://www.apache.org/licenses/LICENSE-2.0.txt'),('CC-BY-4.0.txt','https://creativecommons.org/licenses/by/4.0/legalcode.txt')]:
        p=r/'LICENSES'/name
        if not p.exists():
            try:
                with urllib.request.urlopen(url,timeout=30) as response:body=response.read()
            except urllib.error.HTTPError as exc:
                if exc.code!=403:raise
                mirror='https://raw.githubusercontent.com/spdx/license-list-data/main/text/'+name
                with urllib.request.urlopen(mirror,timeout=30) as response:body=response.read()
            p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(body)
    copy(r/'LICENSES/Apache-2.0.txt',r/'LICENSE')
    text(r/'LICENSE-CONTENT.md','''# Content license

Copyright (c) 2026 Jianfeng Chen. The manuscript, original figures, derived result tables,
and original research documentation in this release are licensed under Creative Commons
Attribution 4.0 International (CC BY 4.0). See LICENSES/CC-BY-4.0.txt.
Original software is Apache-2.0; third-party material and upstream datasets retain their
own terms. This license does not grant rights to FineWeb-Edu source documents, pretrained
Mistral model weights, or third-party repository contents, none of which are bundled.
''')
    text(r/'NOTICE','''Qstreams: Role-Biased Residual Streams for Transformers
Copyright 2026 Jianfeng Chen

Original project software: Apache License, Version 2.0.
Original manuscript, documentation, figures and derived result tables: CC BY 4.0.

This research builds on Hyper-Connections, mHC, Gated Residuals, MUDDFormer,
Attention Residuals, Depth Attention and LoRA. The signed-write analysis adapts
Yang's task-conditioned FFN direction method. See THIRD_PARTY.md and references.bib
for scientific attribution, implementation versions and adaptations.
Upstream dependencies, corpus text, tokenizer assets and model weights are not vendored.
Historical controllers are reference source, not reusable cloud credentials or a new
authorization. Embedded historical identity/location fields are provenance only.
''')
    text(r/'THIRD_PARTY.md','''# Third-party sources and terms

Scientific attribution and fixed implementation revisions are in `analysis/literature.json`
and the manuscript appendix. The `src/` modules are this project's common-recipe adaptations.
Pinned upstream repository snapshots consulted during development are **not redistributed**;
the inventory records their identities. Install dependencies from their upstream distributions
with their licenses. Nothing in our Apache/CC grant relicenses those dependencies.

| Component | Use | Upstream terms / reference |
|---|---|---|
| FineWeb-Edu, sample-10BT | Training/development and independent same-distribution test | ODC-By 1.0; Common Crawl terms also apply. https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu |
| Mistral-7B-v0.1 tokenizer | Vocabulary and encoding only | Apache-2.0 upstream model card. https://huggingface.co/mistralai/Mistral-7B-v0.1 |
| PyTorch, NumPy, SciPy, Matplotlib | Tensor operations and analysis | Install separately; upstream notices apply |
| MUDD, HC/mHC/GR, AttnRes, Depth Attention, LoRA | Referenced algorithms and implementation comparisons | Fixed papers/commits in `analysis/literature.json`; adaptations in manuscript appendix |
| Yang (2026), arXiv:2607.16254v1 | Signed FFN-write diagnostic idea | Cited normally; no paper text/figures or upstream code redistributed |

Dataset revisions and tokenizer-file hashes are recorded in `metadata/t1/plan.json`.
Raw corpus, normalized document text, token shards, upstream checkpoint weights and
upstream source snapshots are not included. Results JSONs contain numeric measurements,
not copied training examples. Any later weights release should have its own model card,
license decision, intended-use statement and artifact inventory.
''')
    text(r/'CITATION.cff','''cff-version: 1.2.0
message: "Please cite the accompanying Qstreams manuscript if you use this code or these results."
type: software
title: "Qstreams: Role-Biased Residual Streams for Transformers"
version: "arxiv-submission-v1"
date-released: "2026-10-15"
authors:
  - family-names: Chen
    given-names: Jianfeng
    affiliation: Independent Researcher
    email: gg.eat.keyboard@gmail.com
license: Apache-2.0
abstract: "Implementations, fixed protocols, saved measurements, and reproduction tools for role-biased residual streams."
''')
    text(r/'pyproject.toml','''[build-system]
requires = ["setuptools>=80", "wheel"]
build-backend = "setuptools.build_meta"
[project]
name = "qstreams-research"
version = "0.1.0"
description = "Role-biased residual streams: research implementations and reproduction tools"
requires-python = ">=3.12,<3.13"
license = "Apache-2.0"
authors = [{name="Jianfeng Chen", email="gg.eat.keyboard@gmail.com"}]
dependencies = ["torch>=2.8", "numpy>=1.26", "scipy>=1.17", "matplotlib>=3.10"]
[tool.setuptools.packages.find]
where = ["src"]
[tool.pytest.ini_options]
testpaths = ["tests-public"]
addopts = "-ra"
''')
    text(r/'README.md','''# Qstreams

**Qstreams: Role-Biased Residual Streams for Transformers**  
Jianfeng Chen · Independent Researcher · gg.eat.keyboard@gmail.com

This is a source-and-results release prepared for the first arXiv submission (cs.LG).
It includes the 54-condition / 162-model AT1 study, separate F1 support, independent T1
test results, 27-model read/write interventions, and 12-model signed-FFN diagnostics.
It is not a pretrained-model download. No repository URL or arXiv identifier is claimed
before one exists.

## Start here (CPU only)

Use Python 3.12. For exact historical dependencies, see `requirements/` and
`metadata/environment.json`. A current CPU-compatible PyTorch installation suffices
for the scalar verifier; figure regeneration additionally needs NumPy and Matplotlib.

```sh
python tools/verify_manifest.py
python tools/verify_results.py --output ../qstreams-scalar-review.json
python tools/models.py list
python tools/models.py smoke --output ../qstreams-model-review.json
python tools/build_figures.py --out ../qstreams-regenerated
```

The scalar checker uses the standard library and independently recomputes all 162 test
window means and 279 paired comparisons. Model smoke constructs new random CPU weights
for every architecture; it does not load the trained checkpoints or reproduce their CE.
The figure command regenerates all 16 manuscript figures and tables from saved scalars.
Different plotting/TeX versions can change PDF bytes while preserving numeric data.

Compile `paper/main.tex` with `pdflatex`, BibTeX, and two more LaTeX passes, or with
Tectonic. Figures and generated tables are already supplied; no Python or network is
required by the LaTeX source. `paper/main.bbl` is also supplied after the release build.
The submission ZIP is separate and contains only files needed by arXiv's compiler.

## Contents

- `src/`: 36 original scientific/runtime packages, including original AT1, later
  full-output/FFN/readout conditions, exact production memory adapters, F1, test and
  mechanism implementations. Scientific source bytes are preserved.
- `protocol/`, `requirements/`: fixed recipes, implementation provenance and dependency locks.
- `metadata/t1/`: all 162 accepted model identities and the fixed test plan.
- `results/`: all model scores, all 279 named contrasts, all read/write conditions,
  complete SD1 scalar scan, figure data and the accepted rendered figures.
- `evidence/`: per-window independent-test scores and relevant accepted intermediate
  statistics, curves and saved geometry. `inputs/` provides the manuscript's other
  accepted scalar dependencies. No raw activations are invented.
- `analysis/`, `tools/`: plotting, arithmetic verification and portable CPU model tools.
- `tests-public/`: release-specific portable tests; `tests-historical/`: original tests,
  including some that require the original artifact tree (not the default test suite).
- `historical-controllers/`: original AT1/MX1 orchestration for method inspection.
  These retain their historical authorization/source checks and are not an auto-launcher.
- `metadata/checkpoints/`: checkpoint filenames, sizes and accepted hashes only.

## Scientific interpretation

Independent test is 8,388,608 targets per model from new normalized documents in the
same corpus distribution. It excludes exact matches against recorded historical indexes;
it does not establish semantic or near-duplicate isolation. The mechanism studies reuse
specified development windows. F1 uses its own protocol and holdout.

Three training seeds are the replicate unit. Original AT1 numerical audit labels remain
91 passed / 71 finite failures. SA1/SA2/SA3 are batch-specific full-sequence evaluation
decisions, not retrospective gradient/cache passes. All conditions and counterexamples
are retained. See `docs/REPRODUCTION.md` for capabilities and inputs, and the paper for
methods, adaptation differences, cost definitions and limitations.

## License and contribution

Original software: Apache-2.0 (`LICENSE`). Manuscript, original figures and derived
results: CC BY 4.0 (`LICENSE-CONTENT.md`). Upstream terms: `THIRD_PARTY.md`.
Please preserve condition identities, test/dev distinctions and failed audit labels when
redistributing results. Cite using `CITATION.cff`; add the arXiv ID only after announcement.

AI-assisted tools contributed to implementation, debugging, analysis scripts and writing.
The author is responsible for the work. Automated and second-process checks are recorded
as such and do not represent independent human peer review.
''')
    text(r/'docs/REPRODUCTION.md','''# Reproduction levels and exact boundaries

## 1. Recompute the publication from saved results

`tools/verify_results.py` independently recomputes saved T1 window means, condition means,
three-seed sample SDs and the complete 279 contrast definitions. It checks mechanism
baseline subtraction and the SD1 scalar census. `tools/build_figures.py` uses those saved
data to regenerate seven main and nine supplemental figures. The original measurements,
not hypothetical counterfactuals, are the inputs. Original source SHA and export SHA are
separate in the inventories. Old local paths in signed identities are provenance labels;
portable tools do not resolve them or contact a cloud instance.

## 2. Inspect and construct the models

`python tools/models.py model --run 1001-HC-qkv` constructs fresh CPU parameters via the
same accepted production builder. `smoke` covers all 54 model conditions, including
MR1/MR3 AttnRes memory behavior and the terminal pruning of main-readout models.
The model table records actual parameter counts; main and sum can differ in live
terminal branches. The protocol files give exact dimensions, initialization namespaces,
weight decay, seed orders, LR/warmup, attention reads, output projections, and LoRA.

For new GPU studies, use the scientific modules with a **new** resource/run binding;
the historical controller approvals and hashes do not authorize or certify a new run.
The original training, full-state checkpoint, restore, diagnostic and evaluation code is
included, but automatic cloud provisioning and credentials are intentionally absent.
No new GPU reproduction of this exported package was performed during publication prep.

## 3. Repeat training or frozen-model interventions

Inputs are required: the pinned corpus/tokenizer, correct train/dev token shards and
document indexes, and, for frozen-model evaluation, the corresponding trained final.
See `metadata/t1/accepted-identities.json` for the exact recipes/data hashes and
`metadata/checkpoints/` for accepted checkpoint hashes. Weights and token bodies are not
duplicated into this archive. Neither merely installing the package nor loading a random
model can reproduce the reported CE.

Implementation entry points:

| Task | Modules |
|---|---|
| Original 99 train, restore, diagnostics | qstreams_attn_transfer_run; historical-controllers/formal-p1-20261002; memory-extension-mx1-20261001 |
| Additional 45 / final 18 | qstreams_attn_transfer_s45p1 / qstreams_attn_transfer_r7p1 |
| Train/dev construction and deterministic batches | qstreams_v2_32.data; exact source revision and order in metadata |
| Full test construction/qualification/score | qstreams_test_v1; qstreams_test_t1run; qstreams_test_t1_nf1 |
| Read/write interventions | qstreams_mechanism_v1 |
| Signed FFN writes and corrected accepted-state loader | qstreams_signed_ffn_v1; qstreams_signed_ffn_sd1lf1 |
| F1 support experiment | qstreams_v2_32_formal_f1 and associated backend/depth modules |

The historical launchers are retained for transparency, including source/clock/freeze
checks. They expect the original local artifact tree and will reject missing bindings.
They are not advertised as a one-command portable rerun of all 201 training runs.
CPU recovery, formulas and intervention semantics have portable tests; GPU backend and
memory qualification must be repeated on the target hardware before a new experiment.

## Data reconstruction

FineWeb-Edu revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` and Mistral tokenizer
revision `27d67f1b5f57dc0953326b2601d68371d40ea8da` are fixed. The tokenizer uses no added
special tokens; EOS 2 separates documents. Source parquet names, hashes and tokenizer
file hashes appear in the test plan. Corpus text is obtained from its upstream provider
under ODC-By/Common Crawl terms, not through this package.

Exact T1 selection additionally needs the two historical exclusion indexes identified
in `metadata/t1/plan.json` (their union contains 2,683,291 normalized document hashes).
Those index bodies are not in this source-and-results archive. The included normalization,
fixed shard order, seed namespace and exclusion code explain the selection; the recorded
independent audit confirms zero exact overlap for the accepted test. A fresh test built
without those indexes must not be described as the identical accepted T1 split.

## Environment and runtime

Accepted training environment: one RTX 5090, Python 3.12.3, PyTorch 2.12.1+cu130,
CUDA build 13.0, driver 595.71.05. CUDA/CPU lock files are separate. AT1 is eager
micro32/effective32, context1024, BF16 main computation with the specified FP32 parts;
memory policy is 28 GiB allocated / 30 GiB reserved. Flash forward/backward and
efficient cached operators were recorded separately. Full AttnRes alone uses its
accepted expandable-segments allocator. Do not infer new-hardware throughput from
the stored wall times. CUDA bitwise reproducibility is environment dependent.

## Publication provenance

This package derives from internally frozen manuscript v3. New author/availability
information and release tooling do not change scientific results. The original source
files remain byte-identical. The manuscript's operational history is summarized rather
than erased: original numerical failures and post hoc scoring decisions are preserved.
The release SHA inventory covers the distributable files. Hash checks establish content
identity, not scientific correctness by themselves.
''')
    text(r/'docs/RELEASE_GAPS.md','''# Inputs not included in this archive

The package is ready to share as source plus numerical evidence. Three items are separate:

1. Trained weights: inventories and loaders are supplied; model bodies are not copied.
   A later weight publication needs a chosen hosting location, model card and file upload.
2. Corpus/token shards and historical exclusion-index bodies: upstream sources, hashes,
   preparation code and accepted audits are supplied. Exact historical test reconstruction
   additionally needs the specified indexes. Do not silently substitute a newly drawn set.
3. GPU reproduction on a recipient's hardware: no such new run was performed for this
   release. Historical cloud launchers are bound reference workflows, not zero-configuration
   installers. The portable model/figure/scalar paths are independently checked locally.

These boundaries concern distribution and reproducibility; the accepted original test,
model backups and scientific reports remain unchanged. No public hosting URL, DOI or
arXiv identifier is fabricated. Add them after publication.
''')
    abstract=(SOURCE/'main.tex').read_text().split('\\begin{abstract}')[1].split('\\end{abstract}')[0].strip()
    write(out/'submission-metadata.json',dict(title='Qstreams: Role-Biased Residual Streams for Transformers',authors=['Jianfeng Chen'],affiliation='Independent Researcher',email='gg.eat.keyboard@gmail.com',primary_category='cs.LG',cross_lists=[],abstract=abstract,license='CC BY 4.0',doi=None,journal_reference=None,endorsement='Not yet obtained; follow arXiv account/category prompt',upload_status='Not uploaded',comments='Update from final PDF verification before submission'))
    text(out/'SUBMISSION_GUIDE_ZH.md','''# arXiv 投稿 v1 上传说明

1. 上传 `qstreams-arxiv-v1-source.zip`，主文件选 `main.tex`。这是编译所需文件包，
   不要上传完整复现 ZIP 作为 LaTeX 主包。填写 `submission-metadata.json` 的标题、
   作者和摘要，主分类选 **cs.LG**，许可证选 **CC BY 4.0**。
2. 作者使用 Jianfeng Chen / Independent Researcher / gg.eat.keyboard@gmail.com。
   国家、Career Status、Groups 属于账户资料，不需要放进论文。暂不填写 URL、DOI、
   Journal reference 或不存在的 arXiv 编号。
3. 若账户提示需要 cs.LG 背书，按系统产生的背书链接办理。准备上传包不等于已取得背书。
   本轮没有联系背书人，也没有执行投稿、公开仓库、推送或公开发布。
4. 必须查看 arXiv 服务器生成的 PDF；本地编译验证不能替代这一步。核对作者、
   引用、16幅图、表格、页数及摘要，再由作者完成最终确认。
5. `qstreams-reproducibility-v1.zip` 是单独的开源材料，可在选定公开仓库或归档服务后发布。
   原创代码 Apache-2.0，论文/图表/派生结果 CC BY 4.0；第三方数据条款单列。
   目前没有捏造仓库 URL。若希望论文显示代码链接，应先实际发布，再另存修订稿加入链接。

论文已明确披露 AI 辅助实现、分析和写作。作者应在提交前通读并认可正文、署名及披露。
冻结的内部 v3、科学报告和所有数值标签保持不变。这里的 v1 是首次 arXiv 投稿版编号。

官方说明：
- https://info.arxiv.org/help/submit/index.html
- https://info.arxiv.org/help/submit_tex.html
- https://info.arxiv.org/help/endorsement.html
- https://info.arxiv.org/help/license/index.html
''')
    text(SOURCE/'CHANGELOG.md','''# arXiv submission v1 — 2026-10-15

Based on frozen internal paper v3; all scientific values, figures and experimental labels
are retained. Added Jianfeng Chen / Independent Researcher / contact email, corpus and
tokenizer citations, measured environment, public-reproduction description, explicit
license split and AI-assistance disclosure. Replaced local version-history narrative with
public-oriented reproduction guidance. No additional experiment or scientific relabeling.
''')
    text(SOURCE/'README.md','''# Qstreams arXiv submission v1

New submission source derived from frozen internal v3. See the independent artifact
directory `arxiv-v1-20261015` for the PDF, minimal upload ZIP, reproduction ZIP,
submission metadata, verification and release freeze. No upload has been performed.
Use `ops/arxiv_release_v1/` to inspect the preparation and review logic. Original
scientific source and frozen manuscripts are not edited by the release workflow.
''')
    # Sync only the new manuscript, never the frozen base.
    for p in SOURCE.rglob('*'):
        if p.is_file():copy(p,out/'manuscript'/p.relative_to(SOURCE))
    print(json.dumps({'status':'materials_ready','license_choice':'explicitly approved Apache-2.0 + CC-BY-4.0'}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
