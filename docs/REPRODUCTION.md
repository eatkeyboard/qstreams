# Reproduction levels and exact boundaries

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
Both exact index bodies are supplied under `data-indexes/`; their schemas, row counts,
accepted SHA-256 and portable paths are in `metadata/data-indexes.json`. They contain hashes
and source-row coordinates, not corpus text. Use those paths in an explicit new run
configuration, leaving the accepted historical plan unchanged. The normalization, shard
order, tokenizer and seed namespace remain fixed. Rebuilding the token set still requires
the original upstream source shards and must match the recorded token/index hashes.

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
