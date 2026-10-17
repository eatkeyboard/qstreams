# Third-party sources and terms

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
