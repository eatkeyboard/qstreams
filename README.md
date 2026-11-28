> **Theory paper and original experiments**
>
> For the results on finite-round mixing, contrast transport through depth, co-adaptation and port observability,
> see [The Fate of Contrast in Multi-Stream Residual Networks](https://doi.org/10.5281/zenodo.24625585).
> This repository accompanies the original Qstreams experiments. For their code,
> protocols, and saved results, cite the [v1.0.0 reproducibility archive](https://doi.org/10.5281/zenodo.23441838).


# Qstreams

**Qstreams: Role-Biased Residual Streams for Transformers**  
Jianfeng Chen · Wenzhou Business College · 26115901225@wzbc.edu.cn

Qstreams maintains multiple residual streams with explicit Q/K/V read-role biases.
This repository releases the implementations, fixed protocols and saved measurements
behind the 54-condition / 162-model AT1 study, independent T1 test, separate F1 study,
27-model read/write interventions, and 12-model signed-FFN diagnostics.

**[Original Qstreams paper](paper/main.pdf) · [Full reproducibility archive](https://doi.org/10.5281/zenodo.23441838) ·
[Release downloads](https://github.com/eatkeyboard/qstreams/releases/tag/v1.0.0)**

Original code is Apache-2.0. The manuscript, original figures and derived results are
CC BY 4.0; third-party terms are listed separately. Trained weights and corpus/token
bodies are not distributed in this release.

## Complete archive and large exclusion index

The immutable `qstreams-reproducibility-v1.zip` contains all 891 accepted export files,
including both historical document-exclusion indexes. Its SHA-256 is
`38cbf14a0e0993e4e4aed798897ea6ee615407fa470a8a28fe59fef72f838654`. Download it from Zenodo or the GitHub release and extract it into a
separate directory for the exact frozen export. The archive README predates hosting;
this repository adds the public links and build clarification without changing results.

GitHub's per-file limit excludes only the 194.5 MiB `data-indexes/excluded.sqlite`
from the Git tree. The file remains present in the complete archive. To hydrate this
checkout, run `python tools/fetch_exclusion_index.py`; it verifies the full ZIP and
index hashes before installing the index. This is optional for saved-result verification,
model construction, and figure generation. It is needed for exact historical test-document
exclusion reconstruction. `MANIFEST.json` records tracked and external files separately.
The original export inventory remains in `metadata/frozen-export-manifest.json`.

## Start here (CPU only)

Use Python 3.12. For exact historical dependencies, see `requirements/` and
`metadata/environment.json`. The scalar verifier needs only the Python standard library. Model construction needs
PyTorch; figure regeneration additionally needs NumPy and Matplotlib.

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

From `paper/`, run `xelatex main.tex`, `bibtex main`, then `xelatex main.tex` twice;
rerun until references and longtable pagination stabilize. Tectonic is also supported
(the isolated release check used two Tectonic invocations to stabilize table layout). Figures and generated tables are already supplied; no Python or network is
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
- `data-indexes/`: the two exact historical exclusion indexes (hashes/source coordinates,
  no corpus text), bound to the accepted test plan.
- `verification/`: the release CPU-test, saved-result and architecture checks.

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
