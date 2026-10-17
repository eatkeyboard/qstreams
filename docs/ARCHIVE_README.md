# Qstreams

**Qstreams: Role-Biased Residual Streams for Transformers**  
Jianfeng Chen · Independent Researcher · gg.eat.keyboard@gmail.com

This is a source-and-results release prepared for the first arXiv submission (cs.LG).
It includes the 54-condition / 162-model AT1 study, separate F1 support, independent T1
test results, 27-model read/write interventions, and 12-model signed-FFN diagnostics.
It is not a pretrained-model download. No repository URL or arXiv identifier is claimed
before one exists.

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

From `paper/`, run `pdflatex main.tex`, `bibtex main`, then `pdflatex main.tex` twice;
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
