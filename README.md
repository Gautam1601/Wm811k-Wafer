# WM811K Wafer Defect Analysis Platform

A research platform for semiconductor wafer-map defect classification on
the WM811K (LSWMD) dataset — an eight-stage batch pipeline (`main.py`)
that does all the expensive work once, twelve hand-engineered feature
families plus an optional learned-embedding path, a four-model classical
ML zoo, an optional CNN, full explainability and evaluation suites, and a
Streamlit dashboard that only ever reads what the pipeline cached.

```
Raw PKL → W1 ingest/validate → W2 preprocess/canonicalize → W3 feature
engineering (12 families, 130+ features) → W4 feature selection → W5
classical ML zoo → W6 CNN (optional) → W7 explainability → W8 evaluation
→ reports (pub-quality figures) → cached artifacts + manifest.json →
dashboard reads only
```

This has been built and smoke-tested end-to-end against a synthetic
WM811K-shaped dataset (see **§9 Validation**, below) — every stage runs,
every artifact caches, and every dashboard page (`app.py` + 13 pages)
renders against real cached output with zero exceptions. A memory
architecture bug that caused OOM crashes on real-dataset-scale runs (see
**§7 Memory & Performance**) was found via real user testing and fixed;
the fix itself was then validated against a 60,000-wafer run on a
constrained 3.9GB-RAM machine, not just re-tested on the original small
sample. It has **not** been run against the real WM811K dataset or tuned
against real labels; treat model hyperparameters as a working starting
point, not tuned values, and treat the near-perfect accuracy in the smoke
test as a property of clean synthetic patterns, not a claim about
real-world performance.

## 1. Setup

```bash
python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`torch` on PyPI pulls in NVIDIA CUDA wheels as dependencies on Linux —
expected if you have a CUDA-capable GPU (`deep_learning.device: auto` in
`config/config.yaml` will pick it up automatically). For a CPU-only
install on a disk-constrained machine:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

`torch` and `shap` are both optional. Every stage that depends on them
(W6 deep learning; the SHAP portion of W7 explainability) degrades
gracefully — logs a warning and is marked `skipped` (not `failed`) in the
manifest — if the package isn't installed. See **§8 Known gaps**.

## 2. Get the data

Download the WM811K / `LSWMD.pkl` dataset (search "WM-811K wafer map";
it's mirrored on Kaggle and MATLAB File Exchange) and place it at:

```
data/raw/LSWMD.pkl
```

If your copy uses different column names or a different pixel encoding,
edit `config/config.yaml → dataset.column_aliases` / `pixel_encoding` —
the ingestion layer (W1) resolves columns by alias, not by hardcoded
name, specifically so this doesn't require a code change.

**Don't have the real file yet / just want to try the platform?**

```bash
python scripts/generate_synthetic_wm811k.py --out data/raw/LSWMD.pkl --n-wafers 1500
```

This fabricates a schema-identical stand-in (same columns, same quirky
nested-array label encoding WM811K mirrors are known for, same {0,1,2}
pixel values, same variable per-lot dimensions) so you can run the full
pipeline immediately. It is a smoke-testing tool only — see §9.

## 3. Run the pipeline

```bash
python main.py --run-id my_experiment
```

This is the **only** command that does expensive work. It writes
everything to `results/<run_id>/` and finalizes a `metadata.json`
manifest. Useful flags:

```bash
python main.py --skip-training              # stop after W4 (fast smoke run)
python main.py --stages W1,W2,W3             # run an explicit subset
python main.py --set deep_learning.epochs=10 # override any config.yaml key
python main.py --run-id ablation_no_glcm     # then edit feature_sets.yaml first
```

## 4. Open the dashboard

```bash
streamlit run dashboard/app.py
```

Pick the run from the sidebar — this repository ships with a pre-computed
`results/demo_run/` (300 synthetic wafers, all stages except W6) so you
can explore every page immediately, before running the pipeline yourself.
Every page — Overview (`app.py`), Dataset
Explorer, Wafer Gallery, Preprocessing, Feature Engineering, Feature
Selection, Classical Models, Deep Learning, Explainability, Evaluation,
Model Comparison, Misclassification Analysis, Paper Figures, Experiment
Manager — reads cached `parquet`/`npy`/`joblib`/`json`/`pt` files only.
No feature extraction, model training, SHAP, Grad-CAM, or PCA/t-SNE
fitting ever runs inside `dashboard/`; grep for `import src.W` under
`dashboard/` and you will find nothing — the only cross-cutting import is
`src/utils/manifest.py`'s read-only `ManifestReader`.

## 5. Project layout

```
wm811k-platform/
├── config/
│   ├── config.yaml           # single source of truth for every stage
│   └── feature_sets.yaml     # toggle feature groups without touching code
├── data/{raw,cache,exports}/
├── src/
│   ├── utils/                 # config loader, manifest, cache I/O, logging, synthetic data
│   ├── W1_ingestion/          # PKL loading, schema resolution, validation, caching
│   ├── W2_preprocessing/      # denoise, canonicalize (resize), tensor-encode
│   ├── W3_features/           # 12 feature-family modules + aggregator
│   ├── W4_feature_selection/  # variance / correlation / mutual-info + PCA
│   ├── W5_classical_ml/       # logistic regression, random forest, gradient
│   │                          # boosting, one-vs-one SVM
│   ├── W6_deep_learning/      # WaferCNNSmall (PyTorch, optional)
│   ├── W7_explainability/     # permutation importance, SHAP, Grad-CAM, embeddings
│   ├── W8_evaluation/         # unified metrics across every model in the zoo
│   └── reports/               # PNG/SVG/PDF figure + CSV table export
├── dashboard/
│   ├── app.py                 # entry point, run selector, landing page
│   ├── pages/                 # the 13 read-only pages
│   ├── components/            # data_loader.py (all disk I/O), sidebar.py
│   └── plots/, widgets/, assets/  # reserved for growth
├── scripts/
│   └── generate_synthetic_wm811k.py
├── results/run_<id>/
│   ├── metadata.json           # manifest: every artifact, path, shape, stage status
│   ├── config.yaml              # exact config used for this run
│   └── ingestion/ preprocessing/ features/ feature_selection/
│       classical_ml/ deep_learning/ explainability/ evaluation/
│       figures/ logs/
└── main.py                     # the only place expensive computation happens
```

## 6. The manifest system

Every stage calls `ManifestWriter.record(...)` for each artifact it writes
and `start_stage()` / `complete_stage()` / `fail_stage()` / `skip_stage()`
around its work. `main.py` finalizes this into `results/<run_id>/metadata.json`,
the **only** file the dashboard needs to discover what exists — path,
format, shape, and the stage that produced every artifact.
`dashboard/components/data_loader.py` reads it via
`src/utils/manifest.py::ManifestReader` / `list_runs` / `latest_run`.

Within a single `main.py` run, later stages don't wait for a finalized
`metadata.json` (it doesn't exist until the run ends) — they call
`manifest.find_artifact(stage, name)` directly on the in-memory
`ManifestWriter` object passed down from `main.py`. The dashboard, running
in a separate process against a finished run, uses the read-only
`ManifestReader` instead. Same lookup contract, two implementations for
two different lifetimes.

To add a new cached artifact: write it in the relevant `src/W*` module,
call `manifest.record(stage, name, path, fmt, shape, description)` right
after saving it, and read it back in a dashboard page with
`load_parquet_cached` / `load_npy_cached` / `load_json_cached` /
`load_joblib_cached` from `dashboard/components/data_loader.py`. That's
the whole contract — nothing else needs to change.

## 7. Memory & Performance

**If you hit an out-of-memory crash on an earlier version of this repo (e.g.
crashing partway through W3 on the real ~811K-wafer dataset), this section
explains what was wrong and what changed.**

### What was wrong

The original W2 implementation precomputed a 3-channel float32 tensor
encoding for **every wafer in the dataset up front** (`tensor_maps.npy`),
even though it's only needed for optional CNN training (W6). At real
WM811K scale:

```
811,457 wafers x 3 channels x 64 x 64 x 4 bytes (float32)  ≈  9.3 GB
```

That array, sitting in anonymous heap memory alongside a ~3.1GB
`canonical_maps` array and W1's raw wafer-map list (another couple GB),
routinely pushed total memory past what a 12GB machine has available —
and because Python/numpy allocate that memory eagerly as one contiguous
block, it doesn't matter that later stages "would have" freed things;
the process can die before it gets the chance.

### What changed

- **W1 no longer builds an in-memory list of ~800K numpy arrays.** Each
  validated wafer's raw bytes are streamed to `wafer_maps.bin` one at a
  time via `src/utils/ragged_array.py::RaggedArrayWriter` — peak memory
  for this step is O(1) in wafer count, not O(N). The source DataFrame is
  explicitly `del`'d and garbage-collected the moment ingestion finishes
  reading from it.
- **W2 fuses denoise + canonicalize into one streaming pass** that writes
  directly into a preallocated `canonical_maps.npy` via
  `np.lib.format.open_memmap` — never a Python list of all N wafers.
- **The full-dataset tensor precomputation is gone entirely.** W6's CNN
  training (`src/W6_deep_learning/dataset.py`) now encodes each wafer's
  3-channel tensor on the fly inside `Dataset.__getitem__`, from a
  memory-mapped read of `canonical_maps`. A single sample's tensor is
  ~49KB; there's no reason to ever materialize all 811K of them
  simultaneously.
- **W3 reads `canonical_maps` via `mmap_mode='r'`** (`load_npy_mmap` in
  `src/utils/cache_io.py`) instead of a full `np.load`, so the OS pages in
  only the row actually being processed.
- **Every stage now logs peak RSS** (`src/utils/logging_utils.py::current_rss_mb`)
  after it completes, both to the console and to `results/<run_id>/logs/<run_id>.log`
  — watch that column yourself on your own hardware/dataset rather than
  trusting numbers from a different machine.

### Measured, not estimated

The fix was validated by actually running the full pipeline against a
**60,000-wafer synthetic dataset** (not the toy 300-wafer demo — a
separate, larger run specifically to exercise this) on a constrained
**3.9GB-RAM sandbox**, with real memory logged at every stage boundary:

| Stage | Peak RSS (cumulative) |
|---|---|
| W1 ingestion | 374 MB |
| W2 preprocessing | 660 MB |
| W3 features (132 features x 60K wafers) | 727 MB |
| W4 feature selection | 885 MB |

That's the full pipeline, real feature extraction included, comfortably
inside a machine with less than half the RAM this issue was originally
reported on.

**Extrapolating to the real dataset (811,457 wafers, ~13.5x this test):**
the one part of this that still scales roughly linearly with wafer count
is loading the raw pickle into a pandas DataFrame in W1 (~268MB of the
374MB above was that load, at 60K rows) — scaling that to 811K gives
roughly **3.5-4GB** for the W1 load step, which is freed immediately
after ingestion finishes. `canonical_maps.npy` itself is ~3.3GB on disk
at full scale; because it's accessed as a memory-mapped file rather than
an in-RAM array, those pages are OS-reclaimable page cache, not anonymous
heap — the kernel can evict them under memory pressure without killing
the process, which is a fundamentally different (much safer) failure mode
than the original bug. Based on this, 811K wafers should run comfortably
on a 12GB machine; if you hit an issue regardless, please report it — the
60K-wafer number above is real, but nobody has run this against the
actual 811K-wafer `LSWMD.pkl` yet.

### If you still run into trouble

- **Test on a subset first**: `python main.py --max-wafers 50000 --run-id smoketest`
  processes only the first N wafers, so you can confirm everything works
  and see real memory numbers for your machine before committing to a
  multi-hour full run.
- **Close other applications** before the full run — the W1 pickle load is
  the single biggest single-moment allocation, and it happens early.
- **Add swap** as a safety net if you're right at the edge — it turns a
  hard crash into a (slow) successful run rather than a lost afternoon.
- **Shrink `preprocessing.canonical_size`** in `config.yaml` (e.g. `[32, 32]`
  instead of `[64, 64]`) — this quarters `canonical_maps.npy`'s size and
  every feature/tensor computation downstream, at some cost to spatial
  resolution for pattern detection.

## 8. Known gaps / where to extend next

- **Deep learning (W6) requires PyTorch**, which was not installed in the
  environment this repository was validated in (a disk-space constraint
  during development, not a design decision) — see §9. The stage's code
  path was written and reviewed but **not execution-tested**. It degrades
  to `skipped` (not `failed`) if `torch` is absent, exactly like
  `boruta`/`shap`/`umap-learn` degrade in comparable pipelines. Install
  `torch` and run `python main.py` to exercise it; if you hit an issue,
  `src/W6_deep_learning/train.py` is a single, linear function — easy to
  step through.
- **SHAP uses `KernelExplainer`**, which is model-agnostic but slow
  (~35s for 200 examples against a linear model in testing). For
  tree-based reference models, swapping in `shap.TreeExplainer` in
  `src/W7_explainability/classical_explain.py::compute_shap_values` would
  be a straightforward, much faster upgrade — left as `KernelExplainer`
  here because it works identically regardless of which model W5 selects
  as the reference (logistic regression, random forest, gradient
  boosting, or the calibrated SVM).
- **Grad-CAM is implemented for `WaferCNNSmall` only.** Adding a second
  architecture to `src/W6_deep_learning/architectures.py` (e.g. a deeper
  CNN or a residual variant) needs a `.gradcam_target_layer` property
  added to the new class — everything in `src/W7_explainability/gradcam.py`
  is written generically against that property, not against
  `WaferCNNSmall` specifically.
- **Feature count**: 132 features across 12 families for the synthetic
  smoke-test data (see `feature_sets.yaml`); the real WM811K's higher
  pixel-count wafers will produce a similar count (feature *functions* are
  fixed-dimensionality per family, independent of input wafer size). To
  add a new family: write `src/W3_features/my_family.py` with a
  `my_family_features(wafer_map, ...) -> np.ndarray` function, add a call
  for it in `src/W3_features/feature_extractor.py::build_feature_plan`,
  and toggle it in `feature_sets.yaml` — nothing else changes.
- **Learned embeddings** (the `learned_embeddings` group in
  `feature_sets.yaml`) are produced by W6/W7 as a *side artifact*
  (`explainability/embedding_projection_cnn.parquet` and
  `deep_learning/embeddings.npy`), not concatenated back into W4's
  feature matrix for classical model retraining. Wiring that loop
  (retrain W5 on `hand-engineered + learned` features) is a natural next
  experiment, not yet automated.
- **Train/test split**: W5 does a single stratified 80/20 split (not
  k-fold cross-validation) to keep one pipeline run fast; W6 reuses the
  exact same row-id split (`W5_classical_ml/train_test_split.json`) so
  classical and deep models are compared on identical held-out data.
  Wrapping W5+W6+W8 in a loop over `sklearn.model_selection.StratifiedKFold`
  splits, recording one manifest entry per fold, is the natural next step
  for publication-grade cross-validated numbers.
- **Unlabeled wafers**: WM811K ships a large fraction of wafers with no
  `failureType` (empty array in the source encoding). These are validated,
  cached, and counted in W1/W4, but excluded from supervised training in
  W5/W6 — they are never silently dropped from the dataset, only from the
  labeled-training subset. A semi-supervised extension (pseudo-labeling,
  or scoring them with the trained models for engineer review) is a
  reasonable next feature.

## 9. Validation performed

- Every `.py` file compiles clean (`python -m py_compile`).
- The full pipeline (`main.py`, stages W1→W8→reports) was run end-to-end
  against a synthetic, schema-identical stand-in for `LSWMD.pkl`
  (300 wafers, `scripts/generate_synthetic_wm811k.py`) with `shap`
  installed — every non-deep-learning stage completed, every artifact
  cached, the manifest finalized correctly, and `main.py`'s own exit code
  was 0.
- **W6 (deep learning) was validated as a graceful-skip path, not
  execution-tested**: PyTorch could not be installed in the development
  sandbox (a disk-space constraint hit mid-download), so W6 correctly
  logged a warning and recorded itself as `skipped` rather than `failed`,
  and every downstream stage (W7, W8, reports) correctly detected this and
  produced classical-model-only output. The CNN architecture, training
  loop, and Grad-CAM code were written and reviewed but not run against
  real tensors — install `torch` and run `python main.py` to exercise
  that path for the first time.
- All 14 dashboard scripts (`app.py` + 13 pages) were exercised via
  Streamlit's `AppTest` harness against that cached (W6-skipped) run —
  zero exceptions on any page, including the Deep Learning and
  Explainability pages' "W6 was skipped" messaging paths.
- A schema bug was caught by this testing and fixed: the initial W1
  validator excluded `"none"` (the WM811K label for "no defect pattern")
  from its own allowed-label list, causing every `none`-labeled wafer to
  be rejected as an unknown label. Fixed by validating against the full
  `dataset.label_classes` list, which already includes `"none"`.
- A path-resolution bug in `ManifestWriter.record` (relative paths
  computed against the wrong base when a stage passed a CWD-relative
  rather than absolute path) was caught by the W1→W2 integration test and
  fixed by resolving both sides to absolute paths before computing the
  stored relative path.
- Two rare-class edge cases were caught while validating against a
  smaller (300-wafer) synthetic sample where WM811K's naturally rare
  `Near-full` class had only one example: (1) a stratified train/test
  split cannot place a singleton class in both splits, so W5 now falls
  back to a non-stratified split with a logged warning whenever any
  class has fewer than 2 examples; (2) a classical model whose training
  fold never saw that class produces a `predict_proba` output narrower
  than the full label space, which was silently misaligning probability
  columns — fixed by mapping each model's `.classes_` onto the full label
  space explicitly rather than assuming every model saw every class.
  Both fixes are general, not synthetic-data-specific — the real WM811K
  dataset has this same `Near-full`-is-rare property.
- **A memory architecture bug was caught by real-world usage on the
  actual 811K-wafer dataset** (not by testing in this sandbox, which
  cannot run 811K wafers through this pipeline in a single session) — W2
  was eagerly precomputing a 3-channel tensor encoding for every wafer
  up front, which at real scale allocated ~9.3GB of anonymous heap memory
  for something only needed by optional CNN training. Fixed by streaming
  W1's raw wafer storage, fusing W2's denoise+canonicalize into a single
  memmap-writing pass, and moving tensor encoding to on-the-fly per-sample
  computation inside W6's DataLoader. The fix was then validated end-to-end
  against a 60,000-wafer run on a 3.9GB-RAM machine — see §7 for the
  measured peak-RSS numbers per stage.

None of this substitutes for running the platform against the real
WM811K dataset — class balance, feature scales, model capacity, and (most
importantly) whether the hand-engineered feature set actually separates
the real defect patterns as cleanly as it separates the synthetic ones
all need revisiting once real `LSWMD.pkl` data is loaded. The synthetic
generator's patterns are, by construction, cleaner and more separable than
real fab data — do not read the smoke-test's >99% classical-model accuracy
as a claim about real-world performance.
