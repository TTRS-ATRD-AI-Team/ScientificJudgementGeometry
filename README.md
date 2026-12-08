# Scientific Judgment Geometry

Minimal reproducibility code for the AAAI 2027 submission.

This archive contains only the code and configuration files needed to reproduce the experiments reported in the paper. It intentionally excludes:

- raw or processed datasets;
- dataset collection or download code;
- trained parameters and checkpoints;
- cached embeddings and other generated artifacts;
- plotting code and paper figures;
- unit tests and smoke-test utilities;
- exploratory, failed, pilot, or unreported experiments;
- paper sources and auxiliary Markdown reports.

All commands below must be run from the repository root.

## 1. Repository layout

```text
configs/
  train.yaml                         full model
  ablation/*.yaml                    four reported ablations
  concern_taxonomy.json              26 concern families
  tradeoff_taxonomy.json             normalized trade-off labels
  action_normalization.json          normalized action labels
scripts/
  build_judgment_episodes.py          raw review to structured episode extraction
  prepare_episodes.py                validation, normalization, and deduplication
  train_encoder.py                   SciBERT dual-branch training
  export_representations.py          raw and residualized representation export
  evaluate_probes_and_ablations.py   representation diagnostics and Table 5
  prepare_decoder_embeddings.py      frozen raw-review representations
  evaluate_decoders.py               paper-disjoint raw-review z_J readout
  evaluate_domain_transfer.py        leave-one-domain-out probes
  evaluate_geometry.py               distance, neighborhood, and interpolation tests
  evaluate_manifold.py               intrinsic dimension, reconstruction, and null tests
  prepare_temporal_reviews.py        fixed accepted-ICLR three-review sample
  extract_and_encode_temporal_reviews.py  temporal extraction and frozen encoding
  evaluate_temporal_convergence.py   dispersion, density, entropy, and HC3 models
  temporal_common.py                 temporal I/O and metric utilities
src/scientific_judgment_geometry/
  data/                               source/episode schemas and training dataset
    processors/                       LLM completion and structured extraction
  models/                             encoder, projection heads, and losses
  training/                           sampler, objective, and trainer
  evaluation/                         shared probe and intrinsic-dimension routines
```

Generated files are written under `artifacts/` by the commands below. That directory is not part of the submission.

## 2. Environment

The reference code targets Python 3.11. A CUDA-capable GPU is strongly recommended for SciBERT training and representation export.

The reported neural training and representation export runs used a single 24-GB NVIDIA GeForce RTX 4090 under Linux. The remaining scikit-learn analyses ran on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

The first model run loads `allenai/scibert_scivocab_uncased` through Hugging Face Transformers. In an offline environment, place that model in the local Hugging Face cache in advance.

## 3. Inputs not included in the archive

### 3.1 Structured episode JSONL

`<RAW_EPISODES.jsonl>` contains one JSON object per line with the following fields:

```json
{
  "episode_id": "unique episode identifier",
  "source": "source corpus",
  "domain": "scientific domain",
  "research_object": "paper or proposal title",
  "claim": "claim being evaluated",
  "evidence": ["evidence statement"],
  "concerns": ["normalized concern label"],
  "evaluation_criteria": ["normalized criterion label"],
  "tradeoffs": ["normalized trade-off label"],
  "recommended_action": "normalized action label",
  "decision": "audit metadata only",
  "confidence": 0.0
}
```

`episode_id`, `source`, and `research_object` must be non-empty. `confidence` must be between 0 and 1. Empty optional lists are represented by `[]`.

The preparation step adds:

- `source_group_id`, used to bind exact duplicates during corpus auditing;
- `is_near_duplicate`, an audit flag for retained near-duplicate episodes.

The paper's cleaned corpus contains 9,894 episodes from 43 domains. It is obtained from 10,232 input episodes after rejecting 338 invalid records. Four near-duplicate groups, covering eight retained episodes, are marked for group-aware evaluation.

### 3.2 Original source-review JSONL

`<SOURCE_DOCUMENTS.jsonl>` is required only for the direct frozen-readout
experiment. Its row order must match the uncleaned
`<RAW_EPISODES.jsonl>` produced by extraction. Each row must contain:

```json
{
  "source": "source corpus",
  "source_id": "review-level source identifier",
  "review_id": "review identifier",
  "title": "paper or proposal title",
  "review_text": "original review text",
  "metadata": {"doi": "when available", "paper_id": "when available"}
}
```

The script first aligns each source row to the row-matched raw episode,
then joins cleaned episodes by `episode_id`. Duplicate episode IDs are
resolved only by exact structured-trace signature. All 9,894 reported
episodes must match a non-empty original review; there is no formatted-trace
fallback. Paper groups are resolved from DOI or paper ID when available,
then from `source_id` with its review suffix removed.

The same file can be used to reconstruct `<RAW_EPISODES.jsonl>` when it
also supplies `source_url` and `source_id`. The extractor accepts the
additional optional fields declared in
`src/scientific_judgment_geometry/data/schema.py`.

### 3.3 Raw review to structured episode

The reported episode-construction run used
`Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` through an OpenAI-compatible endpoint.
Set `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `LLM_MODEL` in the
environment; do not place credentials in files. The client sends the
first 4,000 review characters, requests at most 4,096 output tokens,
disables thinking, retries up to three times, and does not explicitly
override the provider's sampling temperature.

```bash
python scripts/build_judgment_episodes.py \
  --source-documents <SOURCE_DOCUMENTS.jsonl> \
  --output artifacts/data/judgment_episodes_raw.jsonl \
  --model Qwen/Qwen3.5-35B-A3B-GPTQ-Int4
```

The script uses the submitted concern, action, and trade-off codebooks,
caches parsed JSON by review hash, reports empty fields, and counts any
keyword fallbacks. The reported 10,232-record run had zero fallbacks.
Raw source reviews and cached model responses are intentionally excluded
from this archive.

## 4. Prepare the episode corpus

```bash
python scripts/prepare_episodes.py \
  --episodes <RAW_EPISODES.jsonl> \
  --output artifacts/data/judgment_episodes_cleaned.jsonl \
  --summary artifacts/data/cleaning_summary.json
```

The default near-duplicate threshold is 0.92. Do not reorder the cleaned JSONL between training and representation export.

## 5. Train the full model and reported ablations

The configuration files contain the complete optimization settings. Each run writes only `latest.pt` because epoch-by-epoch checkpoint retention is disabled.

### 5.1 Full model

```bash
python scripts/train_encoder.py \
  --data artifacts/data/judgment_episodes_cleaned.jsonl \
  --config configs/train.yaml \
  --concern-taxonomy configs/concern_taxonomy.json
```

The full checkpoint is written to:

```text
artifacts/checkpoints/full/latest.pt
```

### 5.2 Ablations

```bash
python scripts/train_encoder.py \
  --data artifacts/data/judgment_episodes_cleaned.jsonl \
  --config configs/ablation/no_concern_criterion.yaml \
  --concern-taxonomy configs/concern_taxonomy.json

python scripts/train_encoder.py \
  --data artifacts/data/judgment_episodes_cleaned.jsonl \
  --config configs/ablation/no_contrastive.yaml \
  --concern-taxonomy configs/concern_taxonomy.json

python scripts/train_encoder.py \
  --data artifacts/data/judgment_episodes_cleaned.jsonl \
  --config configs/ablation/no_domain_separation.yaml \
  --concern-taxonomy configs/concern_taxonomy.json

python scripts/train_encoder.py \
  --data artifacts/data/judgment_episodes_cleaned.jsonl \
  --config configs/ablation/contrastive_domain_only.yaml \
  --concern-taxonomy configs/concern_taxonomy.json
```

Their checkpoints are written to the correspondingly named directories under `artifacts/checkpoints/ablation/`.

## 6. Export aligned representations

The exporter writes:

- `episode_embeddings.jsonl`: metadata plus raw trained `z_J` and `z_D`;
- `domain_residualized_zj.npy`: Ridge domain residuals followed by row-wise L2 normalization;
- `domain_residualizer.npz`: fitted residualizer;
- `raw_scibert.npy`: mean-pooled pretrained SciBERT baseline, exported once for the full model;
- `representation_manifest.json`: shapes and provenance.

### 6.1 Full model

```bash
python scripts/export_representations.py \
  --episodes artifacts/data/judgment_episodes_cleaned.jsonl \
  --checkpoint artifacts/checkpoints/full/latest.pt \
  --taxonomy configs/concern_taxonomy.json \
  --output-dir artifacts/representations/full
```

### 6.2 Ablations

```bash
python scripts/export_representations.py \
  --episodes artifacts/data/judgment_episodes_cleaned.jsonl \
  --checkpoint artifacts/checkpoints/ablation/no_concern_criterion/latest.pt \
  --taxonomy configs/concern_taxonomy.json \
  --output-dir artifacts/representations/no_concern_criterion \
  --skip-raw-scibert

python scripts/export_representations.py \
  --episodes artifacts/data/judgment_episodes_cleaned.jsonl \
  --checkpoint artifacts/checkpoints/ablation/no_contrastive/latest.pt \
  --taxonomy configs/concern_taxonomy.json \
  --output-dir artifacts/representations/no_contrastive \
  --skip-raw-scibert

python scripts/export_representations.py \
  --episodes artifacts/data/judgment_episodes_cleaned.jsonl \
  --checkpoint artifacts/checkpoints/ablation/no_domain_separation/latest.pt \
  --taxonomy configs/concern_taxonomy.json \
  --output-dir artifacts/representations/no_domain_separation \
  --skip-raw-scibert

python scripts/export_representations.py \
  --episodes artifacts/data/judgment_episodes_cleaned.jsonl \
  --checkpoint artifacts/checkpoints/ablation/contrastive_domain_only/latest.pt \
  --taxonomy configs/concern_taxonomy.json \
  --output-dir artifacts/representations/contrastive_domain_only \
  --skip-raw-scibert
```

## 7. Run the reported evaluations

### 7.1 Representation diagnostics and ablations

```bash
python scripts/evaluate_probes_and_ablations.py \
  --full-dir artifacts/representations/full \
  --variant no_concern_criterion=artifacts/representations/no_concern_criterion \
  --variant no_contrastive=artifacts/representations/no_contrastive \
  --variant no_domain_separation=artifacts/representations/no_domain_separation \
  --variant contrastive_domain_only=artifacts/representations/contrastive_domain_only \
  --output artifacts/results/probes_and_ablations.json
```

This reproduces the factor-probe and domain-leakage comparison as well as the ablation table.

### 7.2 Direct decoding from raw review representations

First encode the original review text through the frozen trained model:

```bash
python scripts/prepare_decoder_embeddings.py \
  --checkpoint artifacts/checkpoints/full/latest.pt \
  --episodes artifacts/data/judgment_episodes_cleaned.jsonl \
  --raw-episodes <RAW_EPISODES.jsonl> \
  --source-documents <SOURCE_DOCUMENTS.jsonl> \
  --output-dir artifacts/decoder
```

Then train and evaluate the reported linear and small-MLP decoders:

```bash
python scripts/evaluate_decoders.py \
  --episodes artifacts/data/judgment_episodes_cleaned.jsonl \
  --concern-taxonomy configs/concern_taxonomy.json \
  --action-map configs/action_normalization.json \
  --output-dir artifacts/decoder
```

The deterministic split is paper-group-disjoint with 80/10/10 train,
validation, and test proportions. The reported split contains
7,971/983/940 episodes. The output is
`artifacts/decoder/decoder_readout.json`.

### 7.3 Leave-one-domain-out transfer

```bash
python scripts/evaluate_domain_transfer.py \
  --representation-dir artifacts/representations/full \
  --taxonomy configs/concern_taxonomy.json \
  --output artifacts/results/domain_transfer.json
```

### 7.4 Distance, neighborhood, and interpolation geometry

```bash
python scripts/evaluate_geometry.py \
  --zj-path artifacts/representations/full/domain_residualized_zj.npy \
  --embeddings artifacts/representations/full/episode_embeddings.jsonl \
  --raw-scibert artifacts/representations/full/raw_scibert.npy \
  --output-dir artifacts/results/geometry
```

The defaults reproduce the reported 50,000-pair distance analysis, neighborhood consistency at `k = 5, 10, 20, 50`, 1,000 bootstrap resamples, and frozen-probe interpolation analysis.

### 7.5 Compactness, local reconstruction, and nonlinear residual structure

```bash
python scripts/evaluate_manifold.py \
  --zj-path artifacts/representations/full/domain_residualized_zj.npy \
  --embeddings artifacts/representations/full/episode_embeddings.jsonl \
  --output-dir artifacts/results/manifold
```

This command reproduces:

- PCA95, participation-ratio, and maximum-likelihood intrinsic dimension;
- held-out global-versus-local PCA reconstruction;
- held-out linear and quadratic prediction of PCA residuals;
- 100 matched noisy linear-subspace null datasets.

Tangent-space variation is not part of the final paper and is therefore not included in this minimal archive.

### 7.6 Temporal ReviewBench application

Place ReviewBench ICLR revision
`7d1b399bd7297318a2d6284b5349326166702530` in the normalized yearly
JSONL form `data/temporal/raw/iclr_<YEAR>_reviews.jsonl`. Each row contains
the paper/year identifiers, decision, one official review identifier,
`review_content_raw`, rating/confidence metadata, title, and abstract.
Dataset download code and the data themselves are intentionally excluded.

```bash
python scripts/prepare_temporal_reviews.py \
  --config configs/temporal_review_convergence.yaml

python scripts/extract_and_encode_temporal_reviews.py \
  --config configs/temporal_review_convergence.yaml \
  --sample full

python scripts/evaluate_temporal_convergence.py \
  --config configs/temporal_review_convergence.yaml \
  --sample full
```

The configuration selects accepted ICLR papers from 2020--2026 with at
least three official reviews of at least 80 normalized English words,
then deterministically retains three reviews with base seed 42. The
analysis reports fixed-three-review within-paper dispersion, descriptive
same-year kNN distance, structured-label entropy, 1,000 paper-level
bootstrap resamples, a 2020--2022 versus 2024--2026 HC3 model excluding
2023, and a separate all-year trend model. Temporal SciBERT denotes the
trained encoder backbone's pooled state for the extracted trace.

## 8. Which representation is used where?

This distinction is important for reproducing the paper.

| Evaluation | Representation |
|---|---|
| Direct review readout | raw-review trained `z_J` under exact pairing and a paper-group-disjoint split |
| Factor probes and domain leakage | formatted-trace domain-residualized `z_J`; raw `z_D`; fresh pretrained SciBERT; random baseline |
| Leave-one-domain-out transfer | formatted-trace domain-residualized `z_J`; raw `z_D`; fresh pretrained SciBERT |
| Distance and neighborhood geometry | domain-residualized, L2-normalized `z_J` and matched baselines |
| Interpolation | domain-residualized, L2-normalized `z_J` |
| Intrinsic dimension and nonlinear-structure tests | domain-residualized, L2-normalized `z_J` |
| Ablations | domain-residualized, L2-normalized `z_J` from each separately trained variant |
| Temporal application | raw `z_J` (primary) and fine-tuned pooled SciBERT state; correctly residualized `z_J` is an implementation-boundary audit |

Residualization fits unnormalized `z_J` as a function of sorted one-hot
domain indicators using Ridge regression with `alpha = 1.0`, subtracts
the predicted domain component, and only then L2-normalizes each residual
vector. The temporal application is single-domain, so its primary
judgment representation is raw row-normalized `z_J`.

## 9. Paper-to-code map

| Paper result | Entry point | Primary output |
|---|---|---|
| Corpus filtering and duplicate accounting | `prepare_episodes.py` | `cleaning_summary.json` |
| Representation probes and domain leakage | `evaluate_probes_and_ablations.py` | `probes_and_ablations.json` |
| Raw review readout | `prepare_decoder_embeddings.py`, `evaluate_decoders.py` | `decoder_readout.json` |
| Leave-one-domain-out transfer | `evaluate_domain_transfer.py` | `domain_transfer.json` |
| Distance alignment, ranking, and neighborhood consistency | `evaluate_geometry.py` | `geometry_validation_results.json` |
| Frozen-probe interpolation | `evaluate_geometry.py` | `geometry_validation_results.json` |
| Intrinsic dimension, local PCA, quadratic residual gain, and nulls | `evaluate_manifold.py` | `manifold_validation_results.json` |
| Four training ablations | ablation YAML files, `evaluate_probes_and_ablations.py` | `probes_and_ablations.json` |

## 10. Reference values

The following rounded values are useful for checking a complete reproduction. Small numerical differences can arise from GPU kernels and library versions.

### Representation diagnostics

| Representation | Factor probe | Domain leakage | Distance correlation | Neighborhood consistency |
|---|---:|---:|---:|---:|
| residualized `z_J` | 0.982 | -0.014 | 0.675 | 0.628 |
| `z_D` | 0.737 | 0.816 | 0.043 | 0.374 |
| raw SciBERT | 0.859 | 0.333 | 0.321 | 0.347 |
| random | 0.522 | -0.020 | -0.007 | 0.209 |

### Direct raw-review readout

Rows below use the exact episode pairing and paper-group-disjoint test
split. Action uses accuracy; the other rows use macro F1 and macro
AUROC over valid labels.

| Target | Linear F1 | Linear AUROC | MLP F1 | MLP AUROC |
|---|---:|---:|---:|---:|
| criterion | 0.539 | 0.716 | 0.529 | 0.683 |
| grouped concern | 0.494 | 0.715 | 0.493 | 0.700 |
| raw concern | 0.290 | 0.702 | 0.281 | 0.692 |
| trade-off | 0.248 | 0.712 | 0.231 | 0.693 |
| action accuracy | 0.426 | NA | 0.422 | NA |

### Domain transfer

| Representation | Macro F1 | Micro F1 |
|---|---:|---:|
| residualized `z_J` | 0.790 | 0.943 |
| raw SciBERT | 0.495 | 0.670 |
| `z_D` | 0.356 | 0.505 |

### Compactness and nonlinear structure

- PCA95 dimension: 33.
- Participation ratio: 20.38.
- Maximum-likelihood intrinsic dimension: 18.41.
- Rank-5 global held-out reconstruction error: 0.767.
- Rank-5 local errors for neighborhood sizes 20, 50, and 100: 0.414, 0.437, and 0.468.
- Quadratic held-out residual gains at ranks 10, 15, and 20: 0.099, 0.149, and 0.168.
- Selected local-reconstruction gaps and the rank-20 quadratic gain exceed the 100-null comparison with minimum-resolution empirical `p = 0.0099`.
- Selected interpolation paths have mean monotonicity 0.9766.

At rank 20, the audited local-minus-global advantages are 0.1265,
0.0886, and 0.0438 for `k = 20, 50, 100`; the quadratic residual gain is
0.1678. Each exceeds all 100 matched null values (`p = 1/101`).

### Temporal application

- Raw `z_J` pre/post coefficient: -0.02656, 95% CI
  [-0.03574, -0.01738], `p = 1.43e-8`; adjusted relative contraction
  3.76%.
- Fine-tuned SciBERT pre/post coefficient: -0.01411, 95% CI
  [-0.02380, -0.00442], `p = 0.00432`; adjusted relative contraction
  1.31%.
- Raw `z_J` centered-year coefficient: -0.006906, 95% CI
  [-0.009030, -0.004783], `p = 1.84e-10`.
- Correctly residualized `z_J` boundary audit: pre/post coefficient
  0.001302 (`p = 0.802`) and centered-year coefficient -0.001562
  (`p = 0.197`).

### Ablations

| Variant | PCA95 | Factor probe | Distance-similarity correlation | PCA50 kNN50 overlap |
|---|---:|---:|---:|---:|
| full | 33 | 0.982 | -0.730 | 0.991 |
| no concern/criterion | 25 | 0.837 | -0.696 | 0.990 |
| no contrastive | 45 | 0.991 | -0.685 | 0.948 |
| no domain separation | 38 | 0.985 | -0.700 | 0.984 |
| contrastive + domain only | 9 | 0.753 | -0.639 | 0.973 |

## 11. Reproducibility notes

- Keep the cleaned episode order fixed across all runs.
- Use the same cleaned file for full-model and ablation training.
- Preserve row alignment between raw episodes and source documents, join
  cleaned episodes by exact episode ID, and keep resolved paper groups
  disjoint in the direct-readout split.
- Do not use raw `z_J` for the geometry and transfer tables; those experiments use the domain-residualized reference frame.
- Do not residualize the direct-readout `z_J`; that table intentionally measures information directly accessible in the raw trained representation.
- For any residualized representation, subtract the stored domain
  prediction from unnormalized `z_J` before row-wise L2 normalization.
- All supplied configurations and evaluation scripts default to seed 13.
- No data, trained parameters, cached representations, or precomputed results are required to be present inside this code archive.
