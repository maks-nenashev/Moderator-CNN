# Cross-domain equine re-identification — reproducibility package

**Maksym Nenashev** · Moderator-CNN / FindWay  
Manuscript: *Cross-domain equine re-identification: metric adaptation, geometric verification and threshold transfer*, V6.1.4  
Research package: **v1.0.0 (release candidate)**  
Original experimental repository revision: `78139b00efc3023700c0fbbe45008925be7da793`  
Repository: https://github.com/maks-nenashev/Moderator-CNN  
ORCID: https://orcid.org/0009-0005-6517-7266

## What this release reproduces

This is a numerical reproducibility package for the manuscript, not an image dataset, production release, or claim of prospectively validated biometric identification. It reproduces verification ROC/AUC, EER and empirical/fixed-threshold TAR/FAR, retrieval metrics, shortlist sweeps and abstention counts, fusion logits, score distributions and identity-block bootstrap intervals from preserved scores. It includes a hash-verified seed-42 residual adapter and HAF frozen/adapted embeddings, with a direct numerical reconstruction of the adapter output. The original PyTorch training and inference code is preserved separately.

The manuscript's development cohort has **41 provisional groups; 184 source images after the two-group exclusion; 167 successful head crops**. The labels are proxies, not independently established biological identities. The HAF external protocol has **11 documented horses, 22 videos, 88 cropped images, 44 gallery and 44 query images, 1,936 comparisons (176 genuine, 1,760 impostor)**. The cross-condition subset consists of the nine horses with both pain and no-pain videos. Simulated unknown queries remove the correct ID from the same gallery; they do not represent a separately recruited unknown cohort.

## Quick start (CPU, no inference or downloads at execution time)

Python 3.12; tested with the pinned numerical dependencies in requirements.txt. Install the dependencies in a new environment; the reproduction itself needs no network, images, GPU, torch, third-party model weights or database.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce.sh
```

All input file hashes are checked first. Outputs are written to `reproduced/` (or an explicit output directory supplied as the first argument). The run re-evaluates 5,000 identity-block bootstrap replicates, including the MegaDescriptor comparisons; it can take a few minutes on CPU. `scripts/verify_results.py` compares the regenerated numeric tables to archived references using stated floating-point tolerances. The per-query rows number 10,560 across the two HAF cohorts, known/simulated unknown modes, methods and shortlist depths; they are not independent subjects.

## Directory guide

| Path | Purpose |
|---|---|
| `data/external_haf_protocol/0/` | Original 88-row manifest and 1,936-row pair protocol, including original public ZIP member paths and image SHA-256. |
| `data/development_manifest.csv` | 184 source records with new sample pseudonyms, provisional group, split and detection status. No source path, URL, image hash or photograph. |
| `data/development_pair_scores.csv` | 1,716 preserved selected training/validation/test pair records with pseudonymized IDs, original frozen scores, LoFTR features, reconstructed adapter cosine, sampling strata and timings. No private embeddings. |
| `data/runs/equine_v5/metric_v1/` | Exact seed-42 adapter checkpoint, HAF adapted descriptors and pair scores, training history and saved metrics. |
| `data/runs/equine_v5/fusion_model_v*/` | Numeric configs and score tables for F1, F2, F3. Score is decision-function logit, not calibrated probability. No joblib/pickle models. |
| `data/runs/haf2024/` | Frozen DINO/LoFTR scores, HAF frozen embeddings, original configurations/metrics and baseline search statistics. |
| `data/mega/` | MegaDescriptor MD-Config and MD-Square numerical output scores and metrics for non-commercial research comparison; no model checkpoint or model-derived embeddings. |
| `data/seed_metrics_from_console.json` | Recorded results for seeds 42, 7, 17, 73, 101; not new independent trials or independently re-trained checkpoints. |
| `reference/` | Prior numerical output tables and conditional bootstrap results; pilot aggregate evidence only. |
| `scripts/` | Portable numerical re-analysis, HAF extraction, seed summary, result tests. |
| `original_code/` | Archived research scripts and limited horse service dependency snapshot; reference for training/inference with original host resources, not the production tree or a runnable standalone environment. |
| `source_provenance.json` | Original revision, recorded model digests and hashes of 72 original audit entries verified during preparation. |
| `SHA256SUMS` | Integrity manifest of the actual release files; distinct from the original audit archive hashes. |
| `PUBLICATION.md` | Author checks, Git release/tag procedure and manuscript availability wording. |

The primary HAF model order is frozen DINOv2, LoFTR, M01, F1, F2, F3. The expected full-cohort AUCs are respectively **0.7816535382, 0.7638074638, 0.8538481405, 0.6861021436, 0.8016302944, 0.8568988895**. The M01 checkpoint SHA-256 is `db4670a3ad309fb49b2288cbc97b94271cb5856fdead1876ac4a0c1089a7fbbd`. Original thresholds are locked on development validation; do not calibrate on HAF.

## Obtain the external image protocol

Use the original HAF 2024 deposit: https://doi.org/10.5281/zenodo.17389614 (Zenodo record 17389614, version v1; CC BY 4.0). Download both named ZIP files from the original deposit into one directory, then run:

```bash
python scripts/prepare_haf.py /path/to/original_zips /path/to/new/evaluation_v1
```

The script selects the 88 precise original members and verifies every image SHA-256. Do not select substitute frames. The original archive names are in the manifest.

For full image inference, additionally obtain the relevant original third-party code and exact checkpoints independently, under their respective terms, and configure the original scripts' path variables in an isolated research environment. The archived inference environment used Python 3.12.3, PyTorch 2.13.0+cpu, OpenCV 4.14.0, Kornia 0.8.3, Ultralytics 8.4.124 and timm 1.0.28 (MegaDescriptor). Original model hashes are in source_provenance.json. The original scripts expect the Moderator-CNN layout and local weights, sometimes refuse to overwrite existing output directories, and are not launched in the numerical quick start. No automatic download is performed. A new complete image inference was not performed while preparing this release.

## Scope of verification

- Numerical analysis of the archived scores, not a fully independent reproduction from source photographs.
- Original private advertisement photos, development embeddings, original source paths, raw crop coordinates, raw image hashes, detector weights, and restricted third-party weights are withheld. The transformed development score file was generated from the checked original audit and uses new sample identifiers. Its checksum necessarily differs from the original feature CSV.
- No claims of independent label verification, population-level generalization, calibrated open-set identification, or end-to-end HAF localization.
- The five-seed summary is derived from recorded run results; it cannot establish split-level robustness. Early pilot aggregate evidence is included for reference, but not every historical preprocessing operation was recoverable.
- MegaDescriptor results use saved scores; the earlier private audit checked score/embedding consistency. The public reproduction does not distribute its embeddings or regenerate its neural features.
- The seed-42 learned adapter is distinguished from upstream model weights. Publication requires the author's confirmation that they may distribute the adapter and the derived numeric records.

## Attribution and terms

HAF dataset: Jensen, Dan Børge; Lindegaard, Casper; Gleerup, Karina; Olsen, Lea Schønberg (2025), HAF 2024 — Horse pain and no pain — cropped images (25 fps). Zenodo. https://doi.org/10.5281/zenodo.17389614. Source license: https://creativecommons.org/licenses/by/4.0/. This package uses selected frame identifiers, labels and derived research results; source images are not included.

MegaDescriptor-T-224: Bohemian Visual Recognition Alliance, https://huggingface.co/BVRA/MegaDescriptor-T-224, revision 3ea58ff6c6195bc748bb86c111ff40c32bdddcba; upstream model card identifies CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/). See Čermák et al., *WildlifeDatasets: An open-source toolkit for animal re-identification*, WACV 2024, DOI 10.1109/WACV57701.2024.00585. Use the MegaDescriptor-related materials only for non-commercial research, pending any further rights confirmation. No upstream checkpoint is included; the model card license is not inferred from timm configuration metadata.

Other upstream components: DINOv2 (Oquab et al.), LoFTR (Sun et al.), YOLOv8 (Ultralytics), with citations in the manuscript. Nothing here relicenses third-party material. The author should confirm release permissions and select author-owned code/artifact licensing consistent with the repository before publishing. See PUBLICATION.md. This candidate is not yet a public deposit.
