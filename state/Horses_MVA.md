# STATE — FindWay / Moderator-CNN: Equine Metric Adapter → Production Integration

**Owner:** Maksym Nenashev  
**Research handoff:** 2026-12-27 (Europe/Warsaw)  
**Status:** trained and externally evaluated research checkpoint; production integration NOT completed or verified.  
**Canonical paper:** MVA_Equine_V6_1_4, *Cross-domain equine re-identification: metric adaptation, geometric verification and threshold transfer*.  
**Repository:** https://github.com/maks-nenashev/Moderator-CNN  
**Host workspace:** `~/Moderator-CNN` on Maksym's ThinkPad. All repository paths below are relative to that root unless marked otherwise.

---

## 0. Instructions for the receiving engineering assistant

The next chat is an implementation task, not a new paper-writing or model-training task. Resume from the existing repository. The goal is to make the trained equine metric adapter available as a **versioned retrieval signal** in the real FindWay visual search subsystem, then validate the integration before enabling any new automated decisions.

- Keep existing horse/dog/cat/item endpoints, vector spaces, model loaders and moderation behavior intact.
- Use the author's CPU-first, offline, modular architecture. Do not fetch models at runtime or automatically retrain.
- Start by inspecting the live repository, tests, Docker configuration and model registry; the source snapshots in this document are historical, not a claim about today's deployment.
- Work on an integration branch; do not merge to main, overwrite weights, change live thresholds, migrate data, or deploy without explicit approval.
- Preserve the original research artifact directories and original seed-42 checkpoint. Never choose a different seed or recalibrate on HAF merely because a metric looks better.
- Do not use any horse biometrics components for human identification. The existing FindWay decision to disable human face identification must remain unaffected.
- Separate candidate retrieval from an identity-confirmation policy. No automated identity assertion from a research threshold. Human review/abstention must be supported.

### Recommended first implementation decision

**Integrate the residual metric adapter (M01) first, in shadow/retrieval-only mode.** Keep frozen DINOv2 and the existing cascade as separately observable comparators. F2 is a useful candidate for a conservative verification experiment; F3 is not a suitable default automatic decision rule, despite its slightly higher AUC. This is a proposed rollout, not a completed change.

---

## 1. Evidence and repository baseline

Snapshot recorded on the experiment host:

- Branch: `feature/virs-v1` tracking `origin/feature/virs-v1`.
- Commit: `78139b00efc3023700c0fbbe45008925be7da793` (short `78139b0`, message `integration global search visual`).
- At the early audit, `deploy.sh` and `docker-compose.yml` had uncommitted changes. Current status must be rechecked; do not discard them.
- Hardware: ThinkPad T14 Gen1, Ryzen 7 PRO 4750U, 8 cores / 16 threads, 32 GB RAM, no CUDA in the research venv.
- Recorded experiment versions: Python 3.12.3, PyTorch 2.13.0+cpu, torchvision 0.28.0+cpu (later baseline environment record), OpenCV 4.14.0, NumPy 2.3.5, scikit-learn 1.9.0, Kornia 0.8.3, Ultralytics 8.4.124 (audit environment), timm 1.0.28 (MegaDescriptor baseline). Verify actual current versions, particularly sklearn serialization compatibility; do not blindly upgrade.

### Evidence labels

- **Archive-verified:** bytes present in the principal V6 audit; I rechecked SHA-256 and sizes for every one of its 72 indexed entries while assembling this handoff. The prior V6 offline analysis also reconstructed the adapter from raw checkpoint storage and fusion scores from numeric configurations.
- **Host-recorded:** file names, measurements or model hashes logged on Maksym's computer, but original large weight bytes/raw images not in the received audit.
- **Proposed:** architecture, target paths, policies and tests to implement next; no claim of integration.

Primary private backups on host:

| Archive | SHA-256 (verified from received ZIP bytes) |
|---|---|
| `~/MVA_research_audit/MVA_equine_V6_audit_20261227_124835.zip` | `d532ea156a4b6ba783e3b59996286b8cb30f4e44c95b03df656ab54047e69077` |
| `~/MVA_research_audit/MVA_equine_V6_megadescriptor_20261227_130615.zip` | `10c5c1839ac768668555362e099de7da992d3d618050ca22498f2ffe860691b4` |
| `~/MVA_research_audit/MVA_equine_research_audit_v1.zip` | `5d7ab67cbf6a105471bd408e5b1f3a7c9b43547790f0227fb5bcbffb63b99f00` |

Principal archive includes `V6_audit_inventory.json`, research scripts, model/state files, config/metrics, pair scores and HAF protocol; it **does not** include all large pretrained weights, source images or cropped images. It is an evidence backup, not a production image.

Additional seed archive reported by host: `~/MVA_research_audit/MVA_equine_V6_multiseed_20261227_125911.zip`; not received in the principal audit. Verify it and its checkpoint contents locally before using. No public research release/Zenodo DOI for the project's own artifacts has been published in this chat.

---

## 2. Exact model artifacts — do not confuse trained adapter with other checkpoints

| Artifact | Actual research/host path | Origin and role |
|---|---|---|
| **M01 metric adapter** | `runs/equine_v5/metric_v1/metric_head.pt` | **New trained model to integrate.** Seed 42; ~99 KiB; PyTorch state_dict + config; 384→32→384 residual head. Archive-verified. |
| F1 fusion | `runs/equine_v5/fusion_model_v1/fusion_model.joblib` + `config.json` | Unweighted logistic fusion using frozen DINO cosine + log inliers; control only, not preferred. Archive-verified. |
| F2 fusion | `runs/equine_v5/fusion_model_v2/fusion_model.joblib` + `config.json` | IPW logistic fusion using frozen DINO cosine + log inliers; possible conservative comparison, still uncalibrated for deployment. Archive-verified. |
| F3 fusion | `runs/equine_v5/fusion_model_v3/fusion_model.joblib` + `config.json` | IPW logistic fusion using **adapted** cosine + log inliers; strong verification AUC but unsafe automatic threshold transfer. Archive-verified. |
| Horse head detector | `models/horse/yolov8_horse_head.pt` | Existing trained YOLOv8 head detector; host-recorded. Not newly trained by M01. |
| DINOv2 ViT-S/14 | `weights/checkpoints/dinov2_vits14_pretrain.pth` | Existing frozen backbone; 384-dimensional descriptor. Host-recorded. Identical recorded SHA to `models/items/embedding/dinov2_vits14_pretrain.pth` but do not modify item registry. |
| LoFTR outdoor | `weights/checkpoints/loftr_outdoor.ckpt` | Existing pretrained matcher; host-recorded. |
| MobileSAM | `models/horse/mobile_sam.pt` | Older experimental/optional mask branch, historical checkpoint record; not needed by M01. |
| Alternate detector file | `models/horse/horse_yolo.pt` | Present in host inventory; not the pinned M01 ROI detector. Do not substitute by filename similarity. |
| ALIKED / LightGlue | `weights/research_baselines/aliked_lightglue.pth` | Historical research artifact; not required by the adapter. |
| MegaDescriptor-T-224 | `~/Downloads/equine_datasets/research_models/megadescriptor_t224/pytorch_model.bin` | Research-only animal ReID comparator; snapshot metadata reports CC BY-NC 4.0. Exclude from production unless a separate suitable license is obtained. Swin-T, 768-D. |

**Exact SHA-256 — verify before loading:**

```text
db4670a3ad309fb49b2288cbc97b94271cb5856fdead1876ac4a0c1089a7fbbd  runs/equine_v5/metric_v1/metric_head.pt
d25d473784526088d1bea26f2be3e8f40eb7f28863efb44185793f74d1d54bb2  runs/equine_v5/fusion_model_v1/fusion_model.joblib
085a17096528cd0c92e310cd86b7fbb9835b227ea158320fe76453ae8777ef58  runs/equine_v5/fusion_model_v2/fusion_model.joblib
4695010a819e2cda13696ccad0d9e4c8b04de5e0d67d3ec4a32ff1f08ff651c3  runs/equine_v5/fusion_model_v3/fusion_model.joblib
3f9276d8fb8576ff69416874affa3d7aace327a8565c27073b54851ca10fb639  models/horse/yolov8_horse_head.pt
b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9  weights/checkpoints/dinov2_vits14_pretrain.pth
21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec  weights/checkpoints/loftr_outdoor.ckpt
62f53e6335d5f8ea4d764c91b442f8daa5ce7f316d388cc890e06c943218190c  MegaDescriptor pytorch_model.bin (research only)
```

The first four checksums were recomputed from actual archived bytes on handoff. The large backbone/detector hashes were recorded on user host; rehash the actual deployment files. Do not download unknown substitute weights. Verify licenses, data-source permissions and permitted use of advertisement-derived weights/embeddings before service deployment and before public distribution. A research release and a production weight bundle should have separate manifests and access controls.

---

## 3. Current application code (historical snapshot)

These existing services were archived; confirm the latest version and their actual router registration before editing.

| Path | Actual behavior in archived code |
|---|---|
| `app/services/horse_vector_service.py` | `HorseVectorService`: local DINOv2, RGB PIL, resize 224×224, ImageNet mean/std, L2 normalization, NumPy 384-vector. Uses CUDA if available, otherwise CPU. |
| `app/utils/model_loader.py` | `load_local_dinov2`: architecture from `~/.cache/torch/hub/facebookresearch_dinov2_main` with `source="local", pretrained=False`; weights from `/app/weights/checkpoints/...` or repo-relative `./weights/checkpoints/...`. Note the hardcoded architecture cache path is distinct from research scripts' hub directory settings; verify Docker mounts and source revision. |
| `app/services/horse_biometrics_service.py` | `HorseBiometricsService.compare_crops`: LoFTR pretrained outdoor, grayscale resize 384×384, confidence strictly >0.25, homography RANSAC reprojection 3.0 px; >=4 valid matches needed, returns count and status; default match threshold 15. |
| `app/services/horse_pipeline.py` | YOLO detection conf=0.50, full clipped ROI, optional MobileSAM, pairwise LoFTR verification. |
| `app/services/horse_cascade_service.py` | Existing cascade: YOLO at 0.50, **tight crop** (15% inset from each edge), frozen DINO cosine, image-level top K=3, winner by largest local inliers, accepts at >=14; in-memory list `gallery_index` contains crop, embedding, ID and path. |
| `app/services/horse_masker.py` | Older optional mask path (original audit). Masking is not part of M01 training. |
| `app/models/horse_biometrics.py` | Historical API router `/horse`, enroll/search via `HorseCascadeService`; singleton initialized at module import in earlier archive. Verify current location, actual registered routes, response schema, auth, limits and persistence. |

### Critical production differences

1. **ROI contract:** M01 was trained on the **full detector ROI** (highest-confidence bbox, clipped to image bounds, conf 0.50, no tight trim, no SAM). The historical online cascade uses a 15% inset on each side, which changes head content and feature distribution. Either introduce a versioned full-ROI retrieval profile or characterize tight-crop performance on a separately frozen validation protocol first. Do not mix full and tight crop embeddings.
2. **Offline LoFTR:** the old service calls `LoFTR(pretrained="outdoor")`, which may trigger remote load if not cached. Research harnesses explicitly intercepted the checkpoint loader and verified the local checkpoint. Production should implement explicit trusted local loading (inspect format/Kornia model constructor and strict state_dict; no monkey patches or hidden network calls in prod). An error must not be interpreted as a legitimate zero-inlier result.
3. **Vector compatibility:** both frozen and adapted vectors are length 384, but different feature spaces. A pre-existing vector database cannot be queried with adapted vectors against frozen gallery vectors. Preserve frozen namespace and build a separate adapted index; do not alter existing column values in place.
4. **Gallery lifecycle:** historical in-memory list is not durable, shared, or bounded; do not treat it as a distributed production registry. Check actual Rails/pgvector persistence or existing VIRS integration. Use idempotent enqueue/upsert and model version metadata; do not store live PIL objects in a persistent vector index.
5. **Threading/concurrency:** LoFTR is expensive on CPU; do not run unbounded local verification inside a synchronous request worker or duplicate all model instances per request. Audit process lifecycle, queue, timeouts, worker concurrency and memory before change.
6. **Threshold semantics:** 14/15 counts are legacy baseline behavior. New validation thresholds 0.51869 and -0.74948 are not authorization for reliable identity decisions. No generic conversion of a cosine/logit into probability.

Frozen DINOv2 formula: preprocess RGB PIL with `Resize((224,224))`, `ToTensor()`, normalization mean [0.485,0.456,0.406], std [0.229,0.224,0.225]. Backbone in eval, L2 normalize. Use identical input transforms with correct torchvision/PIL interpolation behavior; do not silently insert center cropping, aspect-preserving padding, new color or normalization conventions.

---

## 4. M01 model contract and training

### Architecture

`z` = frozen normalized DINOv2 descriptor (384).
`z_a = L2_normalize(z + alpha * W_up * GELU(W_down * z))`.

- `down`: Linear(384,32,bias=False), weight shape (32,384).
- `up`: Linear(32,384,bias=False), weight shape (384,32).
- `alpha=0.25`, standard exact GELU (PyTorch default); output 384 L2 normalized.
- 24,576 learned parameters. No classifier, softmax, class table, new DINO backbone or face-ID head. Supports unseen horses as a metric, not as a trained identity classifier.
- Original up matrix initialized to zero. Frozen input L2 normalized before transformation; use float32 at inference.
- Saved `metric_head.pt` is a dict with `state_dict` and `config`; state dict keys `down.weight`, `up.weight`. Strict load; enforce shape/config/hash. No use of arbitrary pickle code. Use `torch.load(..., weights_only=True)` on validated locally trusted artifact and `load_state_dict(strict=True)`.

### Verified config

```json
{
  "seed": 42,
  "input_dimension": 384,
  "hidden_dimension": 32,
  "alpha": 0.25,
  "temperature": 0.1,
  "learning_rate": 0.003,
  "weight_decay": 0.01,
  "regularization": 0.1,
  "selected_epoch": 51,
  "selected_validation_auc": 0.9755265097157041
}
```

Training script `research/equine_v5/train_metric_head.py`. AdamW, max 100 epochs, early-stopping patience 15, checkpoint selected ONLY by validation AUC. Supervised contrastive objective with anchor weight proportional to inverse identity-group count normalized to sum 1; regularization 0.1 times mean squared L2 drift from original embedding. Train frozen cached embeddings (no detector/backbone training). Do not import this training script into the application: it runs experiments at module top-level and checks output directories. Extract inference class only.

Minimal proposed inference implementation (copy only after live architecture audit; not deployed):

```python
import torch
from torch import nn
from torch.nn import functional as F

class EquineMetricAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(384, 32, bias=False)
        self.up = nn.Linear(32, 384, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        # validate input shape, finite values and nonzero norms outside this module
        z = F.normalize(x.float(), dim=1)
        return F.normalize(z + 0.25 * self.up(F.gelu(self.down(z))), dim=1)
```

In real service: use a verified pinned artifact path, assert `config` fields and exact shape/keys, check finite tensors, load state strictly, set eval, `torch.inference_mode()`; reject invalid or zero vectors, do not create an arbitrary fallback embedding. Adapter CPU cost has not been separately measured on production host; benchmark it. For reindexing full-ROI frozen vectors compatible with the exact source model/preprocessing, adapter can transform existing embeddings without image inference; if crop source/normalization/checkpoint differs or provenance unknown, re-extract from authorized images.

---

## 5. Data and executable research artifacts

### Development (M01 and fusion training)

`datasets/horse/reid/<folder>/` contains 43 provisional groups and 190 distinct image hashes from classified advertisements in Poland and Ukraine. These are folder-level proxy labels, **not independently verified biological individuals**. Exact detector-source matches: 5 images in groups 1 and 2; exclude both groups (6 images). Remaining 41 groups / 184 source images; detector retained 167.

| Split | Groups | Source | Retained | Genuine pair count | Impostor pair count |
|---|---:|---:|---:|---:|---:|
| train | 25 | 113 | 102 | 173 | 4978 |
| validation | 8 | 37 | 32 | 59 | 437 |
| internal test | 8 | 34 | 33 | 61 | 467 |

Group-disjoint fixed split seed 42, saved `identity_splits.json`; 17 no-detection images not used in embedding comparisons. No proof of complete identity/source independence or complete detector-training exclusion. Development denotes this dataset, not HAF. HAF was never used to fit M01/fusion/scalers or original locked thresholds, but was repeatedly inspected during research.

### HAF 2024 external protocol

Source: DOI `10.5281/zenodo.17389614` / https://doi.org/10.5281/zenodo.17389614. Dataset metadata reports CC BY 4.0; retain attribution and verify scope of use. Host: `~/Downloads/equine_datasets/haf2024/evaluation_v1/` containing `manifest.csv`, `pairs.csv`, `gallery/`, `query/`. Original cropped archives = 14,427 frames, 11 IDs / 22 videos; protocol takes 4 frames per video, gallery 44 + query 44 = 88 crops. Different video for query and gallery per horse, minimum selected frame spacing 32 frames. 176 positive + 1760 negative = 1936 cross-video pairs. Cross-condition subset IDs 1–9 = 36/36, 144+1152 = 1296 pairs. Two remaining IDs use same condition in both videos. HAF crops are provided by dataset, so evaluation did NOT exercise YOLO head detector end-to-end. Horse-30 pose dataset was inspected but excluded from identity training/evaluation (30 video groups not reliable horse IDs).

```text
HAF manifest SHA256: e5991e9c75b378e7ca23f1a174828882ce9dd299adab3dd2b2f81bd2016c1824
HAF pairs SHA256:    bd106ab2159aa0a267b74bc3a0960d253aa65aacdf840accab3f2ff7273dde0d
```

### Script index (all paths to existing research scripts unless noted)

| Script | Purpose / output |
|---|---|
| `research/equine_v5/prepare_development.py` | Detect full ROI, split groups, save manifest, crops, frozen embeddings. Output `runs/equine_v5/development_v1/`. |
| `research/equine_v5/train_metric_head.py` | M01 train and select adapter + evaluate development and HAF; output `runs/equine_v5/metric_v1/`. |
| `research/equine_v5/evaluate_adapted_cascade.py` | M02 cached adapted-shortlist LoFTR14 control; output `runs/equine_v5/metric_cascade_v1/`. |
| `research/equine_v5/prepare_fusion_pairs.py` | Deterministic train genuine/hard/random negatives, exhaustive val/test; writes `fusion_features_v1/pair_protocol.csv`. |
| `research/equine_v5/extract_fusion_features.py` | Resumable local matching for frozen pair list, explicit local checkpoint harness; outputs `pair_features.csv` etc. |
| `research/equine_v5/train_fusion.py` | F1, unweighted. |
| `research/equine_v5/train_fusion_weighted.py` | F2, inverse-probability weighted scaling and logistic. |
| `research/equine_v5/train_fusion_adapted.py` | F3, loads seed-42 adapter; weighted fit using adapted cosine and same LoFTR counts. |
| `research/equine_v5/final_auc_statistics.py` | Paired identity-block bootstrap, output `final_statistics/auc_bootstrap.json`. |
| `research/haf2024/evaluate_dino.py` | E01 frozen backbone, pre-cropped HAF. |
| `research/haf2024/evaluate_loftr.py` | E02 all HAF pair local matches (offline trusted checkpoint). |
| `research/haf2024/evaluate_cascade.py` | E03 cached production-equivalent ranking/threshold at K=3; not complete production latency. |
| `research/equine_v6/evaluate_megadescriptor.py` | Two research-only MegaDescriptor preprocessing variants, local pinned model. |
| `research/equine_v6/` additional five-seed runner / controls | Verify live filenames; scripts were supplied separately. Seed outputs intended `runs/equine_v6/seed_{42,7,17,73,101}/`. Not all bytes in principal V6 audit. |

Additional assistant-side analysis files created for article (not guaranteed copied to host): `analyze_v6.py`, `recompute_bootstrap.py`, `check_mega.py`, `shortlist_sweep.csv`. Their outputs support the canonical manuscript; not runtime dependencies.

### Exact saved output directory contents

- `runs/equine_v5/development_v1/`: `manifest.csv`, `identity_splits.json`, `summary.json`, `embeddings.npz` (167×384, keys embeddings, paths, horse_ids, splits), host `crops/{train,validation,test}/<id>/`. Source/crop hashes logged; images not all in ZIP.
- `runs/equine_v5/metric_v1/`: `metric_head.pt`, `history.csv`, `development_metrics.json`, `metrics.json`, `haf_adapted_embeddings.npz` (88×384 float32, keys paths, embeddings), `haf_pair_scores.csv` (baseline_score, adapted_score).
- `runs/equine_v5/fusion_features_v1/`: `pair_protocol.csv`, `protocol_summary.json`, `pair_features.csv`, `feature_config.json`, `feature_summary.json`. All 1716 pair rows; SHA of `pair_features.csv`: `b69baa651e84d1dbe06b8af2bcc7c90487a631ef21c32e515297327a4a8b9985`. Keys include split, image_a/b, id_a/b, label, dino_score, sampling, pair_idx, inliers_count, log_inliers, latency_ms.
- Each `runs/equine_v5/fusion_model_v{1,2,3}/`: `config.json`, `fusion_model.joblib`, `metrics.json`, `haf_pair_scores.csv`, `haf_query_outcomes.csv`, `haf_cross_condition_outcomes.csv`, `haf_simulated_unknown_outcomes.csv`.
- `runs/equine_v5/metric_cascade_v1/`: `metrics.json`, `full_queries.csv`, `cross_condition_queries.csv`, `simulated_unknown_queries.csv`.
- `runs/equine_v5/final_statistics/`: `auc_bootstrap.json`, `loftr_threshold_control.json`.
- `runs/haf2024/dino_v1/`: `embeddings.npz` (88×384 float64), `pair_scores.csv`, `metrics.json`.
- `runs/haf2024/loftr_v1/`: `config.json`, `metrics.json`, `pair_scores.csv`.
- `runs/haf2024/cascade_v1/`: `metrics.json`, `full_queries.csv`, `cross_condition_queries.csv`, `simulated_unknown_queries.csv`, `statistical_validation.json`.
- `runs/equine_v6/megadescriptor_config_v1/` and `megadescriptor_square_v1/`: `embeddings.npz`, `metrics.json`, `pair_scores.csv`; research only.
- Historically `runs/mva_audit/` has LoFTR raw/masked pair CSVs, SIFT control CSVs, 234-row ablation, SAM diagnostics, raw matches/masks cache. `runs/horse_head_340_prod/` contains detector training args/results. They are separate pilot experiments, not M01 inference inputs.
- `research/equine_v4/collect_stage1.py` appeared in host file inventory; not part of V5 runtime.

Do not run training scripts to get a model that already exists: many deliberately assert that output directory does not exist. Preserve evidence.

---

## 6. Fusion scores — exact deployment mathematics (if enabled for comparison)

Both F2 and F3 were trained from 173 positive + 259 hard negative + 260 random negative = 692 sampled train pairs; full train universe 5151 pairs. Validation 496 and test 528 exhaustive. Inclusion weight for random remaining impostors = 4719/260 = 18.15; all positive/hard negative weights =1, normalized to unit mean for both scaler and logistic. Hard negatives selected by **frozen** cosine even in F3.

Input ordered `x=[cosine, log1p(inliers_count)]`; first coordinate frozen for F1/F2, adapted for F3. Standardize by recorded training means/scales; use **decision_function (logit)**, not sigmoid probability. Log1p is natural logarithm; no sigmoid calibration transfer. For F1 negative first coefficient is a sampling-bias warning.

Numeric configs (read trusted `config.json`; float64 scoring):

| Model | mean vector | scale vector | coefficients | intercept | locked logit threshold |
|---|---|---|---|---|---|
| F1 | [0.6813893657906205, 2.5726876592309176] | [0.13010855493701226, 0.8145909262284846] | [-0.3196216996365067, 1.266948241006837] | -1.2015495741266309 | 0.08432426279443073 |
| F2 | [0.5814259291919358, 2.2561391654056457] | [0.10574732848561176, 0.4109611843766721] | [0.5975033942196211, 0.7409287362613135] | -4.0516659547092075 | -0.9235445874908566 |
| F3 | [0.03378273734500226, 2.2561391654056457] | [0.26480806752275815, 0.4109611843766721] | [3.6803240779368958, 0.18640744080326155] | -7.831620552823607 | -0.7494779916557457 |

```python
# Trusted numeric config; avoids joblib executable deserialization in production.
import numpy as np
def fusion_logit(cosine, inliers, cfg):
    x = np.asarray([cosine, np.log1p(inliers)], dtype=np.float64)
    u = (x - np.asarray(cfg["training_feature_mean"])) / np.asarray(cfg["training_feature_scale"])
    return float(u @ np.asarray(cfg["standardized_coefficients"]) + cfg["intercept"])
```

Check finite cosine and nonnegative integer count; do not use F3 with frozen embeddings or F2 with adapted embeddings. Numeric score formula was reconstructed against all 1936 archived HAF scores for F1/F2/F3 to absolute tolerance 2e-6 (prior offline audit). If joblib is needed for research reproduction, trust only hash-verified artifact and matching dependency version, never accept model files via API.

**Locked pair thresholds (diagnostics only):** frozen cosine 0.8005967802584557, adapted cosine 0.5186928510665894, LoFTR log1p(count)=3.4011973816621555 (29 inliers), fusion as above. These thresholds derive from development validation target FAR≤1%; NOT deployment policy.

---

## 7. Measured evidence and decision tradeoffs

All HAF values below are from the fixed pre-cropped 88-image protocol, not a live-service benchmark. ROC TAR@1% chooses operating point on that evaluation curve and does not guarantee same FAR when deployed. Fixed FAR uses threshold selected on development validation.

### Pair verification — HAF full cohort

| Method | AUC | EER | ROC TAR@FAR≤1% | Fixed TAR | Fixed FAR |
|---|---:|---:|---:|---:|---:|
| Frozen DINO | 0.7817 | 26.14% | 12.50% | 28.41% | 4.66% |
| Metric adapter M01 | 0.8538 | 19.89% | 14.77% | 77.27% | **17.56%** |
| LoFTR | 0.7638 | 29.57% | 23.86% | 17.05% | 0.17% |
| F1 | 0.6861 | 36.87% | 19.89% | 10.80% | 0.06% |
| F2 | 0.8016 | 25.57% | 24.43% | 19.89% | 0.45% |
| F3 | 0.8569 | 19.89% | 19.89% | 68.18% | **13.64%** |

M01 development validation AUC 0.7598→0.9755; held-out internal test AUC 0.8315→0.9371. HAF cross-condition AUC 0.7636→0.8430. Paired HAF identity-block bootstrap (exploratory, 5000 replicates, 11 ID blocks): adapter minus frozen AUC 0.07219, 95% percentile interval [0.00963,0.14063]; F3 minus adapter 0.00305, interval [-0.00153,0.00977]. No clear incremental F3 advantage; do not claim new universal best method.

Five seeds 42/7/17/73/101 on same fixed development split (host logs): mean HAF AUC 0.8603±0.0100 SD, cross-condition 0.8474±0.0094 SD. Seed variation tests training initialization, not independent samples or split robustness. Seed-42 original checkpoint is the pinned deployment candidate; other seed checkpoints need artifact verification.

### Image retrieval

| HAF | Frozen | Adapted |
|---|---:|---:|
| Rank-1 (44 query) | 61.36% | 61.36% |
| Image hit@5 | 86.36% | 88.64% |
| Distinct-identity hit@5 (rank by max image similarity) | 93.18% | 100.00% |
| Image mAP | 0.5942 | 0.6504 |
| Cross-condition Rank-1 (36 query) | 66.67% | **55.56%** |
| Cross-condition identity hit@5 | 94.44% | 100.00% |

Important: original rank-5 metric is identity-level, NOT first five images. Adaptation improves pair discrimination/mAP and identity top-5 in this protocol; no demonstrated full rank-1 improvement, and cross-condition rank-1 worsened. Justifies versioned retrieval candidate, not auto-confirmation.

### Search with top 3 images; HAF 44 known + 44 simulated unknown queries

| Rule | Rank-1 hits before rejection | Correct accept | Wrong accept | Rejected | Unknown falsely accepted |
|---|---:|---:|---:|---:|---:|
| Frozen→LoFTR >=14 | 30 | 24 | 2 | 18 | 9 |
| Adapted→LoFTR >=14 | 30 | 24 | 3 | 17 | 10 |
| Frozen→LoFTR >=29 | 30 | 15 | 0 | 29 | 1 |
| Adapted→LoFTR >=29 | 30 | 13 | 0 | 31 | 2 |
| F1 | 31 | 11 | 0 | 33 | 1 |
| F2 | 30 | 17 | 0 | 27 | 3 |
| F3 | 29 | 29 | 11 | 4 | 37 |
| F2 + prefilter (>=29) | 30 | 15 | 0 | 29 | 1 |
| F3 + prefilter (>=29) | 29* | 13 | 0 | 31 | 2 |

*Gate controls: count eligibility may be applied before ranking (prefilter) or after selecting the original winner (winner-first). F3 winner-first gives 12 correct, 0 wrong, 32 rejected, 2 simulated unknown accepts; prefilter gives 13 correct. These are descriptive, post-hoc controls; the gate-only versions do not combine the learned fixed F2/F3 threshold. Do not confuse these with an already-calibrated composite production rule. Rank-one count in sweep is defined by archived control implementation; verify when changing eligibility semantics.*

Simulated unknown means removing the true identity from gallery for each of the same queries. **Not a separately recruited unknown cohort**. F2 has 0/44 wrong known accepts here, but 3/44 false unknown accepts; zero observed wrong accepts is not proof of zero risk. AUC and pair FAR are not search-level FPIR. In deployment gallery size, retrieval depth, number of enrollment samples per animal, data quality and domain may change risk.

Baseline LoFTR14 vs frozen rank1 improvement +3/44; paired bootstrap delta CI includes zero; sign flip p=0.375. No guarantee that geometry always improves ranking. Larger K may worsen ranking and raise latency (K=44 LoFTR14 rank1=26 and unknown accept 22 vs K=3 rank1=30 and unknown accept 9). Do not blindly increase K.

### Timing (host, not SLA)

- HAF E01 frozen DINO extraction mean 56.28 ms, median 57.87 ms, p95 58.99 ms (CPU 8 threads); model initialization ~0.515 s. Pre-cropped images only.
- HAF E02 LoFTR pair mean 1495.28 ms, median 1384.33, p95 1921.25 ms; 8 threads.
- Mean cached sum for K=3 baseline 4460.59 ms, for adapted shortlist 4445.44 ms; K=44 ~65.79 s. These are saved pair measurements summed, not wall-clock production or network latency.
- Detector training checkpoint historical final report P≈0.9835, R=1.0, mAP50≈0.9872, mAP50-95≈0.8252; original split image-level, not independently reconstructed. Validate actual deployed detector/weights; not a new HAF detector result.
- Measure adapter extra latency, YOLO, end-to-end p50/p95/p99, queue overhead, model load, memory and concurrency on deployment host before production decisions.

### Historical negative results / research only

Raw LoFTR previous masking experiment: no consistent improvement from SAM/soft/hard across small pilot. The adapter does not require MobileSAM. MegaDescriptor-T-224 (pinned revision `3ea58ff6c6195bc748bb86c111ff40c32bdddcba`) frozen HAF AUC config 0.6223, direct square 0.7364; spatial and normalization changed together, no family-level conclusion. Two further normalization × spatial controls and HAF qualitative montage were prepared but **not confirmed completed**. None blocks M01 engineering shadow integration; do not use restricted MegaDescriptor weights in commercial service.

---

## 8. Proposed production architecture / integration contract

**New modules and names below are suggestions only.** Inspect current namespace/registry conventions (including existing VIRS item namespaces) before defining them. Reuse shared offline backbone where appropriate without coupling cross-category detector/adapter policies.

```text
                            [horse image / authorized enrollment]
                                               |
                                  YOLO head detection + quality
                                               |
                       versioned full detector ROI (no trim, no SAM)
                                               |
                                frozen DINOv2 ViT-S/14 (384-D)
                                  /                            \
                     frozen namespace                       residual adapter M01
                           |                                   |
                      frozen index                        adapted namespace/index
                           |                                   |
                     frozen shortlist                     adapted shortlist
                           \                                   /
                          controlled comparison / policy-selected candidates
                                               |
                          optional local LoFTR (bounded K, async budget)
                                               |
                               evidence + policy / abstain / human review
```

Possible names: `horse.dinov2.v1.full_roi` and `horse.dinov2.m01.v1.full_roi` (confirm existing naming; current frozen tight-crop namespace remains separate). Persist model signature (backbone/checkpoint/adapter SHA, transform version, detector + crop policy, dimension, normalization), source image/ROI version, consent/provenance if applicable, and index schema version with each embedding. Never compare across signatures merely because dimensions match.

Suggested files after repository inspection:
- `app/services/horse_metric_adapter.py` or existing model-registry adapter module: inference class + trusted checkpoint loader.
- Model manifest/registry entry for seed42 artifact; proposed target `weights/checkpoints/equine_metric_v1.pt` copied only after verified hash; preserve original `runs/equine_v5/metric_v1/metric_head.pt`.
- Standalone horse retrieval service/policy or optional composition around existing `HorseVectorService`, not a breaking change to frozen service API.
- Numeric fusion configuration registry only if F2/F3 shadow comparison is requested; F3 config binds exact metric SHA, F2 binds frozen profile. Keep thresholds labelled research-only.
- Separate offline migration/backfill service and tests, not automatic startup rewrite.
- Feature flag default OFF for adapted production serving; shadow capture separate metrics. Configuration killswitch must not affect NSFW/cats/dogs/items or legacy horse endpoints.

Suggested API internal contract (adapt to actual schemas):
`embedding_version, model_signature, roi_policy, candidates[{animal_id,image_id,global_score,global_rank,local_inliers?,fusion_logit?,evidence_status}], decision, reason, timings_ms, trace_id`.
Decision semantics: `CANDIDATES_ONLY` / `REVIEW_REQUIRED` / `NO_CANDIDATE` / `UNAVAILABLE` (proposed; keep backward compatible endpoint response). Do not return or log global cosine/fusion score as confidence probability. Multiple views: image-level candidate recall and deduplicated identity rank both track; explicit max per identity only if tested. Stable tie break by image ID; version ties in tests. No candidate accepted as identity just because an embedding is close.

### Rollout gates / acceptance

1. **Read-only audit:** exact files/hashes, dependency stack, route shapes, model registry, Docker path mapping, vector tables, index metric (cosine versus IP), data ownership, environment flags. No public release or deployment action.
2. **Unit module + parity:** load known checkpoint local/offline, correct 384→32→384, bias-free shapes, output L2≈1 and deterministic eval, reject wrong dimensions/NaN/Inf/zero vectors, strict version guard. No use of untrusted artifacts.
3. **Cached HAF parity:** replay archived 88 frozen vectors against stored adapted vectors and score table. Test numeric tolerances and rank/metric parity (see §9). No photo extraction/retraining required for this step.
4. **End-to-end ROI parity:** authorized local raw-image samples, detector highest confidence/clip, full ROI, compare against saved development manifest/crops (hash where deterministic), ensure query and enrollment identical policy. Compare full versus tight separately, not silently.
5. **Shadow index/backfill:** new version namespace, idempotent backfill, keep old embeddings/index untouched. Track coverage and missing source; don't transform incompatible vectors. Query frozen + adapted independently, compare rankings, measure latency under concurrency. Candidate-only output, no auto accept.
6. **Independent validation/calibration:** collect animal-level, session-disjoint consented examples with truly unenrolled animals and representative gallery size; lock policy on calibration only; retain untouched test. Measure search-level FPIR/DIR, coverage, candidate recall, false accepts and known rejection, domain strata, CI at animal level; do not pick on HAF or use 1936 as independent subjects. Decide acceptable risk with user. Compare F2/LoFTR29 as controls with same candidate protocol; if testing adaptive K/score margins, validate separately.
7. **Production readiness:** resource limits, bounded async verification, cache key=pair IDs+model+ROI versions, reject/error distinction, timeouts and retry policy, observability and rollback. Validate no network downloads, no unknown serialization, no source path leakage in API/logging, no person biometrics revival.
8. **Canary + rollback:** explicit approval, monitor acceptance/abstention, queue, resource and drift. Roll back flag instantly to frozen/legacy route; no deleting baseline indices or old checkpoints. Keep a versioned release record.

Potential telemetry (proposed): counters by model/version and reason for detector failures, invalid embedding, candidate counts, local verification errors/timeouts, abstention; histograms for YOLO/global/adapter/vector-query/local latency and score distribution; queue depth/worker utilization. Avoid per-horse/identity metric labels, raw images and embeddings in logs.

---

## 9. Next-chat terminal procedure (safe first step)

User runs commands in the local repository and shares output. Do not assume ChatGPT cloud workspace is the user's host.

```bash
cd ~/Moderator-CNN
source venv/bin/activate
git status --short --branch
git log -1 --oneline
find app/services app/utils app/models research/equine_v5 research/haf2024 -type f -name '*.py' | sort
sha256sum \
  runs/equine_v5/metric_v1/metric_head.pt \
  runs/equine_v5/fusion_model_v{1,2,3}/fusion_model.joblib \
  models/horse/yolov8_horse_head.pt \
  weights/checkpoints/dinov2_vits14_pretrain.pth \
  weights/checkpoints/loftr_outdoor.ckpt
python - <<'PY'
import torch, torchvision, cv2, kornia, numpy, sklearn
for m in (torch, torchvision, cv2, kornia, numpy, sklearn):
    print(m.__name__, m.__version__)
print("CUDA:", torch.cuda.is_available(), "threads:", torch.get_num_threads())
PY
```

If artifacts are missing, list the local audit ZIP entries and restore into a NEW private staging directory after verifying the archive hash; never blindly overwrite the live tree. User may provide that archive in the new chat to inspect exact files. Do not unzip untrusted archives without validating paths.

### Read-only parity check for adapter

Run inside research venv where torch is installed, after confirming files. This is a **proposed test script**, not a new trained model or deployed change. It will compare independently loaded original weights with archived outputs. Earlier archive-only reconstruction already achieved max absolute vector error 7.886875871832011e-08 using NumPy exact GELU from raw float32 storage; all fusion numeric scores were also reproduced. This handoff environment did not rerun native Torch (not installed here). Tolerances below are sensible first parity targets, subject to engine/hardware precision audit; do not silently widen.

```bash
cd ~/Moderator-CNN
source venv/bin/activate
python - <<'PY'
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

p = Path("runs/equine_v5/metric_v1/metric_head.pt")
assert hashlib.sha256(p.read_bytes()).hexdigest() == "db4670a3ad309fb49b2288cbc97b94271cb5856fdead1876ac4a0c1089a7fbbd"
ck = torch.load(p, map_location="cpu", weights_only=True)
c = ck["config"]
assert (c["seed"], c["input_dimension"], c["hidden_dimension"], c["alpha"], c["selected_epoch"]) == (42, 384, 32, .25, 51)
assert set(ck["state_dict"]) == {"down.weight", "up.weight"}
assert all(torch.isfinite(v).all() for v in ck["state_dict"].values())

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(384,32,bias=False)
        self.up = nn.Linear(32,384,bias=False)
    def forward(self,x):
        z = F.normalize(x.float(), dim=1)
        return F.normalize(z + .25*self.up(F.gelu(self.down(z))),dim=1)

model=Head()
model.load_state_dict(ck["state_dict"],strict=True)
model.eval()
with np.load("runs/haf2024/dino_v1/embeddings.npz",allow_pickle=False) as f:
    paths=f["paths"]
    x=torch.from_numpy(f["embeddings"]).float()
with np.load("runs/equine_v5/metric_v1/haf_adapted_embeddings.npz",allow_pickle=False) as f:
    assert np.array_equal(paths,f["paths"])
    y=f["embeddings"]
assert x.shape == (88,384) and torch.isfinite(x).all()
assert (x.norm(dim=1)>0).all()
with torch.inference_mode():
    z=model(x).numpy()
assert np.isfinite(z).all()
np.testing.assert_allclose(np.linalg.norm(z,axis=1),1.,atol=2e-6,rtol=0)
print("max abs embedding deviation:", float(np.max(np.abs(z-y))))
np.testing.assert_allclose(z,y,atol=2e-6,rtol=0)
print("M01 checkpoint and cached HAF parity: PASS")
PY
```

After parity passes, request actual repository structure/routes and registry API before implementing new modules. Test numeric fusion against saved `haf_pair_scores.csv` by joining by query_path/gallery_path (not raw row order), not against rounded table values. Once a version-specific production service exists, run all unchanged legacy tests plus new adapter, compatibility, offline-load, policy and regression tests.

---

## 10. What is NOT done and what is authoritative

- No production code, Docker deploy, migration, reindex or threshold change performed in this research chat. No live server status was inspected here.
- No true external detector end-to-end HAF performance, prospective open-set unknown benchmark, deployment-scale calibration, production latency/RPS/memory benchmark, or full group-fold cross-validation established.
- No source-image rights clearance or public release of private research data/weights asserted. The HAF external dataset was downloaded by author; this does not automatically authorize all advertisement-derived artifacts.
- No experimental results from pending extra MegaDescriptor controls or illustrative LoFTR figure asserted. These are publication-only additions.
- The principal production-worthy **candidate** is the exact hash-verified M01 checkpoint. F2/F3 are optional comparators and not the same model. Keep existing DINO/YOLO/LoFTR services as baseline.
- Canonical paper V6.1.4 and cover letter are publication materials; do not use paper-formatted rounded values as runtime parameters. Exact JSON configs/checkpoints and executable code are authoritative.
- Public GitHub repository exists; merge of research work to main, research tag/DOI and dedicated reproducibility release remain future actions. Do not confuse repository availability with deployed system or public availability of the experiment checkpoint.

**Prompt for the next chat:** "Use this state.md as the authoritative research handoff. Start with a read-only audit of my current Moderator-CNN repository, verify M01 checkpoint and cached HAF embedding parity, then propose a versioned, offline, CPU-first shadow retrieval integration. Preserve all existing endpoints and frozen embeddings. Do not activate automatic identity confirmation or alter live deployment without my approval."
