# FindWay VIRS — Bag ReID State

**State date:** 2026-12-23 (Europe/Warsaw)  
**Component:** FindWay Visual Instance Retrieval System (VIRS)  
**Domain:** bags, backpacks, luggage  
**Current operational revision:** Bag ReID v2 (multidomain projection)  
**Current working similarity threshold:** `0.50` (operator-selected, local pilot)  
**Status:** Integrated and accepted by the maintainer after manual testing; public-production readiness is not established by this state document.

## 1. Purpose and scope

This document is the handover and research record for the Bag branch of VIRS. It records the decisions, experimental evidence, integration details, operational procedure and limitations needed to resume development without reconstructing the conversation.

The goal is visual instance retrieval: candidate matching between photographs of lost and found items, not classification of bag brands or proof of ownership. A cosine score is a retrieval signal, not a probability that two objects are identical.

Do not redesign the pipeline when replacing trained weights. Preserve existing category boundaries, model registry, API contracts, moderation gates, and provenance. Rails must not hard-code model checkpoint hashes or category similarity thresholds.

## 2. Final architecture

| Component | Bag |
|---|---|
| Canonical VIRS category | `bag` |
| Rails category slug | `bags_wallets` |
| Strategy | `FullFrameStrategy` |
| Object detector | None |
| Backbone | DINOv2 ViT-S/14, frozen, local pretrained weights |
| Preprocessing | RGB, existing image padding and 224 x 224 model input; reuse the shared embedder |
| Backbone descriptor | 384 dimensions |
| Trainable projection | Bias-free linear 384 -> 128 |
| Metric | L2-normalized cosine similarity |
| API / PostgreSQL vector size | 384 (128-dimensional projected vector zero-padded to the shared contract) |
| Calibration | `models/items/manifest.json`, category `bag` |
| Active model registry ID | `findway_bag_reid_v1` (stable legacy identifier) |
| Actual model artifact version | v2, intended manifest version `2.0.0` |
| Active checkpoint path | `models/items/embedding/bag_reid_projection.pt` |
| Operational threshold | 0.50, maintainer-selected |
| Runtime | CPU-first, offline, shared inference registry and capacity controls |

Flow:

```text
Approved image attachment + selected Thing category
  -> VIRS /analyze (category=bag)
  -> FullFrameStrategy
  -> shared DINOv2Embedder / metric projection
  -> normalized 384-dimensional response
  -> Rails ResponseValidator / SignatureWriter
  -> PostgreSQL pgvector, category + active namespace
  -> nearest-neighbor candidate retrieval
  -> category threshold from CNN /meta
  -> existing eligibility / notification logic
```

The feature namespace is opaque to Rails and includes a revision derived from active model artifacts and preprocessing/extraction configuration. Inference and matching must not compare incompatible namespaces. A threshold-only change does not change the embedding space.

### Related domains (unchanged by Bag)

| Domain | Processing | Previously confirmed threshold |
|---|---|---:|
| bicycle | YOLO + ROI + DINOv2 ReID | 0.571861 |
| motorcycle | YOLO + ROI + DINOv2 ReID | 0.690417 |
| bag | full-frame + DINOv2 ReID | 0.50 |

## 3. Dataset preparation

### Stage A — uCO3D

The maintainer downloaded the small RGB archive `part_rgb_videos_0041.zip` (reported archive size 1.75 GB), containing 423 videos in the bags-and-luggage supercategory. Eight frames were extracted per retained video; maximum frame size was set to 1280 pixels. Final local dataset:

`datasets/items/bag/uco3d_pilot`

| Subcategory | Video identities | Frames |
|---|---:|---:|
| handbag | 152 | 1216 |
| backpack | 133 | 1064 |
| suitcase | 49 | 392 |
| clutch_bag | 9 | 72 |
| shoulder_bag | 6 | 48 |
| briefcase | 3 | 24 |
| satchel | 3 | 24 |
| tote_bag | 2 | 16 |
| **Total** | **357** | **2856** |

Wallets (46 source videos) and other omitted subtypes were not included in this pilot. The UI slug includes wallets, but wallet-specific matching quality has not been established. The reference folder naming convention is `UCO_<subcategory>_<videoID>`. Each video is treated as an instance/identity group.

### Stage B — OLX

The maintainer manually assembled 50 numbered folders at:

`~/Downloads/Bags/1 ... ~/Downloads/Bags/50`

Each folder is intended to contain photographs of one physical item (typically 2–6 images). The new material provides real listing photographs, variable viewpoints and backgrounds. The planned split for 50 usable groups was 32 training, 8 validation and 10 test identities; exact realized identities and image counts are stored in the experiment cache and must be read from it. The reported OLX test consists of 38 query images.

Use allowed/appropriately licensed data. Keep provenance and source rights under review before publishing or distributing training imagery or derived artifacts. Do not equate multiple images of the same product model with the same physical instance without verifying provenance.

## 4. Why the detector-free strategy exists

An attempted same-pipeline-as-vehicles extraction used general YOLOv8n at 0.40 confidence, COCO IDs 24 (backpack), 26 (handbag), 28 (suitcase), a 5% expanded detection ROI and the shared DINOv2 backbone.

Run: `runs/items/bag_baseline_20261222_235020`

| Metric | Result |
|---|---:|
| Input frames | 2856 |
| Successfully extracted | 291 |
| Rejected | 2565 (89.81%) |
| Not detected | 2560 |
| Ambiguous | 5 |
| Usable frames after multi-frame identity filter | 232 |
| Usable identities | 69 |
| Detection class counts | suitcase 283, backpack 7, handbag 1 |

A separate diagnostic used 60 sampled frames for each main category. Detection coverage, not verified localization accuracy:

| YOLO confidence | Backpack | Handbag | Suitcase |
|---:|---:|---:|---:|
| 0.40 | 3.33% | 5.00% | 30.00% |
| 0.20 | 13.33% | 11.67% | 41.67% |
| 0.05 | 31.67% | 26.67% | 50.00% |

Manual frame review showed many reasonable images but also overhead views, unusual poses, background clutter, blur and some missing objects. Lower confidence did not resolve coverage or class confusion. A specialized detector remains a possible future improvement, not a current dependency.

Decision: extract full-frame features using DINOv2. Do not synthesize detector provenance, confidence or a fake bounding box.

Full-frame extraction run: `runs/items/bag_fullframe_20261222_235751`

| Split | Identities | Images |
|---|---:|---:|
| Train | 232 | 1856 |
| Validation | 55 | 440 |
| Test | 70 | 560 |
| Total | 357 | 2856 |

All 2856 images were technically processed; zero extraction rejections were reported. This does not imply that every frame contains a clearly visible bag. Identity splits were assigned by video group and preserved from the earlier experiment.

## 5. Bag ReID v1 experiment

Run: `runs/items/bag_reid_20261223_000312`

- Frozen DINOv2 backbone; linear metric projection 384 -> 128.
- Random orthogonal initialization; AdamW, learning rate 0.0003, weight decay 0.0001.
- Supervised contrastive loss, temperature 0.10.
- 100 epochs, seed 42, up to 4 images per training identity sampled each epoch.
- Best checkpoint selected by validation mAP; best epoch = 100.
- Original DINOv2 baseline is the normalized, unprojected 384-dimensional descriptor.
- Ranking metrics exclude the query itself and are computed against other images in the held-out identity split.

| uCO3D test (560 queries) | DINOv2 | Bag ReID v1 |
|---|---:|---:|
| Rank-1 | 0.985714 | 0.992857 |
| Rank-5 | 0.996429 | 0.998214 |
| mAP | 0.893018 | 0.968364 |
| Mean genuine similarity | 0.747550 | 0.691456 |
| Mean impostor similarity | 0.357523 | 0.001244 |

Same-subcategory test mAP (baseline -> v1):

- Backpack: 0.909622 -> 0.978470 (27 identities, 216 queries).
- Handbag: 0.881403 -> 0.963126 (30 identities, 240 queries).
- Suitcase: 0.934039 -> 0.974156 (10 identities, 80 queries).
- Clutch bag: 1.0 -> 1.0 (2 identities, 16 queries; too small for a strong conclusion).

Original formal validation threshold: 0.644430. Chosen just above the highest validation impostor score.

| v1 at 0.644430 | Validation | Test |
|---|---:|---:|
| Genuine pairs | 1540 | 1960 |
| Impostor pairs | 95040 | 154560 |
| False accepts | 0 | 72 |
| False rejects | 644 | 607 |
| FAR | 0.000000 | 0.000466 |
| FRR | 0.418182 | 0.309694 |

71 of 72 test false accepts were within the same subcategory. The mean separation and strong ranking scores did not guarantee reliable threshold-based identification.

First manual Rails tests confirmed indexing and similarity computation (Things 3342, 3343, 3344). Observed pair scores 0.5688, 0.5356 and 0.1801 were below the initial threshold. The images showed a visually similar/same-model bag under varying backgrounds and framing; physical identity was not independently verified. This motivated an experimental threshold reduction and the addition of real OLX data.

## 6. Bag ReID v2 — multidomain fine-tuning

Run: `runs/items/bag_multidomain_20261223_133457`

- Reuse original uCO3D cache; extract only new OLX features using the same full-frame preprocessing.
- Restore v1 projection weights as initialization.
- Preserve the original uCO3D train/validation/test assignment.
- Separate OLX identities before training; use only OLX training identities in optimization.
- Reject exact SHA-256 duplicates across identities and against the original cached dataset; within-identity duplicates are removed. Near-duplicate or semantic identity collisions still require manual review.
- Both domains contribute training identities, up to 4 frames per identity each epoch.
- AdamW (3e-4, weight decay 1e-4), supervised contrastive loss, seed 42, 100 epochs.
- Checkpoint selection: arithmetic mean of the two validation-domain mAP values, including the original projection as a fallback checkpoint at epoch 0.
- Best epoch: 100. No inference architecture changes.

### Final held-out results

| Domain | Model | Rank-1 | Rank-5 | mAP | Genuine mean | Impostor mean |
|---|---|---:|---:|---:|---:|---:|
| uCO3D (560 queries) | DINOv2 baseline | 0.985714 | 0.996429 | 0.893018 | 0.747550 | 0.357523 |
| uCO3D | Bag ReID v1 | 0.992857 | 0.998214 | 0.968364 | 0.691456 | 0.001244 |
| uCO3D | Bag ReID v2 | 0.992857 | 0.998214 | 0.975039 | 0.717434 | 0.003744 |
| OLX (38 queries) | DINOv2 baseline | 0.947368 | 0.973684 | 0.833048 | 0.744064 | 0.482819 |
| OLX | Bag ReID v1 | 0.894737 | 0.973684 | 0.858696 | 0.614089 | 0.195364 |
| OLX | Bag ReID v2 | 0.947368 | 1.000000 | 0.905378 | 0.612901 | 0.165418 |

OLX mAP improved by 4.6682 percentage points over v1, and by 7.2330 percentage points over the unprojected baseline. uCO3D mAP improved by 0.6675 percentage points without a Rank-1 or Rank-5 decrease. OLX Rank-1 improved from 34/38 to 36/38 queries over v1; the raw baseline also had 36/38. The OLX mean separation gap improved from 0.418725 to 0.447483.

### v2 calibration results (test)

| Threshold | uCO3D FA / FR | uCO3D FAR / FRR | OLX FA / FR | OLX FAR / FRR |
|---:|---:|---:|---:|---:|
| 0.448 | 821 / 55 | 0.53% / 2.81% | 20 / 16 | 3.11% / 26.67% |
| 0.530 | 298 / 128 | 0.19% / 6.53% | 6 / 18 | 0.93% / 30.00% |
| 0.550 | 231 / 159 | 0.15% / 8.11% | 5 / 20 | 0.78% / 33.33% |
| 0.555 | 222 / 173 | 0.14% / 8.83% | 4 / 21 | 0.62% / 35.00% |
| 0.556 | 221 / 176 | 0.14% / 8.98% | 4 / 21 | 0.62% / 35.00% |
| 0.560 | 211 / 187 | 0.14% / 9.54% | 4 / 21 | 0.62% / 35.00% |
| 0.644430 | 87 / 445 | 0.06% / 22.70% | 0 / 31 | 0.00% / 51.67% |
| 0.691 | 35 / 666 | 0.02% / 33.98% | 0 / 37 | 0.00% / 61.67% |

Validation-only threshold search used a grid of 0.001 and required the FAR limit in both domains: 0.448 for requested FAR <= 1%; 0.691 for requested FAR <= 0.1% and observed validation FAR = 0. At 0.530, validation uCO3D FAR/FRR = 0.07%/12.34%, OLX = 0.56%/40.38%. Test pair counts: uCO3D 1960 genuine / 154560 impostor; OLX 60 genuine / 643 impostor.

**Final operating decision:** The maintainer manually experimented with 0.53, 0.52, 0.51 and 0.50 after activating v2 and reported the best practical sensitivity at 0.50. Retain 0.50 for the accepted local pilot. The formal numerical FAR/FRR at 0.50 were not supplied; do not interpolate or assign them the results of 0.53. The threshold is empirical and post-hoc, not an independently validated operating point.

## 7. Source and artifact inventory

| Purpose | Path |
|---|---|
| Real listing sources | `~/Downloads/Bags/` |
| uCO3D frames | `datasets/items/bag/uco3d_pilot/` |
| Rejected YOLO experiment | `runs/items/bag_baseline_20261222_235020/` |
| Full-frame cache | `runs/items/bag_fullframe_20261222_235751/baseline_features.pt` |
| v1 reference checkpoint | `runs/items/bag_reid_20261223_000312/bag_reid_projection.pt` |
| v1 results and calibration | corresponding `results.json`, `calibration.json` |
| v2 OLX feature cache | `runs/items/bag_multidomain_20261223_133457/olx_features.pt` |
| v2 rejected OLX samples | `runs/items/bag_multidomain_20261223_133457/olx_rejected.json` |
| v2 checkpoint | `runs/items/bag_multidomain_20261223_133457/bag_reid_projection.pt` |
| v2 metrics | `runs/items/bag_multidomain_20261223_133457/results.json` |
| v2 threshold scan | `runs/items/bag_multidomain_20261223_133457/calibration.json` |
| v2 transition backups (created by supplied update command, verify on host) | `previous_active_bag.pt`, `previous_manifest.json` in v2 run |
| Active model and thresholds | `models/items/manifest.json` |
| Shared loss and evaluator | `scripts/items/train_bicycle_reid.py` |

The exact active v2 SHA-256 and generated namespace were not pasted after the update. Obtain them from the manifest and live `/meta`; never reuse the v1 namespace for v2. Earlier confirmed v1 namespace: `virs.bag.global.v1.024e03b57d99f085c346af81a645b512350ca76ae354b58778c19c10fc7af3b2`.

## 8. Integration: changes already designed

### Moderator-CNN

- `app/items/categories/full_frame.py`: generic full-frame strategy; returns a feature and full image for downstream evidence, no detection.
- `app/items/config.py`: BagConfig, category registration, bag feature-space resolution using embedding artifacts and full-frame extraction identity.
- `app/items/extractors/embedding.py`: allow the Bag projection's real checkpoint metadata (`detector=None`, `extraction=fullframe`) and preserve shared dimensionality.
- `app/items/pipeline.py`: register the category in the common pipeline and model registry.
- `app/items/router.py`: wire the bag config into the shared runtime.
- `app/items/schemas.py`: processed Bag response can contain `detection: null`; no fake evidence.
- `models/items/manifest.json`: active artifact metadata, checksum, revision-bound calibration.

### Rails (app_search)

- `app/services/virs/configuration.rb`: bag support and detection requirement policy.
- `app/services/virs/category_mapper.rb`: existing `bags_wallets => bag` mapping reused.
- `app/services/virs/response_validator.rb`: permit legitimately missing detection for the full-frame category.
- `app/services/virs/signature_writer.rb`: persist optional detection fields as NULL.
- `app/models/virs_signature.rb`: conditional detection validation.
- Existing indexing job, ThingProcessor, notification service, moderation gate and retrieval scopes remain the shared path.
- Rails obtains the live revision and threshold from the CNN feature-space metadata rather than hard-coding model hashes or thresholds.

### PostgreSQL migration

`AllowVirsFullFrameSignatures` (migration suffix `_allow_virs_full_frame_signatures.rb`; exact timestamp not supplied).

Four columns are nullable: `detector_model_id`, `detector_model_version`, `detection_confidence`, `bounding_box`.

The following constraints were confirmed in the schema dump:

- `virs_complete_detection_evidence`: either all four fields are present, or all are NULL for category `bag`; partial detection is not allowed.
- Existing confidence and bounding-box validity constraints remain.
- Existing `idx_virs_signature_identity` remains.
- `idx_virs_full_frame_identity`: partial unique index on attachment_id, blob_id, namespace, feature_type, model_id, model_version, checkpoint_sha256 and preprocessing_version where both detector IDs are NULL. Necessary because ordinary PostgreSQL unique indexes treat NULL values as distinct by default.
- Migration down rejects rollback when full-frame signatures exist, rather than deleting records.

The schema change is for a new evidence strategy, not model retraining. A further full-frame category would need explicit policy and constraint extension if retaining the current bag-specific rule.

## 9. Operational procedure

### Read-only live verification

```bash
cd ~/Moderator-CNN
./venv/bin/python - <<'PY2'
import json
import hashlib
from pathlib import Path
p = Path("models/items/manifest.json")
m = json.loads(p.read_text())
entry = m["models"]["findway_bag_reid_v1"]
active = p.parent / entry["path"]
print("Active artifact:", active)
print("Version:", entry["version"])
print("SHA256:", hashlib.sha256(active.read_bytes()).hexdigest())
print("Manifest SHA256:", entry["sha256"])
print("Bag calibration:", m["calibration"]["bag"])
assert hashlib.sha256(active.read_bytes()).hexdigest() == entry["sha256"]
PY2

curl -fsS http://127.0.0.1:8001/api/v1/items/meta | python3 -m json.tool
```

Expect bag registered alongside bicycle and motorcycle, 384 dimensions, and current Bag threshold 0.50. Compare actual namespace to manifest calibration namespace.

### Threshold-only adjustment

Change only `manifest["calibration"]["bag"]["match_min_similarity"]` and restart the existing CNN service. Do not change Rails, weights, feature namespace, or reindex purely because of a threshold change. Record the reason, previous value and test evidence. For this frozen state, retain 0.50.

### Future weight replacement

1. Preserve existing holdouts and cache. Use an isolated experiment directory. Verify data provenance and model compatibility.
2. Train and evaluate new weights; select the checkpoint on validation only. Calibrate separately. For any proposed public automatic notification regime, require stronger independent evidence.
3. Stop local CNN before replacing artifacts. Back up the current active checkpoint and manifest; retain the stable registry ID and active file path. Update artifact version and SHA-256.
4. Resolve the new namespace via actual config code, not a fabricated hash. Set the bag calibration namespace to the resolved namespace and store the accepted threshold. Confirm bicycle and motorcycle namespaces and thresholds remain unchanged.
5. Run tests and restart CNN. Check live metadata and run a real inference smoke test.
6. Reindex only the changed category; never compare previous and new embedding revisions.

```bash
cd ~/Moderator-CNN
./venv/bin/python -m pytest test/items -q

cd ~/app_search
bundle exec rails zeitwerk:check
bundle exec rspec spec/services/virs

RAILS_ENV=development bundle exec rails runner \
  'pp Virs::IndexingService.new.reindex!(category: "bag")'
```

For rollback, restore the previous Bag artifact and its corresponding manifest model entry and calibration namespace/threshold. Do not overwrite unrelated changes with a historical whole manifest. Restart, verify compatibility and reindex if required. Retained old rows must only be retrieved when their namespace is active.

### Rails monitoring

```bash
cd ~/app_search
tail -f log/development.log |
grep --line-buffered -E '\[VIRS\]|\[THING MATCH\]|NotificationService'
```

Expected stages: category routing, indexing completed, candidate cosine score, notification only when relevant existing conditions and threshold are satisfied. Asynchronous jobs can introduce delays. A low score is not an integration error.

## 10. Research status, limitations and next work

- Bag ReID v2 improves ranking on both held-out datasets under the reported protocol; this is a pilot result, not a general performance guarantee.
- The 50-folder OLX supplement produced useful improvement; it is not evidence that exactly 50 objects are universally sufficient. Additional acquisitions should be driven by error cases, independent validation and diminishing returns, not raw dataset size.
- OLX test has only 38 images and 60 genuine pairs; pairs are correlated by underlying identity. Evaluation across different source domains in a single gallery, background changes, lookalike items and wallet matching remain open.
- uCO3D frames from the same video can share background and acquisition conditions. Separate video groups reduce direct split leakage but do not establish physical-instance uniqueness across videos or cross-session generalization.
- Full-frame indexing trusts the selected category after existing image moderation. It does not confirm that an actual bag is visible. Background, persons and other objects can dominate embeddings. Avoid claiming verified identity or ownership.
- 0.50 is accepted on manual tests only. A prospective independent holdout, preferably grouped by physical instance and capture session, is needed before formal assessment of the selected threshold or uncontrolled public notifications. Measure mixed-domain and same-subcategory hard negatives, retrieval precision, pair FAR/FRR, gallery-scale false alerts, latency and resource usage.
- No final v2 regression-test stdout, exact deployed checksum/namespace or full pair-verification test output was supplied in the conversation. These are verification tasks, not assumed facts.
- Preserve raw experiment reports, checkpoint files, split manifests and source metadata for future research. Confirm data usage permissions before publication.

**Next development direction:** Bag is frozen; no further architecture changes planned. Later, collect a small real OLX motorcycle dataset (approximately 50 verified instances as a pilot), supplement the existing Objectron training domain, preserve its original holdouts, compare baseline/current/new projections, and calibrate before deployment. Objectron's scooter-heavy source distribution motivated this idea; no motorcycle retraining results exist yet for the proposed supplement.

**Acceptance:** The maintainer reported satisfactory manual sorting and sensitivity with Bag ReID v2 at 0.50 on 2026-12-23. This state records that decision, not a claim of independent public-production certification.
