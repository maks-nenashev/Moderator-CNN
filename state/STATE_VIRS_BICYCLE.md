# FindWay — VIRS / Moderator-CNN: STATE

> Engineering record of development, operations, and decision-making. A complement to the current source-code snapshot, not a replacement for it.
>
> Status as of **22 December 2026**, following the second Multiview experiment and the successful local run of 154 tests.
>
> Owner and developer: Maksym Nenashev. Project: FindWay / Moderator-CNN / Rails app_search.

## 0. How to use this document

At the beginning of a new development session, read this file and the latest snapshot, then verify the actual state of the relevant module. This document preserves work context, decision rationale, operational procedures, and known errors that may not be apparent from the source code alone.

If this document conflicts with current source code, actual logs, the active manifest, or experiment results, the verified current state takes precedence. Do not automatically restore historical implementations from this file. Historical checksums, thresholds, and namespaces are provided for reference, not as values to copy into production.

**Status labels:** `CONFIRMED` — supported by supplied logs or results; `REPORTED` — reported by the developer without separate artifact verification; `PENDING` — planned, with no result yet; `HISTORICAL` — previously existed and must not be assumed to represent the current implementation.

## 1. Current state at a glance (handoff)

| Component | State |
|---|---|
| VIRS | 1.0.0, schema 1.0, active category: bicycle |
| CNN | FastAPI / Uvicorn, local CPU, offline, lazy inference, concurrency=1 |
| Rails | PostgreSQL + pgvector, asynchronous indexing, dynamic CNN-issued feature space |
| Model | YOLOv8n COCO + DINOv2 ViT-S/14 + trained linear ReID projection 384→128, returning 384D through the API |
| Latest training | Real OLX + Objectron, 97 video groups / 776 Objectron frames before inference filtering, 100 epochs |
| Candidate | `runs/items/reid_multiview_20261222_192117/bicycle_reid_projection.pt` |
| Candidate metrics | OLX Rank-1 98%, mAP 97.90%; Objectron Rank-1 97.14%, mAP 95.66% |
| Latest CNN regression tests | **154 passed, 2 warnings, 4.06 s**, CONFIRMED |
| Last known Rails regression suite | **207 examples, 0 failures** (after contract refactoring, not after the latest training) |
| Active local weights | The developer reported that the correct weights are installed and everything is in place (REPORTED). The actual new SHA and latest release `/meta` response have not been supplied |
| Latest candidate calibration | Command prepared; final threshold, FAR, FRR, and manifest update status have not been confirmed by logs (PENDING verification) |
| Latest model production deployment | Not confirmed. CNN deployment and health check previously succeeded for an earlier release |
| Next step | Verify the active feature-space identifier and threshold, manually test new cross-view pairs and notifications, perform the standard deployment and reindexing |

**Owner's decision:** stop collecting additional bicycle data and experimenting with the architecture at this stage. Use the existing weights after final verification. Expansion to 350+ objects, additional categories, and observability are separate future tasks.

## 2. Engineering objective and boundaries

FindWay is an asynchronous global system for searching for people, animals, and property. VIRS (Visual Instance Retrieval System) is a separate CV subsystem for retrieving **a specific physical instance of an item**, not for classifying its brand or simply its category. The first category is bicycles. The system should propose likely matches between listings, not assert that two objects are definitively identical or establish ownership.

VIRS does not replace the moderation subsystem. Moderation and policy remain independent functionality. The dog, cat, horse, human, and EfficientNet content-safety models must not be modified when retraining the bicycle model. Future motorcycle, scooter, car, and other item categories, OCR, and license plate/key masking should be developed separately, with explicit contracts and validation.

### 2.1 Primary architectural invariant

**Updating weights is an operation within Moderator-CNN, not a reason to modify Rails, Flutter, ENV, or the API schema.**

- Application code provides a stable contract; ML artifacts may change independently.
- CNN owns algorithm selection, weights, provenance, calibration, and the active feature space.
- Rails owns business policy, permissions, persistence, retrieval, queues, and notifications.
- Do not confuse embedding compatibility identity with the identity of a physical object from a user's perspective.
- Old and new vectors must not be mixed in cosine retrieval, even if their dimensions are identical.
- Do not multiply runtime branches such as `projection_v1`, `projection_v2`, and `projection_v3` merely because trained coefficients have changed.
- Maintain a single active checkpoint at a stable path during updates. Experiment artifacts and rollback backups outside the active runtime are acceptable; do not turn them into multiple parallel production integrations.
- Do not introduce thresholds into ENV or scatter checksums across projects. ENV is appropriate for service addresses, feature activation, and infrastructure configuration, not for individual weight releases.
- Do not rewrite entire files unnecessarily. Prefer narrow changes and repeatable commands. Do not generate a new training script for each dataset expansion.

Exception: a new algorithm with a genuinely incompatible API/schema, a new category, a change in vector structure, or a business-policy change requires a separately justified contract change. Ordinary retraining does not.

## 3. Current subsystem architecture

```text
FindWay Rails: Thing + ActiveStorage images
             │
             ├─ existing text/image moderation and record eligibility
             │
             ├─ Processors::ThingProcessor
             │     ├─ GET CNN /api/v1/items/meta
             │     └─ Virs::IndexingJob (async)
             │           ├─ image approval / moderation gate (/moderate)
             │           ├─ POST /api/v1/items/analyze
             │           └─ verified VirsSignature persistence
             │
             └─ RetrievalEligibility (policy + current feature namespace)
                   └─ pgvector nearest_neighbors / cosine (top 20)
                         └─ threshold issued by CNN metadata
                               └─ NotificationService.notify_thing_match

Moderator-CNN / app/items
  image validation → YOLO detection → ROI → DINOv2 → ReID projection
  → normalized feature (384D transport) + metadata / status

  /verify-pair → cosine + optional local geometry evidence (SIFT/RANSAC)
  /meta → supported categories + feature_spaces + threshold
```

The system targets CPU execution, the existing server, and moderate workload. ML supplies signals; business policy is not delegated to the model. Indexing is permitted only for eligible records and approved images.

## 4. Repositories and source-code map

Development machine: Ubuntu / ThinkPad, user `maks`. Known local paths:

| Path | Purpose |
|---|---|
| `~/Moderator-CNN` | Python CNN, VIRS, weights, datasets, experiments |
| `~/app_search` | FindWay Rails backend |
| `~/Downloads/Bicycles` | OLX: numeric groups representing a presumed individual bicycle |
| `~/Downloads/Objectron` | Downloaded original video files and manual sorting |
| `~/Moderator-CNN/state/STATE_VIRS_BICYCLE.md` | Agreed location for this engineering record alongside the source snapshot |

### 4.1 CNN

- `app/items/config.py` — dataclass configuration, active strategy, feature-space computation, reading calibration from the manifest. The verified snapshot contains `DEFAULT_CONFIG`, `_base_config`, and `_resolve_feature_space(config)`.
- `app/items/registry.py` — model artifact registry, file resolution, integrity validation, and model loaders.
- `app/items/pipeline.py` — category-aware inference orchestration, `create_virs_pipeline(...)`, `analyze(payload, category)`, pair verification.
- `app/items/router.py` — HTTP endpoints, validation, capacity, and error handling.
- `app/items/runtime.py` — runtime/lazy initialization, execution states and limits.
- `app/items/schemas.py` — input/output contract; categories, processing statuses, embeddings, evidence.
- `app/items/categories/` — category-specific analysis.
- `app/items/extractors/embedding.py` — DINOv2 and ReID projection loader; `load_bicycle_projection` checks the checkpoint contract.
- `app/items/verification/` — geometric evidence.
- `models/items/manifest.json` — authoritative information about active artifacts and calibration.
- `scripts/items/train_bicycle_reid.py` — single experimental trainer for OLX + Objectron, created during this session and subsequently extended with a small fixed-split change. Not a runtime file.
- `test/items/` — VIRS regression suite.
- `deploy.sh` — existing deployment pipeline; do not modify during ordinary retraining.

### 4.2 Rails

The following map reflects a verified saved post-refactor snapshot. It is not a requirement to recreate these files.

| File/component | Responsibility |
|---|---|
| `app/services/virs/configuration.rb` | Stable API contract, dimensions, supported categories, timeouts, flags, base URL, namespace syntax |
| `app/services/virs/client.rb` | HTTP, multipart, active model metadata, transport errors, validator calls |
| `app/services/virs/response_validator.rb` | Validate inference response structure and data; does not select a weight version |
| `app/services/virs/category_mapper.rb` | Map Thing categories to VIRS categories |
| `app/services/virs/errors.rb` | Classify transient/permanent/contract errors |
| `app/services/virs/record_eligibility.rb` | Record admission |
| `app/services/virs/moderation_gate.rb` | Image-level admission policy |
| `app/services/virs/approval_writer.rb` | Image approval with provenance |
| `app/services/virs/indexing_admission.rb` | Indexing admission/concurrency limits |
| `app/services/virs/indexing_service.rb` | Indexing orchestration, category-based reindexing |
| `app/services/virs/signature_writer.rb` | Safe persistence of embeddings and provenance |
| `app/services/virs/retrieval_eligibility.rb` | Restrict eligible results to the current namespace and caller-authorized scope |
| `app/models/virs_signature.rb` | Persistent 384D signature, constraints, and pgvector |
| `app/models/virs_image_approval.rb` | Image approval, linked to current attachment/blob/hash |
| `Virs::IndexingJob` | Asynchronous indexing |
| `app/services/processors/thing_processor.rb` | Background indexing and matching/notification initiation |
| `NotificationService` | Message creation and duplicate suppression |

Historically, `pair_response_validator.rb` and `reconciliation_service.rb` were mentioned. They were not present in the `app/services/virs` directory of the verified post-refactor snapshot. Do not restore them based on an old listing without analyzing current callers.

Do not remove necessary admission, authorization, or integrity mechanisms merely to reduce the number of files. Remove only confirmed duplication and unused abstraction layers. The principal problem in the earlier implementation was hard coupling of ML versions to the backend, not the mere existence of multiple services.

## 5. Model, weights, provenance, and calibration

### 5.1 Active bicycle inference chain

- Detector: `items_yolov8n`, YOLOv8n COCO. The active projection was trained with this detector, not with `items_yolov8n_bicycle`.
- Backbone: `items_dinov2_vits14`, DINOv2 ViT-S/14 pretrained, 384D, local source + checkpoint, CPU/offline.
- Preprocessing: `items_rgb_pad_v1`, RGB, aspect-ratio-preserving resize, neutral square padding, ImageNet normalization; DINO input 224.
- ReID: `findway_bicycle_reid_v1`, `linear_projection`, tensor `projection.weight` shape `(128, 384)`, no bias in the current trainer. L2-normalized output. The 128D representation is zero-padded to 384D for transport/DB to preserve the stable contract. Zero-padding does not change cosine similarity.
- SIFT/RANSAC homography: separate geometric evidence, not an automatic identity verdict. `/verify-pair` returns both cosine similarity and geometric information when available.

Projection checkpoints are small (approximately 195–198 KiB in observed files), while the backbone remains frozen. Training uses previously extracted features, not full end-to-end retraining of DINOv2. Increasing the dataset does not increase the number of projection coefficients and does not materially change inference cost.

The additional detector `items_yolov8n_bicycle` is retained in the manifest as a separate ready artifact, but is not a second active ReID model. The current CNN snapshot includes existing baseline/projection_v1 and coco/bicycle_v1 profiles. They do not need to be changed during normal parameter updates; do not introduce new profiles without a functional requirement. The projection_v1 profile requires the COCO detector.

### 5.2 Stable path and checkpoint contract

```text
models/items/embedding/bicycle_reid_projection_v1.pt
```

The `_v1` suffix is the historical name of the stable slot / architectural profile, not a prohibition on updating weights. Experiments may be named v2, multiview, and so forth without changing the public integration.

The loader checks the following metadata contract:

```python
{
    "model_id": "findway_bicycle_reid_v1",
    "architecture": "linear_projection",
    "input_dimensions": 384,
    "output_dimensions": 128,
    "detector": "items_yolov8n",
    "backbone": "items_dinov2_vits14",
    "state_dict": {"projection.weight": tensor},
}
```

`weight.shape == (128, 384)`, with all values finite. Load checkpoints locally through `torch.load(..., map_location="cpu", weights_only=True)`. Auxiliary fields such as `best_epoch`, splits, metrics, and `experimental` belong to the training record; before promotion, verify the standard loader and actual promotion policy without modifying the mandatory fields. Do not copy a checkpoint from an older experimental format into the runtime without verification.

### 5.3 Manifest — single source of ML metadata

`models/items/manifest.json` contains `manifest_version`, system/schema-related metadata, offline mode, the artifact registry, and a `calibration` section.

From the supplied older manifest (historical reference, not the new release):

| model_id | relative path | SHA256 / source revision |
|---|---|---|
| items_yolov8n | `detection/yolov8n.pt` | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` |
| items_dinov2_vits14 | `embedding/dinov2_vits14_pretrain.pth` | `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |
| DINOv2 source | `embedding/dinov2_source` | Git rev `7764ea0f912e53c92e82eb78a2a1631e92725fc8` |
| items_yolov8n_bicycle | `detection/yolov8n_bicycle_v1.pt` | `8b177ecfa34e1fd1bc8236aba27f8bb192664aad0c9ebeef9dbe09414b5345c0` |
| findway_bicycle_reid_v1 | `embedding/bicycle_reid_projection_v1.pt` | **old** `e6c381ceb00a6de53ea749888e2d5f4bcd6d8b6affa4b56c3754692be30a2074` |

During ordinary retraining, update only the active `.pt` file and three manifest fields:

1. `models.findway_bicycle_reid_v1.sha256` — SHA of the actual new bytes.
2. `calibration.bicycle.namespace` — the newly computed active namespace.
3. `calibration.bicycle.match_min_similarity` — the calibrated threshold (or null until accepted).

Do not modify other models, version/schema, Rails, or ENV merely to replace weights. Do not remove SHA values from the manifest: CNN needs them for artifact verification and feature-space identification. **SHA-256 is a checksum, not an SSH key or a secret.** It must not be hardcoded in Rails.

### 5.4 Why a namespace is necessary

The same 384D interface can carry incompatible vector spaces. When a projection is replaced, the same object receives a new embedding; similarity computations between old and new revisions are meaningless.

In the verified `app/items/config.py`, `_resolve_feature_space(config)` calculates SHA256 over deterministic JSON (`sort_keys=True`), incorporating:

- The identity of the selected detector, backbone, and projection (`sha256`, `version`, `source_revision`).
- Complete detection and embedding dataclasses.
- ROI padding and detection class ID.

The resulting namespace is `virs.bicycle.global.v3.<digest>`, where the digest is a fingerprint of the feature space, not simply the hash of the `.pt` file. Older namespaces such as `virs.bicycle.global.v1`, `.v2`, and `.v3` without a fingerprint belong to historical profiles.

The manifest threshold is activated only if the calibration namespace exactly matches the computed namespace and the value is numeric in `(0,1]`. Otherwise the threshold becomes `None`/`null`, and matching is logged without notification. This fail-closed check prevents accidental use of an old threshold with new weights. Do not bypass it.

An example of a previous working namespace: `virs.bicycle.global.v3.66eaf3503d88d0f0bbe06bb06876a5b51c6ac17a5d55028e1ed2b6bffa025f04`; threshold `0.571861`. Both refer to the previous model until the new release is confirmed. For a new release, read the threshold from the calibration report and compute the namespace through the standard CNN configuration after the coordinated SHA update; do not calculate it manually using a simplified formula.

## 6. API and Rails integration

### 6.1 HTTP endpoints

Local CNN runs on `127.0.0.1:8001`; in production, the observed container was `cnn_moderator`, mapping `8001 → 8000`. Use the actual configured endpoint, not a hardcoded production address in new scripts.

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/items/health` | Liveness/API response; does not prove inference accuracy or successful loading of lazy models |
| `GET /api/v1/items/ready` | Readiness: 200 or 503 according to runtime snapshot, without triggering model loading |
| `GET /api/v1/items/meta` | Stable contract, supported categories, feature namespace, threshold |
| `POST /api/v1/items/analyze` | Multipart `image`, `category=bicycle`; detection/features/status |
| `POST /api/v1/items/verify-pair` | Multipart `image_a`, `image_b`, `category`; similarity, geometry, timing |
| `POST /moderate` | Existing image-level moderation, independent of VIRS ReID |

Historical startup: 5 computational engines READY, VIRS STANDBY (lazy), failed=0. `identity_matching_enabled=false` in CNN metadata does not mean that Rails retrieval/notifications are disabled. CNN does not issue its own identity verdict; Rails uses similarity and the issued threshold.

Working `/meta` structure after decoupling (example fields):

```json
{
  "schema_version": "1.0",
  "supported_categories": ["bicycle"],
  "embedding_dimensions": 384,
  "feature_spaces": {
    "bicycle": {
      "namespace": "virs.bicycle.global.v3.<computed-digest>",
      "match_min_similarity": 0.571861
    }
  }
}
```

### 6.2 What Rails knows

The current `Virs::Configuration` contains system/schema, 384D, `SUPPORTED_CATEGORIES = %w[bicycle]`, limits of 10 MiB/2048 px, timeout open 3 / read 30 / write 15 seconds, top K=20, endpoint configuration, and feature flags. Namespace syntax is validated (category-specific prefix, permitted characters, up to 255 bytes). Rails must not contain fixed SHA values for trained weights, `MODEL_ID` for the current checkpoint, a fixed feature namespace, or a model-specific threshold.

`Virs::Client.new.feature_space(category: 'bicycle')` calls `/meta`, validates schema/dim/category, opaque namespace, and threshold (`nil` is permitted). It returns namespace and `match_min_similarity` together. The historical `ENV VIRS_MATCH_MIN_SIMILARITY` must no longer be the bicycle threshold source. `ENV VIRS_BICYCLE_REID`/`VIRS_BICYCLE_DETECTOR` in CNN relate to existing profile selection, but do not change during ordinary retraining.

Known Rails flags and endpoints:

- `VIRS_ENABLED` — indexing/matching, usually true outside test.
- `VIRS_SEARCH_ENABLED` — independent activation of user-facing visual search, false by default.
- `VIRS_API_URL` or `CNN_MODERATOR_URL` — service address; local default `http://127.0.0.1:8001` for dev/test. Production uses the existing configuration.

Do not add ENV variables when replacing weights. Do not copy tokens or passwords into STATE.

### 6.3 Provenance, retrieval, and notifications

Persisting model metadata in `VirsSignature` records is appropriate and necessary for diagnostics and provenance (model_id/version, checkpoint_sha256, preprocessing, detector, namespace, image hash, attachment/blob). These are inference response data, not hardcoded backend ML configuration.

`VirsSignature.current_feature_space(category, namespace)` restricts the current category/namespace/type. `Virs::RetrievalEligibility.scope(authorized_things:, category:, namespace:)` additionally requires an explicit authorized Thing scope and checks published status, approved, `v_safe`, `is_safe`, active image approval, and the attachment/blob/image SHA association. The scope itself does not grant user authorization. Do not compare or index rejected/revoked images.

`Processors::ThingProcessor.call` obtains the active feature space, identifies already indexed attachments, and enqueues new jobs. `notify_matches` checks the current revision of the source and candidate, selects cosine neighbors; `similarity = 1 - distance`, top K=20. Negative similarity values are valid. When the threshold is null, candidates are logged but no notification is sent. Duplicate notifications may be suppressed by NotificationService as intended. Do not turn `verify-pair`/SIFT into a mandatory notification step without an architectural decision: the observed processor uses cosine similarity.

## 7. Development history and rationale for refactoring

### 7.1 First production deployment and Python compatibility

The first run after deployment refactoring failed: model artifacts passed validation and the container was created, but the API did not become available after 30 attempts. Cause:

```text
ImportError: cannot import name 'StrEnum' from 'enum'
/usr/local/lib/python3.10/enum.py
app/items/runtime.py
```

Local venv uses Python 3.12; production Docker uses Python 3.10.22; `StrEnum` was introduced in 3.11. Runtime compatibility was fixed (see current code), and import checks in the production image were added. Local tests on Python 3.12 alone cannot guarantee compatibility with Docker Python 3.10.

The next deployment succeeded: 4 artifacts passed validation, runtime/router imports were OK, and after a short startup wait `/health` returned HTTP 200. Container `running`, restart count 0, OOMKilled=false; 1.242 GiB RAM while idle after startup. Server: 7.6 GiB RAM, approximately 4.2 GiB available, swap 0; Elasticsearch was running concurrently (~1.48 GiB). These observations relate to an earlier release, not to new load measurements. Docker images 44.02 GB, build cache 36.74 GB — historical observations, not instructions to clear production cache.

Deployment was adjusted to retain Docker build cache and the previous image; subsequent code/weight updates must not unnecessarily download the entire stack again or rebuild all unchanged layers. Recreating a container is not the same as rebuilding every image layer; recreation when updating the image is normal. Do not run `docker system prune -a`, `--no-cache`, or delete the backup image as part of normal retraining. The previous image `findway-cnn:previous` existed as a rollback artifact, not as a second active model.

Initially, deployment required a clean Git working tree and introduced unnecessary coupling to GitHub/credentials. `chmod +x/-x` can change the Git executable bit (`M deploy.sh`), while `bash deploy.sh` does not require the executable flag. A subsequent successful release could have revision `308acf9+dirty`. Do not introduce mandatory GitHub credentials/commits merely to run a local command; verify actual deployment behavior against current code.

`docker-compose.yml: attribute version is obsolete` was a warning, not the cause of the failure. There is no need to change Compose during every training run.

### 7.2 Tight coupling of weights to Rails: rejected design

Initially, Rails configuration.rb contained `BICYCLE_REID_V1`, `MODEL_ID`, `MODEL_VERSION`, `CHECKPOINT_SHA256`, `DETECTOR_MODEL_ID`, `PREPROCESSING_VERSION`, `FEATURE_NAMESPACES`, baseline/v1 branching, and thresholds through ENV. These constants were used in the validator and `VirsSignature.current_feature_space`. Every new checkpoint required changes to CNN, backend, test fixtures, threshold, and namespace. An attempt to add another production v2 branch intensified the coupling. The owner rejected the approach and rolled back the changes.

The adopted alternative: authoritative CNN metadata + fingerprint, Rails schema-only validation + dynamic feature space, category-specific manifest calibration, and namespace-based reindexing. Replacing weights is no longer equivalent to developing a second integration. Do not revive the old constants/ENV or `projection_v2` merely because a new experiment has that name.

### 7.3 Incident: CNN works, but notifications are missing

Observations from local testing:

- `/moderate` and `/analyze` returned 200, and VIRS lazy initialization succeeded. This did not guarantee operation of the notification path.
- The old Rails scope with a fixed SHA failed to see most of the older index; there were 2 signatures for the new checkpoint and 10 older ones under the same `.v3` namespace.
- A pair of existing listings had similarity 0.3549, below threshold. Do not fix it merely by changing ENV without analyzing the model.
- Manual `verify-pair` check on two OLX/1 photos: cosine 0.681542, SIFT 322 tentative / 311 inliers, ratio 0.9658, reprojection 0.4326. This is a single pair, not a general metric.
- After decoupling, `/meta` returned the new fingerprint and threshold 0.571861; reindex returned `{:not_detected=>15, :created=>9}`. Earlier active signatures=12 referred to a different index revision; do not directly compare these totals.
- During subsequent matching, logs showed similarity 1.0 and 0.7503, with messages #429–434 created. Other pairs scored 0.437 / 0.3549, and negative similarities remained below threshold. Notifications worked again.
- `Duplicate suppressed` means NotificationService may intentionally avoid creating a second identical message. It is not necessarily an error.
- `unknown OID ... location ... treated as String` and repeated association extension warnings in Rails runner were observed and did not prevent reindexing. Investigate separately if an actual failure occurs.

Important clarification: the current `IndexingService#reindex!` deliberately does not send match notifications. It rebuilds missing signatures for the current namespace and is idempotent for already indexed attachments. To test the notification path, perform ordinary indexing of a new eligible listing/update or a separately authorized processor invocation on known local test records. Do not expect automatic broadcast to all records after reindexing. Do not trigger bulk production notifications for diagnostic purposes.

## 8. Data and ML experiment history

### 8.1 Initial approach: OLX

Bicycle photographs were manually downloaded from listings. Each numeric directory (`1`, `2`, ... `200`) represents one presumed physical instance. Typically there are 2–3 photos, sometimes 4–7. During import, directories receive stable IDs such as `REAL_0001`. Do not rename existing IDs or reuse them for another object.

The main limitation: most photographs show side views, often with nearly identical appearances and the same listing background. Tests showed high Rank-1, but actual bicycles photographed at an angle were sometimes missed. Out-of-distribution performance was not guaranteed. Adding diverse real viewpoints is more valuable than merely increasing the number of near-identical frames.

Import/training chronology:

| Date/experiment | Source and result |
|---|---|
| `reid_hybrid_exp01` | 108 real IDs / 307 images; 6 nonempty synthetic IDs / 57 images; total 114 IDs / 364 images after 1 intra-ID duplicate; cross-ID duplicate conflicts 0 |
| `reid_exp01_20261222_134625` | Extracted 315, rejected 41; real split 64/15/20 IDs, train 175 images; synthetic skipped (unknown provenance) |
| `reid_exp01_20261222_140404` | Pilot with 45 accepted synthetic descriptors (5 IDs); hybrid train 220 images / 69 IDs; same real holdout |
| `reid_real_exp02` / `reid_exp01_20261222_150446` | Extracted 411, rejected 49; train 116 IDs / 314 images, val 15 / test 20; 50 epochs |
| `reid_real_exp03` / `reid_exp01_20261222_155457` | Source of 200 OLX directories; extracted 489, rejected 58; train 143 IDs / 392 images, val 15 / test 20; 100 epochs |
| `reid_final_20261222_162544` | Repeated final real projection training; best epoch=100; test Rank-1=.96, Rank-5=.98, mAP=.9623016 |
| `reid_multiview_20261222_184840` | First Objectron pilot: 50 groups / 400 frames; improvements on OLX and Objectron |
| `reid_multiview_20261222_192117` | Second Objectron pilot: 97 groups / 776 frames; best epoch=100, current candidate |

Important: the number of source directories is not the number of usable IDs after detection/filtering. For example, the last real-only split contained 178 IDs (143+15+20), although 200 directories existed on disk. Reasons include unsuccessful detection and some IDs lacking sufficient usable positive examples. Do not equate rejected image counts with the number of lost groups.

### 8.2 Synthetic data — a discontinued experiment

Generated multi-view images were created from OLX reference photos. Visually similar bicycles sometimes had altered details, decals, sprocket counts, and other structural elements, while the background remained the same. For ReID, this creates label-noise and shortcut-learning risks. Original reference IDs were not reliably recorded.

- During the first extraction, 39 `NOT_DETECTED` and 2 `INSUFFICIENT_EVIDENCE` were recorded across all rejected samples; synthetic group SYN_0001 produced no usable descriptors. SYN_0002..0006 yielded 9/9/9/10/8 accepted descriptors.
- An attempt at interactive provenance mapping inside `python - <<'PY'` ended with EOFError because stdin carried the source code while `input()` tried reading the same stream. Subsequent empty responses meant skip, not training failure.
- The nearest real candidates by cosine similarity do not prove that the generated object originated from them. Do not assign IDs automatically on resemblance alone, especially when the potential parent belongs to val/test. If synthetic data are used, retain parent identity and inherit its split; synthetic derivatives of holdout items must not enter training.
- The research pilot temporarily enabled `[PILOT] Included without verified provenance`. Its results cannot be treated as independent because of possible split leakage. Do not train a production model this way.
- Real-only v2-R: Rank-1 .92, Rank-5 1.00, mAP .9000. Hybrid v2-H: Rank-1 .90, Rank-5 1.00, mAP .9143. Hybrid validation appeared better, but top-1 decreased on test; the isolated contribution of synthetic data was not demonstrated.

**Owner's decision:** use real data only going forward; discontinue generation of synthetic images. Retain the old synthetic dataset as research history if desired, without automatically including it in current training. Do not delete source data without explicit authorization.

### 8.3 Objectron: addressing the viewpoint deficit

Source: Google Research Objectron ([repository](https://github.com/google-research-datasets/Objectron)). The official table lists 476 videos in the bike category, which includes scooters/motorcycles as well as bicycles. The source category alone is insufficient labeling for our model. Verify the current index and source licensing terms before future scaling/commercial use. Do not assume publicly downloadable data are automatically authorized for every purpose.

Index: `index/bike_annotations_train`, entries `bike/batch-<n>/<id>`. Video URL: `https://storage.googleapis.com/objectron/videos/<entry>/video.MOV`. When downloading, limit the number of videos, check all subdirectories for existing files, retain stable original names `bike_batch-<n>_<id>.MOV`, and use `.part` until completion. Do not download the entire multi-gigabyte dataset unnecessarily. An earlier download was stopped at approximately 590 MiB / 31 MOV files; subsequent downloads used bounded batches of 100 videos.

Dataset organization:

```text
~/Downloads/Objectron/
  bike/                   # original batch (if retained)
  bike_batch02/           # subsequent download batch
  sorted/
    bicycle/              # manually verified bicycles
    ...                   # retain scooters/motorcycles separately for future use

~/Moderator-CNN/datasets/items/bicycle/objectron_pilot/
  OBJ_bike_batch-0_23/
    frame_001.jpg
    ...                   # 8 individual JPEGs per group
  OBJ_bike_batch-0_47/
  ...
```

One video = one working identity group (`OBJ_<video.stem>`). This is an approximation, not a strict guarantee that the same physical bicycle does not appear in several clips. Within one clip, the background, bicycle condition, and illumination are correlated; a video benchmark is therefore not a substitute for testing independent real listing photographs. Never split frames from a single clip across different splits.

Frame preparation: 8 approximately uniformly spaced frames (the latest procedure used `np.linspace(0, total_frames-1, 8, dtype=int)`), maximum side length 1600 px, aspect-ratio-preserving resize, JPEG quality 90. OpenCV `VideoCapture`. If all eight frames cannot be decoded, do not mark the group as successfully prepared. Do not recreate old groups if a directory with the same video stem already exists; after a failure, verify completeness before skipping an existing directory. Retain source files. The API subsequently performs its own ROI/224px preprocessing; do not resize the entire original image to 224×224 before object detection.

First pilot: 50 IDs / 400 JPEGs / 135 MiB. Second pilot: 97 source MOV files; 47 new IDs processed, 50 existing groups skipped, failed videos=0, total 97 IDs / 776 JPEGs. No further downloads under the current assignment.

### 8.4 Single trainer: how to repeat training

From the `~/Moderator-CNN` root:

```bash
./venv/bin/python -u -m scripts.items.train_bicycle_reid --epochs 100
```

This is the initial run with the original reference run and a fixed randomized Objectron split. For comparable dataset expansion, use the already implemented argument:

```bash
./venv/bin/python -u -m scripts.items.train_bicycle_reid \
  --objectron-split-from runs/items/reid_multiview_20261222_184840/objectron_features.pt \
  --epochs 100
```

Do not start a new trainer run without the retained split within the same comparison series. During normal expansion, keep old val/test groups unchanged and add new groups only to training. A new independent benchmark requires a separately held-out dataset that has not previously been used to choose epochs, thresholds, or other decisions.

The trainer created during this session uses:

- `--reference-run` default `runs/items/reid_exp01_20261222_155457`.
- `--objectron` default `datasets/items/bicycle/objectron_pilot`.
- The old `baseline_features.pt` (489 OLX baseline descriptors, metadata) and `findway_bicycle_reid_v2_real.pt` from the reference run (train/val/test ID lists). The old OLX split is preserved without modification.
- The stable current production checkpoint as the initial projection; this source must not contain training IDs overlapping the holdout. For a strict comparison of 50/97, starting weights were identical; production metrics are identical in the reports. After promotion, the active checkpoint will change, so reproducing the old experiment exactly requires the corresponding archived starting artifact and explicit initial-weight selection.
- `_resolve_feature_space(VIRSConfig())` for baseline configuration without a projection; `create_virs_pipeline(config=..., preload_models=True)`; only YOLO + DINO for new features, avoiding a cascade through an already trained projection.
- Reuse of real OLX descriptors; Objectron features are extracted again by this trainer. Successful `PROCESSED` baseline features must be 384D, finite, and normalized; failures/undetected images are excluded and logged. Identities with fewer than two accepted frames are excluded from their respective split.
- Exact duplicate detection using Objectron file SHA values; cross-ID identical conflicts are excluded; comparison against OLX hashes is performed only when hashes are present in cached metadata. This is not a near-duplicate detector or proof of physical-instance independence.
- Initial Objectron split: 32 train / 8 validation / 10 test video IDs before inference filtering (50 total). After adding 47 new clips: 79/8/10 before filtering, with old holdout IDs unchanged. The actual test contained 35 accepted queries; not all 80 original frames from the holdout clips participated in scoring.
- Seed 42, CPU, torch 4 threads in this implementation; `Linear(384,128,bias=False)`, AdamW LR 3e-4/weight_decay 1e-4, supervised contrastive loss (temperature .10), at most 4 randomly sampled images per identity per epoch. Validation selects the epoch using mean mAP across OLX and Objectron with equal domain weights; initial weights (epoch 0) are also a candidate if training fails to improve the criterion.
- Output in `runs/items/reid_multiview_<timestamp>/`: `bicycle_reid_projection.pt`, `results.json`, `objectron_features.pt` (features/metadata/pre-filter split), `objectron_rejected.json`. Production is not automatically modified.

For Python imports, run from the project root using `python -m scripts.items...`. Previously, `python scripts/items/train_bicycle_reid_exp01.py` produced `ModuleNotFoundError: No module named app`, and attempting to run the nonexistent `scripts.items.train_bicycle_hybrid_cached` produced `No module named ...`. Do not generate another trainer to solve these issues; first check which scripts actually exist. Do not install extra dependencies unnecessarily.

If future iterations use additional sources, extend the understandable existing data-prep/trainer interface rather than changing FastAPI, Rails, or the manifest to launch an experiment. For reproducibility, retain dataset provenance, exact split, seed, starting checkpoint SHA, configuration, and report.

## 9. Experiment results: reference tables

All metrics below represent retrieval on small, known test datasets. Rank-1 is the proportion of queries for which the correct ID ranks first; Rank-5 means the correct ID occurs among the first five results. mAP is mean AP over the ranking of all relevant objects. These metrics are not the probability of a true match or notification accuracy. Positive/negative means represent average similarity for same/different labels, not thresholds or FAR/FRR.

### 9.1 Real OLX and synthetic experiments

| Model | Rank-1 | Rank-5 | mAP | Positive mean | Negative mean |
|---|---:|---:|---:|---:|---:|
| DINOv2 baseline | .6400 | .8600 | .6576 | .8119 | .7070 |
| Original Bicycle ReID v1 | .8800 | .9600 | .8776 | .6544 | .1699 |
| v2-R, 108 OLX | .9200 | 1.0000 | .9000 | .5985 | .0585 |
| v2-H, unverified synthetic pilot | .9000 | 1.0000 | .9143 | .6103 | .0549 |
| v2-R expanded, 50 epochs | .9400 | .9600 | .9429 | .6186 | .0458 |
| v2-R 200 OLX, 100 epochs | .9600 | .9800 | .9623 | .6045 | .0422 |

The real-only improvement relative to baseline is substantial, but the original OLX holdout of 20 IDs / 50 queries was repeatedly used for comparisons and decisions. Refer to it as a retained benchmark, not a completely independent final evaluation.

### 9.2 Multiview (common starting production projection)

| Domain/metric | Before Objectron (production reference) | 50 videos (`184840`) | 97 videos (`192117`) |
|---|---:|---:|---:|
| OLX queries | 50 | 50 | 50 |
| OLX Rank-1 | .960000 | .980000 | .980000 |
| OLX Rank-5 | .980000 | 1.000000 | 1.000000 |
| OLX mAP | .962301589 | .980000001 | .979000000 |
| OLX positive_mean | .604451418 | .604626656 | .623292267 |
| OLX negative_mean | .042207662 | .044117056 | .062656388 |
| Objectron queries | 35 | 35 | 35 |
| Objectron Rank-1 | .914285714 | .942857143 | .971428571 |
| Objectron Rank-5 | 1.000000 | 1.000000 | 1.000000 |
| Objectron mAP | .899445219 | .927897438 | .956556325 |
| Objectron positive_mean | .546007454 | .545933008 | .547096372 |
| Objectron negative_mean | .174319789 | .117958196 | .071865045 |
| Best epoch (candidate) | — | 98 | 100 |

Conclusions: Objectron Rank-1 increased from 32/35 to 34/35; from 50 to 97 videos, it increased from 33/35 to 34/35. mAP improved by 5.71 percentage points relative to the original model and 2.87 percentage points relative to 50 videos. Objectron negative mean decreased by approximately 58.8% relative to the original, while same-object mean was almost unchanged. OLX Rank-1 was 49/50; after the second experiment mAP declined slightly by 0.1 percentage points and mean negative increased to .06266, so do not claim unconditional improvements across all metrics; the average positive−negative gap remained practically unchanged relative to 50 videos. Adding 47 groups is promising, but 35 queries constitute a very small evaluation set and the difference is one query. Do not claim statistical significance without ID-level analysis, and do not confuse within-clip generalization with cross-domain/cross-session retrieval.

Training with Objectron data and additional epochs occurred simultaneously. Comparison with production does not fully isolate the contribution of Objectron without matched OLX-only retraining. The two Multiview runs are more directly comparable because they used a common initial projection and fixed holdout. At this stage, no additional ablation run will be performed, per the owner's decision.

## 10. Calibration: a separate task from Rank-1/mAP

The goal is not only to find the nearest neighbor but to determine whether the signal is strong enough to send a possible-match notification.

For positive (same ID) and negative (different ID) pairs:

- FAR = accepted negative pairs / all negative pairs.
- FRR = rejected positive pairs / all positive pairs.
- Similarity >= threshold means the signal is accepted. Increasing the threshold generally lowers FAR and raises FRR.
- A threshold of 0.65 does not mean a 65% probability of identity. Cosine similarity depends on the feature space and distribution. Positive and negative means do not replace distributions and calibration.
- Always select the threshold on validation, then evaluate on test. Do not tune the threshold by inspecting test outcomes; if this happens, obtain a new holdout.
- Zero observed FAR applies only to the finite evaluation sample, not a guarantee of zero-FAR production. Correlated pairs from a single clip and repeated images reduce the effective sample size.

### 10.1 Historical calibration before Objectron

For `reid_final_20261222_162544`, threshold `0.571861` was selected.

| Dataset | FAR | FRR | False accepts | False rejects |
|---|---:|---:|---:|---:|
| Validation | 0 | .514286 | 0 | 18 |
| Test | 0 | .441860 | 0 | 19 |
| Test with the old threshold 0.65 | 0 | .651163 | 0 | 28 |

A crucial distinction: Rank-1 .96 alongside FRR .44186 means good ranking but many pairs below the strict threshold. This is why notifications may be absent despite high retrieval accuracy. Do not lower the threshold arbitrarily for one favorable example.

### 10.2 Current candidate and reproducible calibration

During the current session, a command was prepared for `runs/items/reid_multiview_20261222_192117`: load its projection, the OLX reference baseline cache, and the Objectron feature cache; select IDs from checkpoint `validation_ids`, `test_ids`, verify no overlap with `training_ids`; apply L2 normalization → linear projection → L2 normalization; compute cosine for unique `i<j` pairs within each domain.

Conservative rule: `threshold = ceil((max(validation_negative_both_domains) + 1e-6) * 1e6) / 1e6`, with a positive lower bound; fail if threshold >1. Check FAR/FRR separately for OLX and Objectron on validation and test, and compare the old threshold. Evaluate the trade-off in relation to business risk; do not promote a candidate with unacceptable FRR or false matches merely because Rank-1 is high.

Expected output: `runs/items/reid_multiview_20261222_192117/calibration.json`. **Final threshold/FAR/FRR results have not been received in the conversation.** Verify the file on the development machine. Do not default to 0.571861 for the new weights. Within-domain calibration does not evaluate cross-domain hard negatives or actual unrelated listings. Long-term operation needs a fresh real-world holdout containing different locations/shooting conditions and visually similar but distinct bicycles; this is a known limitation for now, not a new mandatory project.

## 11. Operational runbook: ordinary weight updates

### 11.1 Principle and minimal release checklist

1. Prepare data (if new data have arrived); launch the existing trainer from the project root.
2. Compare candidate metrics with production on a fixed benchmark; accept the candidate.
3. Calibrate on validation and evaluate on test; save the report.
4. Verify the correct checkpoint, install it in the **single active path** in a coordinated update, and update the manifest (SHA, namespace, threshold). If needed, retain the rollback checkpoint + manifest together outside the active registry. Do not introduce a second active slot or modify Rails.
5. Run local regression tests and check real behavior; ensure the local CNN process has restarted with the new weights (lazy loading/cache may retain old values until restart).
6. Perform standard deployment, then check health/meta, reindex only the affected category, and verify normal notifications.

Do not change code during retraining, audit the entire Docker/Compose/Git infrastructure without a reason, or introduce hundreds of new lines for a single weight replacement. The owner explicitly rejected such practices. If deployment/Docker/Python version changed, appropriate infrastructure checks are justified; if only data/weights change, do not conflate this with a separate infrastructure audit.

### 11.2 Active weight verification (if needed)

From `~/Moderator-CNN`:

```bash
./venv/bin/python - <<'PY'
import json, hashlib, torch
from pathlib import Path
m = json.loads(Path('models/items/manifest.json').read_text())
a = m['models']['findway_bicycle_reid_v1']
p = Path('models/items') / a['path']
assert hashlib.sha256(p.read_bytes()).hexdigest() == a['sha256']
x = torch.load(p, map_location='cpu', weights_only=True)
y = torch.load('runs/items/reid_multiview_20261222_192117/bicycle_reid_projection.pt',
               map_location='cpu', weights_only=True)
w = x['state_dict']['projection.weight']
assert tuple(w.shape) == (128, 384) and torch.isfinite(w).all()
assert torch.equal(w, y['state_dict']['projection.weight'])
print('Active weights match candidate; checksum OK')
print('Calibration:', m.get('calibration', {}).get('bicycle'))
PY
```

If the target checkpoint differs, deliberately replace the `runs/...` path. The check does not modify files. It compares tensors, not necessarily byte-for-byte equality with the experimental file, since promotion metadata may have changed. Do not claim that the operation was completed if no log has been supplied.

### 11.3 Regression testing

```bash
cd ~/Moderator-CNN
./venv/bin/python -m pytest test/items -q
```

Latest log: **154 passed, 2 warnings in 4.06s**. Previously 153 passed before contract refactoring. The anyio/pytest `CallSpec2` deprecation and Starlette TestClient/httpx deprecation warnings are not failures. Do not update dependencies merely because of these warnings during this release. Unit/regression tests verify the contract and functionality; they do not establish retrieval generalization or absence of failures on user photographs.

Rails suite: 207 examples, 0 failures (from an earlier post-refactor verification session); rerunning Rails tests is primarily warranted when Rails changes. Do not invent new spec paths if they are unknown; use the current snapshot.

### 11.4 Local runtime verification

Start the local CNN using the project's existing standard command. If using Uvicorn, verify the actual entrypoint and port in the current project; do not start a second process on an occupied port.

```bash
curl -fsS http://127.0.0.1:8001/api/v1/items/health | python3 -m json.tool
curl -fsS http://127.0.0.1:8001/api/v1/items/meta | python3 -m json.tool
```

`feature_spaces.bicycle.namespace` must match the active calibration, and `match_min_similarity` must be the current numeric value, not null (if matching has been approved for activation). Compare with the current manifest; an old process may return an old namespace. GET health does not prove that weights are accessible on the first inference. Perform a few real/baseline positive and hard-negative cross-view checks using images not included in training, including a case where the detector misses the object. Example API call (substitute actual paths):

```bash
curl -fsS http://127.0.0.1:8001/api/v1/items/verify-pair \
  -F "category=bicycle" \
  -F "image_a=@/path/to/image_a.jpg" \
  -F "image_b=@/path/to/image_b.jpg" | python3 -m json.tool
```

Evaluate `status`, `cosine_similarity`, `feature_namespace`, and geometric evidence. Do not interpret HTTP 200 as always meaning `processed`: it may be `not_detected`/`insufficient_evidence` or another domain-level status. SIFT may provide weak geometry under large perspective changes; it is evidence, not a guarantee.

### 11.5 Deployment and reindexing

After accepting the candidate, use the standard command without modifying the deployment script:

```bash
cd ~/Moderator-CNN
bash deploy.sh
```

Expect artifact validation, runtime import, startup, and API health. Actual logs for the latest Multiview deployment are not yet available. Do not mark the task complete before confirmation. If necessary, inspect `docker logs --tail 100 cnn_moderator`, state/restarts/OOM, and server `/meta`. Do not enter passwords in STATE; use existing access arrangements.

Recompute signatures whenever the feature-space revision changes; old vectors must not be compared with new ones. Reindexing does not mean retraining. On the machine/container running Rails and pointing to the appropriate CNN:

```bash
cd ~/app_search
RAILS_ENV=development bundle exec rails runner \
  'pp Virs::IndexingService.new.reindex!(category: "bicycle")'
```

This is a **local** command, not production. For production, use the standard Rails runner invocation in the actual production environment/container, with the correct database and CNN address, only after verifying the target environment. Do not run the dev command in production by analogy. `reindex!` is repeatable: it skips already indexed current-namespace attachments, returns counts by status, and stops if a revision change is detected during indexing. Do not truncate tables or delete records/old signatures without separate approval. Older signatures may remain for provenance but do not participate in current retrieval.

### 11.6 Quick diagnosis of missing notifications (if needed)

Instead of broad refactoring, first identify the specific link where the signal was lost:

| Observation | Check |
|---|---|
| CNN unavailable | Runtime logs, imports, service address and port |
| API 200, no feature | Domain status: `NOT_DETECTED`, `INSUFFICIENT_EVIDENCE`, moderation/admission |
| Threshold null | Manifest calibration namespace differs from fingerprint, or threshold is missing/invalid |
| Active signatures count small/zero | Old namespaces, reindex status, owner/blob approval, category and eligibility |
| `[THING MATCH]` with low score | Calibration/model quality/distinct-object pair; do not modify ENV arbitrarily |
| High score, no messages | Check eligibility, source/candidate existence, recipient, duplicate suppression, job logs |
| Reindex completed, no messages | Expected behavior: reindex does not send notifications |
| Weights changed, API still old | Local process/container not restarted or client points to the wrong service |

Local diagnostics:

```bash
cd ~/app_search
tail -n 5000 log/development.log | \
  grep -Ei '\[VIRS\]|\[THING MATCH\]|NotificationService|ContractError|indexing_discarded' | \
  grep -Eiv 'SELECT |INSERT INTO |UPDATE "|DELETE FROM ' | tail -n 60
```

Active feature space + count (local DB, read-only):

```bash
RAILS_ENV=development bundle exec rails runner '
ActiveRecord::Base.logger = nil
space = Virs::Client.new.feature_space(category: "bicycle")
pp space
scope = Virs::RetrievalEligibility.scope(
  authorized_things: Thing.all,
  category: "bicycle",
  namespace: space.fetch("namespace")
)
puts "Active signatures: #{scope.count}"
pp VirsSignature.group(:category, :namespace, :checkpoint_sha256).count
'
```

`Thing.all` here is a diagnostic scope for an operator on their own dev DB, not a user authorization policy. Do not mechanically transfer it into user-facing search.

For rollback, restore the matching previous checkpoint+manifest (and previous Docker image if necessary), restart the service, and verify the previous `/meta`; confirm that signatures for that namespace exist or reindex as needed. Do not mix the old threshold with the new projection.

## 12. Observability status, limitations, and development plan

At this stage, FindWay is building infrastructure and initial ML engines; there is not yet a representative real-user workload. NLP moderation has Grafana monitoring according to the owner; equivalent CV model-behavior monitoring has not yet been implemented. MLflow has not been integrated. Operational CPU/RAM/restarts/health metrics are not the same as model metrics. Do not introduce MLflow or a new observability platform as part of another retraining run. Potential future work after launch:

- Versioning/experiment tracking and artifacts, model metrics and latency, detection failures, candidate and rejection counts, notifications/dedup, drift; once ground truth is available, FAR/FRR/precision-recall on actual user data. Collection must respect privacy and retention requirements.
- Separate testing of hard negatives (e.g., identical commercial model, similar color/components), low light, cropping, occlusion, different locations and backgrounds, large perspective changes; OLX ↔ other-source domain crossover.
- Champion/challenger and rollback through a centralized lifecycle when needed, rather than hardcoded backend branches. MLflow is a tracking/registry tool, not automatic monitoring of every model without instrumentation and data.
- Expand the dataset if a demonstrated data deficit or drift arises. For now, 97 video groups plus OLX are sufficient for the current pilot; do not claim that the data cover every real-world case.
- Next categories: motorcycle/scooter (Objectron source videos retained), car, and other items. Different categories require separate data, strategies, calibration, and category-aware namespaces. Current Rails supported categories contain only bicycle; adding a genuinely new category is a separate integration task. Do not modify the existing bicycle model merely to add a category.
- OCR/retouching of license plates, VINs, keys, and other sensitive details — a separate CV pipeline with a considered privacy policy. Do not mix masking into the current ReID pipeline without testing its effect on features. Details of the future architecture have not yet been agreed.

## 13. What to record after completing the current release

Leave the following fields empty until actual logs become available, then update this STATE with a narrow change:

```yaml
latest_candidate: runs/items/reid_multiview_20261222_192117/bicycle_reid_projection.pt
candidate_best_epoch: 100
olx_rank1: 0.98
olx_map: 0.9789999997615815
objectron_rank1: 0.9714285714285714
objectron_map: 0.9565563252993993
cnn_tests: 154_passed
active_weight_sha256: null  # verify the actual latest release
active_namespace: null      # verify /meta for the latest release
calibrated_threshold: null  # calibration result for the latest candidate
validation_far_frr: null
holdout_far_frr: null
local_notification_check: null
production_deployed_at: null
production_health: null
production_reindex_result: null
production_notification_check: null
```

## 14. STATE maintenance rules for future sessions

This file is a living record of accepted decisions, not a changelog of every line of code. At each significant milestone, add the date, modified component, rationale, verified commands/metrics/artifacts, rejected alternatives, remaining tasks, promotion decision, and known limitations. Do not rewrite history or report planned actions as completed. The snapshot contains current code; STATE preserves context that would otherwise be lost when changing chats.

For the next AI session, use the following brief instruction:

> Read STATE_VIRS_BICYCLE.md and the current snapshot. Identify the current VIRS development stage and verify the actual code and latest logs. Preserve the chosen architecture and existing API contract; when retraining, do not modify Rails, ENV, Docker, or production code unless strictly necessary. Propose minimal, verifiable changes and repeatable commands. Do not copy historical SHA/threshold/namespace values as current. Clearly separate confirmed findings from assumptions. After completing the task, update STATE_VIRS_BICYCLE.md with a narrow change.

---

**Sources of this engineering record:** terminal logs, experiment results, and manifest supplied during the session; saved post-refactor snapshots `work/Moderator-CNN` and `work/app_search` (config/client/processor/indexing/retrieval/signature/embedding code verified); the trainer described during the session and its subsequent modification. The current development machine and production environment were not directly verified when compiling this record. The full current snapshot that the owner intends to create should clarify possible subsequent changes. Secrets and credentials have intentionally been omitted.
