# FindWay VIRS — Motorcycle Integration State

**State date:** 2026-12-22  
**Document language:** English  
**Scope:** Motorcycle visual instance retrieval, extension of existing Bicycle VIRS  
**Repositories:** `~/Moderator-CNN` (Python / FastAPI) and `~/app_search` (Ruby on Rails)  
**Status:** Local end-to-end integration verified; production deployment not confirmed  
**System / schema:** FindWay VIRS 1.0.0 / 1.0

> This is a technical continuity document, not a source-code snapshot. It records why decisions were made, what was actually tested, the operating contract, and the work that remains. Use it with the current source tree. Do not treat the recorded historical digests or thresholds as values to hardcode into application code.

## 1. Executive state and acceptance evidence

Motorcycle ReID has been integrated as a second independent category in the existing Visual Instance Retrieval System (VIRS). The existing Bicycle pipeline and feature-space contract were preserved. Both categories use a common API and asynchronous indexing and notification infrastructure.

| Acceptance item | Result as of this session |
|---|---|
| Motorcycle descriptor training | Completed |
| Local checkpoint registration and loading | Confirmed |
| CNN category routing and inference | Confirmed |
| Independent feature namespace | Confirmed |
| Rails category routing | Confirmed |
| Image-level moderation and indexing | Confirmed |
| pgvector similarity retrieval | Confirmed |
| Model-calibration metadata transfer | Confirmed |
| End-to-end notification creation | Confirmed, message #476 |
| Notification delivery | Confirmed by operator, approximately one-minute delay |
| Cross-angle behavior | Positive qualitative operator observation; formal cross-angle benchmark still pending |
| Python VIRS regression suite | 157 passed, 2 dependency warnings |
| Rails selected VIRS regression suite | 208 examples, 0 failures |
| Production rollout | Not confirmed by session evidence |
| Category-change signature lifecycle | Open issue, see §11 |

Total selected automated tests: **365 passed / zero failures**. This does not claim that every test in both repositories was executed.

## 2. Engineering principles established by the session

1. VIRS identifies a specific physical instance, not merely a semantic object class.
2. CNN owns detector selection, embedding weights, preprocessing, artifact integrity, feature-space identity and calibrated numerical thresholds.
3. Rails owns announcement routing, authorization, moderation admission, persistence, asynchronous indexing, candidate retrieval and notification policy.
4. Model retraining must not require Rails code changes, new Rails ENV variables or a parallel service.
5. Keep one active projection artifact per category in its existing stable logical slot. Archive research checkpoints outside the serving model registry if needed for reproducibility. Do not proliferate active `v2`, `v3`, etc. branches on every retraining.
6. A category addition is a one-time application integration change. A weight update or recalibration of an existing category is an artifact/configuration change in CNN.
7. Do not mix vectors from different feature namespaces, even when both contain 384 numbers.
8. Reuse shared model loaders and common processing. Do not copy entire pipelines for every object type.
9. Prefer a small targeted patch over rewriting complete project files. Do not touch Docker Compose, deployment scripts, unrelated modules or existing biometric systems without a concrete reason.
10. A successful unit test or HTTP 200 response is not proof of end-to-end matching and delivery.

## 3. Architecture

```mermaid
flowchart TD
  A[Thing announcement] --> B[Item moderation]
  B --> C[ThingProcessor / CategoryMapper]
  C --> D[Virs IndexingJob / virs_indexing]
  D --> E[Image approval / moderation gate]
  E --> F[Common VIRS Client]
  F --> G[POST /api/v1/items/analyze]
  G --> H[Category-aware YOLO detection]
  H --> I[Shared vehicle ROI and preprocessing]
  I --> J[Shared DINOv2 ViT-S/14]
  J --> K[Bicycle metric projection]
  J --> L[Motorcycle metric projection]
  K --> M[384D Bicycle namespace]
  L --> N[384D Motorcycle namespace]
  M --> O[PostgreSQL / pgvector]
  N --> O
  O --> P[Authorized candidate retrieval]
  Q[GET /api/v1/items/meta] --> P
  P --> R[ThingProcessor notification policy]
  R --> S[NotificationService / asynchronous delivery]
```

### 3.1 CNN components

- General detector: pretrained `items_yolov8n` (COCO, bicycle class 1, motorcycle class 3). The existing specialized Bicycle detector option is preserved; if a category uses a different detector artifact it must not be forced to share the same detector instance.
- Common backbone: `items_dinov2_vits14`, DINOv2 ViT-S/14 (384-dimensional input descriptors for ReID).
- Motorcycle ReID: independent trained linear metric projection, native output 128 dimensions, served in the existing 384-dimensional VIRS representation. Native 128D projected vectors are normalized and represented in the existing 384D contract; consult current embedding implementation before changing the representation.
- The current pipeline serves normalized vectors for cosine similarity.
- CPU-first and offline local model loading. Runtime concurrency: 1. Lazy runtime initialization. Shared DINOv2 instance and shared detector where configurations match; independent projection weights.
- Pair verification: SIFT + RANSAC homography. This produces geometric evidence; it does not by itself establish identity.
- Geometry is not required by the current Rails cosine-based notification path. `/verify-pair` and `/analyze` have different response semantics.

### 3.2 CNN implementation changes (one-time integration)

| File under `app/items/` | Role of the change |
|---|---|
| `config.py` | Generic vehicle settings, Bicycle/Motorcycle category configurations, independently resolved feature spaces and manifest calibration. Motorcycle registration is conditional on a ready registered artifact. |
| `categories/bicycle.py` | Reduced to a compatibility wrapper around shared vehicle processing; Bicycle behavior retained. |
| `categories/vehicle.py` | Shared category-aware detection, single-object admission, ROI extraction and descriptor orchestration. |
| `extractors/embedding.py` | Generic metric projection loader validating artifact identity, metadata and matrix shape. Historical bicycle loader import retained for compatibility. |
| `pipeline.py` | Shared registry, routing and separate projections; reuse shared backbone/detector when applicable. |
| `router.py` | Existing endpoints support Motorcycle and expose a per-category metadata map. |
| `banner.py` | Report registered categories dynamically. |

The original Bicycle file was shortened deliberately because common behavior moved to a shared implementation, not because recognition functionality was removed. Original Bicycle-only factory use remains compatible; the production router passes the registered Motorcycle configuration. The integration patch included targeted router/factory regression coverage. Full end-to-end and deployment checks remain essential after any code update.

## 4. Dataset and training history

### 4.1 Why Objectron

Earlier Bicycle experiments exposed limitations of generated imagery and photos from a single viewpoint. Google Objectron short real-world sequences offer multiple camera angles around one object, which is useful for instance-level metric learning. Objectron's bike category is mixed: bicycles, motorcycles, scooters and similar vehicles. Manual category sorting was necessary; do not assume every video is a conventional motorcycle.

Source video directory (operator workstation):

```text
~/Downloads/Objectron/sorted/motorcycle/
```

Prepared dataset:

```text
~/Moderator-CNN/datasets/items/motorcycle/objectron_pilot/
```

Each video/physical object is treated initially as an identity group, with eight extracted frames. Video identity is a practical proxy; check repeated recordings of the same physical object across videos, and keep them in the same split. Do not label different physical motorcycles as one identity solely because they share a brand or model.

| Dataset item | Recorded count |
|---|---:|
| Video identities imported | 103 |
| Frames per identity | 8 |
| Total extracted image files | 824 |
| Failed videos during extraction | 0 |
| Accepted feature extraction | 437 (53.03%) |
| Rejected feature extraction | 387 (46.97%) |
| Ambiguous detections | 196 |
| Not detected | 191 |

### 4.2 Split and artifact paths

| Split | Reported identity groups | Reported images |
|---|---:|---:|
| Train | 52 | 283 |
| Validation | 15 | 69 |
| Test | 16 | 76 |
| Total assigned to reported splits | 83 | 428 |

Feature extraction accepted 437 images, while the reported split counts total 428. The nine-image difference was not explained in the session logs; inspect cache metadata and split eligibility before reproducing the split. Do not silently infer that all accepted frames were used. Preserve identity-disjoint splits and frozen validation/test sets during follow-up experiments. Check for cross-video duplicates, frame near-duplicates and angle diversity. The dataset was scooter-heavy, with relatively fewer sports/adventure/cruiser motorcycles; this is a distribution limitation, not evidence that the trained model cannot recognize them at all.

Recorded experiment artifacts (operator's local filesystem):

```text
runs/items/motorcycle_baseline_20261222_201545/baseline_features.pt
runs/items/motorcycle_reid_20261222_201912/motorcycle_reid_projection.pt
```

Best reported epoch: **100**. The training is a supervised metric projection on extracted descriptors, not full YOLO or DINOv2 backbone retraining. The experiment logs reported unchanged production weights during training. A checkpoint registration/serving installation followed later.

The precise training script, optimizer parameters, frame-extraction command, random seed and full split manifest were not supplied in a verified current source file during the handoff. Recover these from the run directory/checkpoint or original local command history before asserting exact reproducibility. Do not invent a training module or command that might not exist. Future work should retain one reusable training entrypoint, explicit parameters, recorded image groups, split IDs and a calibration report. No new trainer was generated by this documentation step.

### 4.3 Held-out test results (76 queries)

| Metric | DINOv2 baseline | Motorcycle ReID | Delta |
|---|---:|---:|---:|
| Rank-1 | 75.00% | 81.58% | +6.58 pp |
| Rank-5 | 86.84% | 88.16% | +1.32 pp |
| mAP | 62.62% | 73.44% | +10.82 pp |
| Mean same-ID cosine | 0.7336919 | 0.5342587 | -0.1994332 |
| Mean different-ID cosine | 0.4942290 | 0.0350503 | -0.4591787 |

The projection greatly reduced the mean negative similarity, with improved retrieval metrics despite lower average positive similarity. Rank metrics are not equivalent to thresholded identity acceptance or notification recall. The test consists of frames of held-out objects in one dataset domain; it is not an independent field benchmark on all classes of motorcycle.

## 5. Registered artifact and feature-space contract

Stable Motorcycle serving model ID: `findway_motorcycle_reid_v1`.

The `_v1` label is an existing logical serving ID, not an instruction to create a new logical ID on each training cycle. Installed model path reported in integration:

```text
models/items/embedding/motorcycle_reid_projection_v1.pt
```

Registry: `models/items/manifest.json`. The loader expects the following checkpoint metadata: `architecture=linear_projection`, `input_dimensions=384`, `output_dimensions=128`, `detector=items_yolov8n`, `backbone=items_dinov2_vits14`, and the registered `model_id`. It validates `state_dict["projection.weight"]` shape `(128, 384)` and finite values. Do not bypass these validations or edit checkpoint metadata by hand merely to make a load succeed. The actual Motorcycle checkpoint SHA-256 was not included in the user-visible logs; retrieve it from the installed artifact and validate it against the current manifest. Do not substitute any earlier Bicycle checksum.

### 5.1 Observed active namespaces

| Category | Observed active namespace (historical state) |
|---|---|
| Bicycle | `virs.bicycle.global.v3.66eaf3503d88d0f0bbe06bb06876a5b51c6ac17a5d55028e1ed2b6bffa025f04` |
| Motorcycle | `virs.motorcycle.global.v1.2713f8a8de2d207babe3c10cac942359abdc61c1d6c9169950e39ad1cbdc3137` |

The Bicycle namespace did not change during Motorcycle integration. Namespace identity is computed in CNN from relevant model artifacts, detection and embedding settings, ROI configuration and class identity. Rails must not store these namespace strings as expected current releases in application constants. It must read the live namespace from `/meta`. Database rows may retain namespace/checksum provenance for compatibility checks and audit.

Changing detector confidence, ROI processing, backbone or projection weights may change the derived namespace even if embedding dimensionality stays constant. Reindexing of eligible images will then be required before their vectors can take part in the new space. Never compare old and new incompatible embeddings. Threshold-only changes for the same namespace do not require re-embedding.

## 6. Calibration and decision policy

### 6.1 Current calibration experiment

Threshold chosen on validation: **0.690417** (conservative, zero observed false accepts on that validation sample).

| Metric | Validation | Test |
|---|---:|---:|
| Positive pairs | 152 | 171 |
| Negative pairs | 2,194 | 2,679 |
| False accepts | 0 | 0 |
| False rejects | 90 | 122 |
| Observed FAR | 0.00% | 0.00% |
| FRR | 59.2105% | 71.3450% |
| Positive mean | 0.582800 | 0.534259 |
| Negative mean | 0.071706 | 0.035050 |

This threshold is suitable for a conservative local pilot, but misses many true same-object pairs in the reported test. Zero observed false accepts is not a guarantee of zero real-world FAR. Pair observations share identities/frames and are not independent; report exposure and uncertainty instead of claiming production safety from these sample counts. Select any alternative threshold on validation only, then evaluate on an untouched held-out test and a real-world cross-domain set. Do not tune against individual production examples or repeatedly optimize against the same test split.

Three distinct numerical settings must not be confused:

- YOLO confidence: 0.40 for current general Motorcycle detector (object detection admission).
- YOLO NMS IoU: 0.45 (suppression of overlapping detections).
- ReID cosine threshold: 0.690417 (Rails notification matching policy for the current model namespace).

A failure at detection cannot be fixed by changing the ReID threshold. The threshold is a similarity score, not a probability that two objects are identical.

### 6.2 Serving calibration

The existing manifest carries independent calibration records. Example excerpt of the relevant values at the end of the session (not an entire replacement manifest):

```json
{
  "calibration": {
    "bicycle": {
      "namespace": "virs.bicycle.global.v3.66eaf3503d88d0f0bbe06bb06876a5b51c6ac17a5d55028e1ed2b6bffa025f04",
      "match_min_similarity": 0.571861
    },
    "motorcycle": {
      "namespace": "virs.motorcycle.global.v1.2713f8a8de2d207babe3c10cac942359abdc61c1d6c9169950e39ad1cbdc3137",
      "match_min_similarity": 0.690417
    }
  }
}
```

The configuration resolver returns `null` when the calibration is absent, invalid or belongs to a different namespace. Fail closed: the existing Rails path logs candidates but skips automatic match notifications when threshold is null. Do not guess a fallback threshold.

Important incident: the manifest was correctly edited, but the running `/meta` still returned null for Motorcycle. A fresh Python import resolved threshold 0.690417 and namespace equality was true. The operator restarted CNN and the calibration became active. Configuration is resolved at module import, not dynamically reloaded on every API request. This was not a model or Rails defect. Restart the CNN process after editing the manifest; do not change Rails ENV or redeploy Rails solely for recalibration.

## 7. API contract and operational diagnostics

Existing prefix: `/api/v1/items`. Development instance used `127.0.0.1:8001`; use the project's normal configured endpoint elsewhere.

| Endpoint | Responsibility |
|---|---|
| `GET /health` | Liveness |
| `GET /ready` | Runtime readiness; may reflect lazy initialization |
| `GET /meta` | Supported categories, dimensions, namespaces and calibration |
| `POST /analyze` | Image + category, detection and visual features |
| `POST /verify-pair` | Image A + image B + category, cosine and geometric evidence |

`/meta` retains the legacy top-level `feature_namespace` for Bicycle and exposes the authoritative `feature_spaces` map keyed by category. `identity_matching_enabled: false` is a CNN contract flag; it does not mean the separately governed Rails retrieval/notification pathway is disabled. `max_concurrent_inference: 1` is an intentional shared runtime limit, not a separate Motorcycle server.

```bash
curl -fsS http://127.0.0.1:8001/api/v1/items/meta | python3 -m json.tool
```

Expected categories: `bicycle`, `motorcycle`; embedding dimensions 384; thresholds 0.571861 and 0.690417 respectively for the recorded releases. On a subsequent model release, use live computed values instead of this historical output.

```bash
cd ~/Moderator-CNN
./venv/bin/python - <<'PY'
import json
from app.items.config import MANIFEST_PATH, CATEGORY_CONFIGS
manifest = json.loads(MANIFEST_PATH.read_text())
print('Manifest:', MANIFEST_PATH)
for category, config in CATEGORY_CONFIGS.items():
    settings = getattr(config, category)
    calibration = manifest.get('calibration', {}).get(category, {})
    print(category, 'namespace:', settings.feature_namespace,
          'threshold:', settings.match_min_similarity,
          'calibration matches:', calibration.get('namespace') == settings.feature_namespace)
PY
```

Compare this fresh interpreter output with the live `/meta` response if a new calibration does not appear.

### 7.1 Local inference checks

Use actual existing paths, not bare filenames from a different directory:

```bash
IMAGE=/absolute/path/to/motorcycle.jpg
curl -fsS http://127.0.0.1:8001/api/v1/items/analyze \
  -F "category=motorcycle" -F "image=@$IMAGE" | \
  python3 -c 'import json,sys;r=json.load(sys.stdin);print(r["status"],r.get("detection"),len(r.get("features",[])),r.get("warnings"))'
```

An accepted full-image analysis should have `status=processed`, class ID 3 for the general COCO model, one normalized visual feature and the expected category namespace. Do not classify a valid HTTP response containing `not_detected` as a successful recognition.

Raw detector diagnostic, not a serving configuration change:

```bash
cd ~/Moderator-CNN
./venv/bin/python - "$IMAGE" <<'PY'
import sys
from ultralytics import YOLO
model = YOLO('models/items/detection/yolov8n.pt')
for result in model.predict(source=sys.argv[1], conf=0.05, imgsz=640,
                            device='cpu', verbose=False, save=False):
    for box in result.boxes:
        print(model.names[int(box.cls.item())], float(box.conf.item()))
PY
```

This reveals low-confidence and other-class predictions. It does not update the production confidence threshold or replace the full preprocessing and admission checks.

## 8. Rails integration (one-time, no model coupling)

### 8.1 Minimal source modifications

`Thing` already belongs to `Phone` (`phone_id`, historical association name for item category). `phone.title` contains stable category codes such as `bicycles`, `motorcycles`, `cars`. `Thing::METADATA_SCHEMA` already contains motorcycle fields such as brand/model, VIN, license plate and color. The item model did not need a new association or controller for Motorcycle VIRS.

The previous `CategoryMapper.for_thing` unconditionally returned `bicycle` for a `Thing`. This was a temporary single-category policy and is not suitable for scaling to multiple independent ReID models. It was replaced with the existing canonical category mapping:

```ruby
# app/services/virs/category_mapper.rb
# Resolve the category from the existing Thing classification.
def for_thing(thing)
  return unless thing.is_a?(Thing)

  resolve(thing.phone&.title)
end
```

In `app/services/virs/configuration.rb`:

```ruby
SUPPORTED_CATEGORIES = %w[bicycle motorcycle].freeze
```

The list expresses which application categories are integrated. It is not a list of model weights. Adding a newly supported category may require one deliberate application routing change, but retraining or recalibrating an existing category does not.

| `phone.title` | Mapped category | Active support in this state |
|---|---|---|
| `bicycles` | `bicycle` | Yes |
| `motorcycles` | `motorcycle` | Yes |
| `cars` | `car` | No |
| `phones` | `phone` | No |
| `documents` | `document` | No |
| `keys` | `keys` | No |
| `bags_wallets` | `bag` | No |
| `other` | `other` | No |

Unsupported or missing categories do not enter the trained retrieval strategies. Jewelry was not mapped in the observed implementation. Other taxonomy extensions need explicit product decisions. Category mapping is not visual detection: the user-selected category now governs routing, and CNN still validates that the expected object is visually present. This intentionally changes the old behavior that attempted Bicycle inference regardless of the category. Independent automatic category discovery would require a deliberate CNN design, not another hardcoded Rails fallback.

The existing mapper RSpec file was updated to reflect nil for missing classification, rejection of unsupported car strategy, and positive Motorcycle routing. No new Rails controller, duplicate processor, queue, notification service, model-specific ENV variable, or hardcoded model checksum/threshold was introduced by the Motorcycle Rails integration. Current application configurations for service URLs/feature activation were retained.

### 8.2 Existing integration responsibility map

| File/service | Responsibility |
|---|---|
| `app/services/virs/configuration.rb` | Application categories, schema contract, input/time bounds, service endpoint, feature switches, namespace format validation |
| `category_mapper.rb` | Map announcement taxonomy to canonical VIRS strategy |
| `client.rb` | HTTP transport and validated per-category live feature-space metadata |
| `response_validator.rb` | Validate response structure, category, feature and source-image integrity |
| `record_eligibility.rb` | Published, approved, visual-safe, safe record gate |
| `moderation_gate.rb`, `approval_writer.rb` | Image-level admission and durable approval provenance |
| `indexing_admission.rb`, `indexing_service.rb` | Bounded indexing orchestration and reindexing |
| `signature_writer.rb` | Governed persistence of compatible embeddings with source and model provenance |
| `retrieval_eligibility.rb` | Authorized record scope, image approval, attachment ownership and current namespace intersection |
| `app/models/virs_signature.rb` | Vector integrity, persisted namespace and feature metadata |
| `app/jobs/virs/indexing_job.rb` | Existing asynchronous `virs_indexing` queue, transient retries, notification dispatch after created/existing result |
| `app/services/processors/thing_processor.rb` | Category routing, enqueue missing signatures, retrieve authorized candidates, apply calibrated threshold |
| `NotificationService.notify_thing_match` | Existing notification creation / duplicate prevention / delivery integration |

`Virs::Client.new.feature_space(category: ...)` validates schema, dimensions, supported category, namespace format and threshold returned by CNN. `ThingProcessor` uses the category's live namespace and numeric threshold; it does not select artifacts or use a cached hardcoded current checksum. Database provenance fields are not a second model registry.

### 8.3 Reindexing versus ordinary operation

A normal announcement triggers moderation and the common indexing job. No independent Rails server or Motorcycle-specific launcher is needed. A one-time repair/reindex command is optional for existing announcements:

```bash
cd ~/app_search
RAILS_ENV=development bundle exec rails runner \
  'pp Virs::IndexingService.new.reindex!(category: "motorcycle")'
```

It runs inside a short-lived Rails runner process, not a server. It indexes eligible existing attachments for the current category/namespace, skips already indexed eligible attachments, then exits. It is not an automatic notification replay. It downloads/moderates as needed using the existing controlled indexing path, so run deliberately in the intended environment. Observed result at initial Motorcycle reindex: `{:not_detected=>2, :created=>1}`.

Reindex when a model release produces a new feature namespace. Do not reindex everything for a threshold-only edit of the same namespace. The normal workflow is a single Rails application + workers + shared CNN service. Do not add a per-category Rails deployment.

## 9. Observed incidents and resolution evidence

### 9.1 Initial pair rejected before embedding

The first randomly selected Motorcycle frames returned `insufficient_evidence`, `cosine_similarity=null`, and query/candidate `motorcycle_not_detected`. The detector was the immediate cause: preprocessing and embedding times were zero. This did not demonstrate that the projection was broken. A smoke test then selected frames that passed `/analyze`, and compared same-object and different-object pairs.

| Live pair check | Same motorcycle | Different motorcycles |
|---|---:|---:|
| Cosine similarity | 0.5875039 | 0.3196032 |
| Tentative SIFT matches | 9 | 4 |
| RANSAC inliers | 4 | 0 |
| Geometry estimated | Yes (weak support) | No |
| Response status | processed | insufficient_evidence |
| Total pair latency | 976.77 ms | 899.13 ms |

The genuine example 0.5875 is below the calibrated threshold 0.690417. Four homography inliers and a low reprojection error do not establish reliable identity; four correspondences are close to minimal geometric support. Do not use this one pair to lower the threshold or to certify all-angle performance. Notice that a pair may contain useful cosine similarity even when geometric verification returns insufficient evidence.

### 9.2 Sport motorcycle diagnostic

A normal sportbike image (`max-itin-7GeprSfVqLQ-unsplash.jpg`) was suspected of being out of domain. The test established that this particular image was handled successfully:

- Raw YOLO prediction confidence: 0.9237.
- Full `/analyze` detection confidence: 0.9262065291.
- `status=processed`; COCO class 3 (`motorcycle`); one feature; zero warnings.
- Full API latency: 535.29 ms; detection 60.66 ms; embedding 61.92 ms; decode 411.83 ms.

The raw and full-pipeline detection scores need not be identical because the API has its own decoding/preprocessing. Both were comfortably above the 0.40 serving detector threshold. A previous `FileNotFoundError` during the raw test was simply a relative path mistake, not model failure. The success of this image disproves a blanket claim that the model cannot process sports motorcycles; quality across the whole category remains an empirical question.

### 9.3 Incorrect category in existing announcement

Existing Thing #3317 had a current Motorcycle category, while its stored photo was a bicycle. Direct analysis of the actual ActiveStorage blob confirmed Bicycle `processed` with confidence 0.90477, Motorcycle `not_detected`. Not producing a motorcycle embedding for this image is correct behavior. It exposed a separate category-change lifecycle issue, documented in §11. Do not use modified old test announcements as unambiguous end-to-end fixtures.

### 9.4 Calibration not reloaded

As described in §6, the manifest entry was written correctly but the live process retained the old resolved configuration. Fresh process import yielded both thresholds and matching namespaces. An ordinary CNN restart fixed the active release metadata. No Rails changes were necessary.

### 9.5 Confirmed end-to-end test and asynchronous delivery

A clean test created two new Motorcycle announcements using the same real sportbike photograph.

| Recorded case | Evidence |
|---|---|
| Thing #3329 | Published, approved, visual-safe; one active Motorcycle embedding |
| Thing #3330 | Published, approved, visual-safe; one active Motorcycle embedding |
| Same image similarity | 1.0, above calibrated threshold |
| Different-image candidates (#3290, #3328) | 0.3036, below threshold |
| Earlier duplicate image pair (#3328 / #3290) | 1.0 |
| Active Motorcycle signatures after test | 4 |
| Notification creation | Message #476 created for the intended test user |
| Notification delivery | Operator confirmed approximately one minute later |

Relevant log evidence:

```text
[VIRS] Thing #3330 | Visual strategy: motorcycle
[VIRS] indexing_completed ... status=created
[THING MATCH] 3330 -> 3329 | similarity=1.0
[NotificationService] Message #476 created ...
[THING MATCH] 3330 -> 3290 | similarity=0.3036
[THING MATCH] 3330 -> 3328 | similarity=0.3036
```

An additional image in #3330 (`_DSC5644.jpg`) was denied by image-level moderation and its indexing result was `denied`; the allowed image was still indexed and matched correctly. Do not disable image safety gates to improve coverage.

Logs also showed `Virs::Errors::CapacityExceededError` followed by retries after 5 and 10 seconds. The queued work eventually produced legitimate created/denied outcomes. The operator reported delayed but successful notification delivery via Sidekiq. This is consistent with queue wait and retries; exact queue latency attribution was not instrumented. Preserve the existing single-inference admission and bounded retries unless measurements justify a different resource policy. Keep monitoring queue depth, retries, exhausted retries, and message-delivery latency; do not casually increase concurrency on a CPU-bound deployment.

The duplicate-image test proves routing, persistence, search, threshold policy and notification integration. It does not prove that *different* photos of the same motorcycle always match. The operator subsequently reported that Motorcycle matching under different angles appeared good in manual use, a useful qualitative signal, not a measured cross-angle recall result.

## 10. Regression tests and routine verification

Python (operator verified):

```bash
cd ~/Moderator-CNN
./venv/bin/python -m pytest test/items -q
```

Result: **157 passed, 2 warnings in 2.62s**. Warnings concern anyio/pytest alias removal and Starlette httpx test client deprecation, not a VIRS test failure. Earlier Bicycle-only count was 154. Do not infer the result of unrelated CNN suites.

Rails (operator verified selected VIRS specs):

```bash
cd ~/app_search
bundle exec rspec spec/services/virs spec/models/virs* spec/jobs/virs
```

Result: **208 examples, 0 failures**; seed 46602 in the supplied report; execution time 0.61652s, load time 5.21s. Earlier VIRS report was 207 examples. Local Rails runners emitted an association constant reinitialization warning and `unknown OID ... location`; these did not block the observed operations. They should be investigated separately rather than conflated with Motorcycle inference failures.

Read-only live feature-space check from Rails:

```bash
cd ~/app_search
RAILS_ENV=development bundle exec rails runner '
%w[bicycle motorcycle].each do |category|
  puts category
  pp Virs::Client.new.feature_space(category: category)
end
'
```

Read-only category consistency audit:

```bash
RAILS_ENV=development bundle exec rails runner '
ActiveRecord::Base.logger = nil
pp VirsSignature.joins(thing: :phone)
  .group("virs_signatures.category", "phones.title").count
'
```

To inspect usable vectors, scope by *both* active namespace and category and the existing eligibility policy. A raw `VirsSignature.count` includes historical/ineligible rows. Example diagnostic (read-only):

```bash
RAILS_ENV=development bundle exec rails runner '
space = Virs::Client.new.feature_space(category: "motorcycle")
scope = Virs::RetrievalEligibility.scope(
  authorized_things: Thing.all,
  category: "motorcycle",
  namespace: space.fetch("namespace")
)
puts "Threshold: #{space.fetch("match_min_similarity").inspect}"
puts "Active signatures: #{scope.count}"
'
```

`Thing.all` here is an administrative development diagnostic context, not a recommendation to bypass authorization in user-facing search. Normal retrieval must retain the caller-authorized scope.

Common troubleshooting order:

1. Correct category in `Thing.phone.title` and `CategoryMapper`.
2. Record eligibility and image-level approval.
3. CNN live metadata and loaded configuration.
4. Detector status and real image bytes sent from ActiveStorage.
5. Feature extraction and compatible signature creation.
6. Scope eligibility, namespace and candidate cosine scores.
7. Numerical threshold presence and admission.
8. Notification policy and duplicate suppression.
9. Sidekiq scheduling/queue wait and message delivery, rather than assuming delivery is instantaneous.

Use the existing application log:

```bash
tail -f log/development.log | grep --line-buffered -E '\[VIRS\]|\[THING MATCH\]|NotificationService'
```

Do not drop safeguards, create a second notification system or lower thresholds as a generic reaction to a missing message.

## 11. Known open issues and improvement priorities

### P0 — Category-change signature lifecycle (identified, not fixed)

The current `RetrievalEligibility` code in the reviewed snapshot checks the stored signature category/namespace, authorized and safe record, active image approval and attachment ownership. It did not also check that the record's **current selected category** maps to the signature category. This was less visible in Bicycle-only operation but matters after category-based routing.

If an announcement changes category while retaining an attachment, the old vector may remain eligible in the old category's namespace, depending on its other admission conditions. A new-category `not_detected` response correctly creates no new vector; it does not necessarily invalidate the old vector. Historical group audit included two Bicycle signature rows whose announcement categories were `motorcycles` and `phones`, respectively. Their current active eligibility was not conclusively measured in the final session. No historical signatures were deleted.

Recommended targeted fix before final production rollout:

- Ensure retrieval scope intersects the signature category with the current canonical category of the announcement (using the existing taxonomy map, not a new per-category hardcoded table).
- Verify that changing classification initiates the existing indexing workflow for the new category; if it does not, address this with the smallest existing lifecycle hook change.
- Preserve source attachment and namespace isolation. Do not relabel or directly overwrite vectors across distinct feature spaces.
- Retain historical provenance if desired, but ensure stale-category signatures cannot produce matches. Do not purge unrelated signatures blindly.
- Add regression cases for Bicycle → Motorcycle with the same blob, unsupported category, safe valid new category and a failed new-category inference; verify normal attachments and live category-specific search remain functional.

New attachment ownership is already validated in retrieval and signature persistence. A category change is not the same as replacing the attachment. Cosmetic text edits should not generate a needless new embedding.

### P1 — Improve Motorcycle dataset and calibration

- Retain Objectron where permitted and useful for multiple views. Collect additional real images of actual sports, naked, adventure, touring, cruiser and enduro bikes, while retaining scooters as a valid supported subdomain. A suggested first extension was roughly 160 additional real objects, with 2–3 or more genuinely different views per identity; this is a planning estimate, not a target proven by the data. Use known source groups and appropriate data-source permissions; verify dataset usage rights before any external distribution or production use.
- Prefer independent photos over identical duplicates. In validation/test, maintain independent physical-object IDs, avoid near-duplicate frames inflating metrics, and explicitly evaluate hard negatives of the same model/color and difficult angles.
- Re-evaluate the high extraction reject rate on a broader dataset. Investigate not-detected and ambiguity separately. Semantic category and pipeline admission are different failure modes; do not tune the identity threshold to fix detection.
- Consider a specialized Motorcycle detector only if representative real-world detection metrics show the general COCO model is a bottleneck. A single correct sportbike detection does not prove general detector recall.
- Report domain-separated metrics (Objectron vs real listings), same physical object across angle bins, retrieval Rank-1/Rank-5/mAP, false acceptance/rejection at the chosen threshold, and end-to-end detection/recognition coverage including rejected images.
- Reduce FRR at an explicitly acceptable false-match risk. A new calibrated threshold must be validated for the new feature namespace.

### P2 — Operational robustness and future categories

- Monitor Sidekiq queue backlog, latency, retries and final failure rate. The user accepted the observed local asynchronous delay, but production SLOs and load tests are not established.
- Confirm shared lazy initialization failure behavior. A broken registered Motorcycle artifact may prevent initialization of the shared runtime if both projections are loaded together. Verify artifacts before deployment and test appropriate isolation; do not assume independent namespaces imply independent failure domains.
- Extend to cars, bags/backpacks and other categories only once appropriate data, detector class mappings, ReID metrics and policy are defined. Objectron's availability and suitability vary by category; verify actual coverage before assuming the dataset contains phones, cameras or laptops. Non-vehicle strategies may reuse common components without pretending all objects use the exact same vehicle pipeline.
- VIN, plates, serial numbers, and OCR/redaction are future signal/processing extensions. They are not implemented by this Motorcycle session and must preserve privacy and existing authorization policies.

## 12. Future retraining and release runbook

1. Add curated real-object data using identity-based group directories. Deduplicate and validate source provenance, image quality and angle variation.
2. Recover or maintain the reusable training command in `Moderator-CNN`; freeze identity-disjoint validation and test splits. Extract descriptors under the intended detector/backbone/preprocessing configuration.
3. Train a candidate projection without modifying active artifacts. Compare against the active release on the same held-out split and relevant real-domain data.
4. Calibrate on validation, evaluate on test, and record thresholds and tradeoffs. Archive the candidate report/checkpoint in the run directory.
5. Validate artifact shape, checkpoint metadata, and hash. Promote the candidate to the existing category's serving artifact slot with a matching manifest checksum; coordinate weight and manifest updates to avoid inconsistent startup. Preserve a safe rollback artifact outside active serving configuration. The category name/API contract should not need changes.
6. Resolve the new computed namespace in CNN. Install calibration explicitly bound to that namespace; if unknown/unapproved leave the threshold null. Preserve all unrelated category entries such as Bicycle.
7. Restart CNN to load new configuration and artifacts. Check `/meta` and real inference; run VIRS tests and smoke-test both categories. Verify unrelated Bicycle namespace and baseline behavior are still unchanged when its own effective configuration has not changed.
8. If the namespace changed, rebuild eligible signatures for that category using the existing reindex routine. Old vectors must be excluded from current comparisons. Do not assume restart alone will recalculate stored embeddings.
9. Verify Rails client reads the active space, actual images are accepted, positive/negative retrieval is sound, notifications follow intended policy and workers are processing the queue. If only weights/calibration changed, no Rails source edits are required.
10. Deploy through existing authorized mechanisms only after category lifecycle and operational release gates are addressed. Record production commit/artifact IDs, metadata, logs, rollback path and deployment date. This session provides no evidence of a completed Motorcycle production rollout; do not mark it deployed without confirmation.

## 13. Continuity instructions for the next engineering session

- Read this state alongside the latest Bicycle state and current code snapshot. If they disagree, identify the exact change and favor verified current code/runtime evidence.
- Current priority: finish category lifecycle correctness and retain the working multi-category architecture; improve Motorcycle quality by data rather than restarting integration from scratch.
- Do not recreate the old Rails constants for `MODEL_ID`, `CHECKPOINT_SHA256`, `FEATURE_NAMESPACES`, `BICYCLE_REID_V1` or per-model calibration ENV variables. They were deliberately removed from the earlier architecture.
- Do not interpret a name containing `_v1` as a mandate to change every file or create another active branch when weights are retrained. The dynamic namespace represents compatibility.
- Preserve all current moderation/authorization safeguards, separate model namespaces, stable API contract, existing queue and shared model loading.
- Record evidence separately from proposals. Do not present qualitative manual results as a controlled benchmark, empirical FAR as a universal guarantee, or successful local tests as a production deployment.
- Keep state files chronological and specific to subsystem milestones. Update this document when Motorcycle weights, calibration, integration behavior or known lifecycle limitations actually change. It supplements Git history and snapshots; it does not replace them.

---

**End of state — 2026-12-22.** Local Motorcycle integration and asynchronous notification delivery verified. No new code, weights or live process changes were made by the act of creating this document.
