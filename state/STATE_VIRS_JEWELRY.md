# FindWay VIRS — Jewelry Integration State

**Date:** 2026-12-23
**Status:** Integrated (local development environment: `~/Moderator-CNN` + `~/app_search`)
**Category:** `jewelry` (full-frame, shared DINOv2 backbone, no detector)

---

## 1. Summary

The `jewelry` retrieval contour has been integrated into both the Python VIRS service (`Moderator-CNN`) and the Ruby on Rails backend (`app_search`), following the same full-frame architecture used for `bag`. All existing feature spaces (`bicycle`, `motorcycle`, `bag`) remain unchanged.

---

## 2. Python Service (`~/Moderator-CNN`)

### Model & Manifest
* **Model ID:** `findway_jewelry_reid_v1`
* **Version:** `1.0.0`
* **Architecture:** `linear_projection` (`384 -> 128`, `49,152` trainable parameters)
* **Backbone:** `items_dinov2_vits14` (frozen, shared)
* **Detector:** `null` (`fullframe` extraction)
* **Source checkpoint:** `runs/items/jewelry_reid_20261223_150328/jewelry_reid_projection.pt` (`best_epoch: 55`, weight shape `(128, 384)`, finite)
* **Deployed weights:** `models/items/embedding/jewelry_reid_projection_v1.pt`
* **Manifest:** `models/items/manifest.json`
  * Model status: `ready`
  * Declared dimensions: `384` (native: `128`)
  * Namespace: `virs.jewelry.global.v1.4e70dad45812b2c55347bfa22357c030b6e22ec4aa1a7ef266708b18b919c7f3`
  * Match threshold (`match_min_similarity`): `0.564`

### Modified Files
* `app/items/config.py` — added `JewelryConfig`, `jewelry` field on `VIRSConfig`, `JEWELRY_CONFIG`, and registration in `CATEGORY_CONFIGS`.
* `app/items/extractors/embedding.py` — extended projection loader checks to accept both `findway_bag_reid_v1` and `findway_jewelry_reid_v1`.
* `app/items/schemas.py` — added `ItemCategory.JEWELRY = "jewelry"` and updated full-frame category guard.
* `app/items/pipeline.py` — added `jewelry_config` parameter and unified full-frame strategy registration loop for `BAG` and `JEWELRY`.
* `models/items/manifest.json` — registered `findway_jewelry_reid_v1` and `calibration.jewelry`.

### Runtime Verification (`GET http://127.0.0.1:8001/api/v1/items/meta`)
* `supported_categories`: `["bicycle", "motorcycle", "bag", "jewelry"]`
* `embedding_dimensions`: `384`
* `offline_mode`: `true`
* `feature_spaces`:
  * `bicycle`: `virs.bicycle.global.v3.66eaf3503d88d0f0bbe06bb06876a5b51c6ac17a5d55028e1ed2b6bffa025f04` | threshold: `0.571861` (unchanged)
  * `motorcycle`: `virs.motorcycle.global.v1.2713f8a8de2d207babe3c10cac942359abdc61c1d6c9169950e39ad1cbdc3137` | threshold: `0.690417` (unchanged)
  * `bag`: `virs.bag.global.v1.8382b67cb0411d185d64cfa11fba6348e0cb14508400a40a4a1fbf34050ddb75` | threshold: `0.5` (unchanged)
  * `jewelry`: `virs.jewelry.global.v1.4e70dad45812b2c55347bfa22357c030b6e22ec4aa1a7ef266708b18b919c7f3` | threshold: `0.564` (registered)

---

## 3. Rails Backend (`~/app_search`)

### Modified Files
* `app/services/virs/configuration.rb` — added `jewelry` to `SUPPORTED_CATEGORIES` and updated `detection_required?` to exempt both `bag` and `jewelry`.
* `app/services/virs/category_mapper.rb` — added `'jewelry' => 'jewelry'` routing (matches existing `[6, "jewelry"]` record in `phones`).

### Database Migration & Schema
* **Applied migration:** `db/migrate/20261223160000_allow_virs_jewelry_full_frame_signatures.rb`
  * Replaced `virs_complete_detection_evidence` check constraint from `category = 'bag'` to `category IN ('bag', 'jewelry')` for full-frame rows (`detector_model_id`, `detector_model_version`, `detection_confidence`, `bounding_box` all `NULL`).
* **Preserved migration:** `20261223001706_allow_virs_full_frame_signatures.rb` was left untouched due to `40` existing full-frame `bag` rows in `virs_signatures` (rollback would raise `ActiveRecord::IrreversibleMigration`).
* **Existing full-frame index:** `idx_virs_full_frame_identity` already supports `jewelry` without schema changes.

---

## 4. Experiment & Baseline Metrics (`uCO3D` Pilot)

* **Dataset:** `datasets/items/jewelry/uco3d_pilot` (`1,600` images, `8` images per identity, `0/1600` extraction failures, `SEED = 42`, identity-level stratified split).
* **Subcategories:** `anklet`, `bracelet`, `choker`, `earring`, `jewelry`, `necklace`, `ring`, `wedding_ring`.

| Metric | DINOv2 Baseline (Val) | DINOv2 Baseline (Test) |
| :--- | :---: | :---: |
| Rank-1 | `97.92%` | `95.94%` |
| Rank-5 | `100.00%` | `99.37%` |
| mAP | `91.01%` | `88.94%` |
| Positive mean | `0.7668` | `0.7400` |
| Negative mean | `0.3128` | `0.2785` |

* **Jewelry ReID v1 (`findway_jewelry_reid_v1`):** trained with supervised contrastive loss (`EPOCHS = 100`, `LR = 0.001`, `WD = 0.0001`, `TEMPERATURE = 0.10`), checkpoint selected at `best_epoch = 55` by validation mAP.

---

## 5. Pending / Next Steps

1. **Smoke test:** run one live `POST /api/v1/items/analyze` with `category=jewelry` to verify returned `namespace`, `384`-dim normalized embedding, and end-to-end Rails persistence into `virs_signatures`.
2. **Domain adaptation:** adapt and evaluate `Multidomain Jewelry ReID` on the 50-object OLX set.
3. **Record v1 metrics:** append final numbers from `runs/items/jewelry_reid_20261223_150328/metrics.json` to the baseline comparison table.
