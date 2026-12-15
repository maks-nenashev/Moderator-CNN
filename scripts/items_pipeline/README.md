# Deterministic Visual Data Governance — Reproducibility Guide

Official experimental harness for the manuscript:
> *Deterministic Visual Data Governance for Privacy-Preserving Multi-Modal Search: Asymmetric Risk Calibration and Pre-Indexing PII Sanitization*

## Artifact Provenance
- **Sentinel Checkpoint:** `models/items/items_detector.pt` (`21.44 MiB` / `22.49 MB`)
- **Full SHA-256:** `80d0a2b41dcc15e7b8464e904e934cf97b1dd0c18a1ecee9d85c542317f9545a`
- **Policy Configuration:** `models/items/policy_thresholds.json`
- **Union-Area Circuit Breaker:** `MAX_PII_AREA_RATIO = 0.25`

## Reproduction Execution Order
Run all scripts from the repository root (`~/Moderator-CNN`) using the project virtual environment:

1. **Dataset Preparation & SHA-256 Partition Manifest:**
   `python scripts/items_pipeline/2_prepare_dataset.py`
2. **Validation-Constrained Calibration & Hard-Negative Audit (Table 4):**
   `python scripts/items_pipeline/3_audit_and_calibrate.py`
3. **Pre-Indexing Sanitization & Extractor Invariance Benchmark (Table 6):**
   `python scripts/items_pipeline/4_cross_layer_pii_audit.py`
4. **Multi-Domain Ecosystem Footprint & File-Input Latency (Table 1):**
   `python scripts/items_pipeline/5_extract_ecosystem_summary.py`
5. **Union-Mask Area-Guard Pareto Sweep (Table 7):**
   `python scripts/items_pipeline/6_ocr_and_area_guard_audit.py`
6. **5-Fold OOF Threshold CV, External Hold-Out (`n=300`), & Repeated RAM Latency (Table 5):**
   `python scripts/items_pipeline/7_independent_holdout_and_stats.py`
7. **Validation Split (`n=695`) Sweep & Artifact Checksum Verification:**
   `python scripts/items_pipeline/8_final_fact_audit.py`
8. **Continuous End-to-End Fast-Path Trace (`n=132`) & Hold-Out Deduplication Audit (Table 3):**
   `python scripts/items_pipeline/9_e2e_trace_and_dedup_audit.py`
