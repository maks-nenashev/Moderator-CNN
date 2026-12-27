"""
FindWay — Offline LoFTR numerical regression.

Deterministic subset of archived HAF pair scores.
Validates the shared production matcher against research results.
"""

import csv
import time
from pathlib import Path

import numpy as np
import torch

from PIL import Image

from app.services.horse_biometrics_service import (
    HorseBiometricsService,
)


# ============================================================
# CONFIGURATION
# ============================================================

HAF_ROOT = (
    Path.home()
    / "Downloads/equine_datasets/haf2024/evaluation_v1"
)

REFERENCE_PATH = Path(
    "runs/haf2024/loftr_v1/pair_scores.csv"
)


def blocked_download(*args, **kwargs):

    raise RuntimeError(
        "Remote checkpoint downloads are forbidden"
    )


# ============================================================
# DETERMINISTIC CONTROL PAIR SELECTION
# ============================================================

def select_control_pairs(rows):

    selected = []

    for label in (1, 0):

        subset = [
            row for row in rows
            if int(row["label"]) == label
        ]

        low = sorted(
            subset,
            key=lambda row: int(row["inliers_count"]),
        )

        near_threshold = sorted(
            subset,
            key=lambda row: abs(
                int(row["inliers_count"]) - 14
            ),
        )

        high = sorted(
            subset,
            key=lambda row: int(row["inliers_count"]),
            reverse=True,
        )

        seen = set()

        for group in (low, near_threshold, high):

            added = 0

            for row in group:

                key = (
                    row["query_path"],
                    row["gallery_path"],
                )

                if key in seen:
                    continue

                selected.append(row)
                seen.add(key)

                added += 1

                if added == 2:
                    break

    return selected


# ============================================================
# MAIN VALIDATION
# ============================================================

def main():

    torch.set_num_threads(8)

    torch.hub.download_url_to_file = blocked_download
    torch.hub.load_state_dict_from_url = blocked_download

    assert HAF_ROOT.is_dir(), HAF_ROOT

    with REFERENCE_PATH.open() as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1936

    pairs = select_control_pairs(rows)

    assert len(pairs) == 12

    service = HorseBiometricsService(
        match_threshold=15,
    )

    assert service.device == "cpu"

    passed = 0
    deviations = []
    latencies = []

    # ========================================================
    # PAIR REGRESSION
    # ========================================================

    for index, row in enumerate(pairs, start=1):

        query_path = HAF_ROOT / row["query_path"]
        gallery_path = HAF_ROOT / row["gallery_path"]

        with Image.open(query_path) as query:
            crop_a = query.convert("RGB")

        with Image.open(gallery_path) as gallery:
            crop_b = gallery.convert("RGB")

        expected = int(row["inliers_count"])

        started = time.perf_counter()

        result = service.compare_crops(
            crop_a,
            crop_b,
        )

        elapsed_ms = (
            time.perf_counter() - started
        ) * 1000

        actual = result["inliers_count"]
        deviation = abs(actual - expected)

        deviations.append(deviation)
        latencies.append(elapsed_ms)

        if deviation == 0:
            passed += 1

        pair_type = (
            "GENUINE"
            if int(row["label"]) == 1
            else "IMPOSTOR"
        )

        print(
            f"[{index:02d}/12] "
            f"{pair_type:8s} | "
            f"expected={expected:3d} | "
            f"actual={actual:3d} | "
            f"delta={deviation:3d} | "
            f"latency={elapsed_ms:.2f} ms"
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("EQUINE LOFTR RUNTIME REGRESSION")
    print("=" * 65)

    print(f"Exact matches: {passed}/{len(pairs)}")
    print(f"Maximum inlier deviation: {max(deviations)}")

    print(
        f"Mean latency: {np.mean(latencies):.2f} ms"
    )

    print(
        f"P95 latency: "
        f"{np.percentile(latencies, 95):.2f} ms"
    )

    assert passed == len(pairs), (
        "Geometric regression mismatch"
    )

    print("OFFLINE LOFTR REGRESSION: PASS")


if __name__ == "__main__":
    main()
