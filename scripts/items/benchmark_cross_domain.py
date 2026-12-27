"""FindWay VIRS — EXP-006.

Cross-domain workload benchmark over real TCP transport.
Measures latency, response stability, memory consumption
and VIRS admission control.
"""

import argparse
import hashlib
import json
import math
import platform
import statistics
import time

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Barrier

import requests


# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = "http://127.0.0.1:8001"
IMAGE_PATH = Path("datasets/items/bicycle/sample.jpg")

ITERATIONS = 30
BURST_ROUNDS = 5
BURST_SIZE = 4
TIMEOUT = 30
VECTOR_TOLERANCE = 1e-4

CNN = "content_safety"
VIRS = "virs"

PAYLOAD = IMAGE_PATH.read_bytes()
IMAGE_SHA256 = hashlib.sha256(PAYLOAD).hexdigest()


# ============================================================
# RESOURCE MONITORING
# ============================================================

def memory_snapshot(pid):
    fields = {}

    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:", "Threads:")):
            key, value = line.split(":", 1)
            fields[key] = int(value.split()[0])

    return {
        "rss_mib": fields["VmRSS"] / 1024,
        "peak_rss_mib": fields["VmHWM"] / 1024,
        "threads": fields["Threads"],
    }


# ============================================================
# RESPONSE VALIDATION
# ============================================================

def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_response(domain, data):
    if domain == CNN:
        require(data["verdict"] in ("safe", "explicit"),
                "Invalid moderation verdict")
        require(data["status"] in (
            "allowed", "blocked", "manual_review"
        ), "Invalid moderation status")
        require(0 <= data["confidence"] <= 100,
                "Invalid moderation confidence")

        vector = data["embedding"]
        dimensions = 512

        signature = {
            "verdict": data["verdict"],
            "status": data["status"],
        }

    else:
        require(data["status"] == "processed",
                "VIRS analysis not processed")
        require(data["category"] == "bicycle",
                "Invalid VIRS category")
        require(data["image"]["sha256"] == IMAGE_SHA256,
                "Image checksum mismatch")
        require(len(data["features"]) == 1,
                "Unexpected feature count")

        feature = data["features"][0]

        require(feature["namespace"] == "virs.bicycle.global.v1",
                "Invalid feature namespace")

        vector = feature["embedding"]
        dimensions = 384

        require(feature["dimensions"] == dimensions,
                "Invalid declared dimensions")
        require(abs(math.sqrt(sum(x * x for x in vector)) - 1) < 0.001,
                "Embedding is not normalized")

        signature = {
            key: feature[key]
            for key in (
                "namespace",
                "model_id",
                "model_version",
                "checkpoint_sha256",
                "preprocessing_version",
            )
        }

    require(len(vector) == dimensions,
            "Unexpected embedding dimensions")
    require(all(math.isfinite(x) for x in vector),
            "Non-finite embedding")

    return signature, vector


# ============================================================
# HTTP CLIENT
# ============================================================

def measure(domain, reference=None, barrier=None):
    if barrier is not None:
        barrier.wait(timeout=10)

    started = time.perf_counter()

    result = {
        "domain": domain,
        "outcome": "error",
        "http_status": None,
    }

    try:
        if domain == CNN:
            response = requests.post(
                f"{BASE_URL}/moderate",
                files={
                    "file": ("sample.jpg", PAYLOAD, "image/jpeg")
                },
                timeout=TIMEOUT,
            )
        else:
            response = requests.post(
                f"{BASE_URL}/api/v1/items/analyze",
                data={"category": "bicycle"},
                files={
                    "image": ("sample.jpg", PAYLOAD, "image/jpeg")
                },
                timeout=TIMEOUT,
            )

        result["latency_ms"] = (
            time.perf_counter() - started
        ) * 1000

        result["http_status"] = response.status_code
        data = response.json()

        # Expected VIRS admission rejection.
        if domain == VIRS and response.status_code == 503:
            detail = data.get("detail", data.get("code"))

            if isinstance(detail, dict):
                detail = detail.get("code")

            if (
                detail == "virs_capacity_exceeded"
                and response.headers.get("Retry-After") == "1"
            ):
                result["outcome"] = "capacity_rejected"
                return result, None

        require(response.status_code == 200,
                f"Unexpected HTTP {response.status_code}")

        signature, vector = validate_response(domain, data)

        if reference is not None:
            reference_signature, reference_vector = reference

            require(signature == reference_signature,
                    "Response signature changed")

            difference = max(
                abs(a - b)
                for a, b in zip(vector, reference_vector)
            )

            result["maximum_vector_difference"] = difference

            require(difference <= VECTOR_TOLERANCE,
                    "Embedding stability check failed")

        result["outcome"] = "ok"

        return result, (signature, vector)

    except Exception as exc:
        result.setdefault(
            "latency_ms",
            (time.perf_counter() - started) * 1000,
        )
        result["error"] = str(exc)
        return result, None


# ============================================================
# STATISTICS
# ============================================================

def percentile(values, probability):
    ordered = sorted(values)

    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)

    return (
        ordered[lower]
        + (ordered[upper] - ordered[lower])
        * (position - lower)
    )


def latency_statistics(values):
    if not values:
        return None

    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "sample_stdev": (
            statistics.stdev(values) if len(values) > 1 else None
        ),
    }


def summarize(rows):
    accepted = [
        row["latency_ms"]
        for row in rows
        if row["outcome"] == "ok"
    ]

    rejected = [
        row["latency_ms"]
        for row in rows
        if row["outcome"] == "capacity_rejected"
    ]

    return {
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
        "http_statuses": dict(
            Counter(str(row["http_status"]) for row in rows)
        ),
        "accepted_latency_ms": latency_statistics(accepted),
        "rejected_latency_ms": latency_statistics(rejected),
        "maximum_vector_difference": max(
            (row.get("maximum_vector_difference", 0) for row in rows),
            default=0,
        ),
    }


# ============================================================
# CONCURRENT WORKLOAD
# ============================================================

def simultaneous(pool, domains, references):
    barrier = Barrier(len(domains))

    futures = [
        pool.submit(measure, domain, references[domain], barrier)
        for domain in domains
    ]

    return [future.result()[0] for future in futures]


def print_result(label, result):
    print(
        f"{label:<24} "
        f"HTTP={str(result['http_status']):<4} "
        f"{result['latency_ms']:>9.2f} ms  "
        f"{result['outcome']}"
    )


# ============================================================
# EXPERIMENT
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=int, required=True)
    args = parser.parse_args()

    print("=" * 72)
    print("FindWay VIRS — EXP-006 CROSS-DOMAIN BENCHMARK")
    print("=" * 72)

    memory = {"initial": memory_snapshot(args.pid)}
    references = {}

    # Warm baseline references.
    for domain in (CNN, VIRS):
        result, reference = measure(domain)
        print_result(f"Warm-up {domain}", result)
        require(reference is not None, f"{domain} baseline failed")
        references[domain] = reference

    memory["after_warmup"] = memory_snapshot(args.pid)

    phases = {}

    # A and B: independent sequential workloads.
    for domain in (CNN, VIRS):
        print(f"\n--- SEQUENTIAL: {domain.upper()} ---")

        rows = []

        for i in range(ITERATIONS):
            result, _ = measure(domain, references[domain])
            rows.append(result)
            print_result(f"{domain} {i + 1:02d}", result)

        phases[f"{domain}_only"] = rows
        memory[f"after_{domain}"] = memory_snapshot(args.pid)

    # C: concurrent cross-domain requests.
    print("\n--- MIXED: CONTENT SAFETY + VIRS ---")

    with ThreadPoolExecutor(max_workers=BURST_SIZE) as pool:
        mixed = []

        for i in range(ITERATIONS):
            rows = simultaneous(pool, (CNN, VIRS), references)
            mixed.extend(rows)

            for row in rows:
                print_result(f"Mixed {i + 1:02d} {row['domain']}", row)

        phases["mixed_content_safety"] = [
            row for row in mixed if row["domain"] == CNN
        ]

        phases["mixed_virs"] = [
            row for row in mixed if row["domain"] == VIRS
        ]

        memory["after_mixed"] = memory_snapshot(args.pid)

        # D: VIRS admission-control stress test.
        print("\n--- VIRS ADMISSION CONTROL ---")

        bursts = []

        for i in range(BURST_ROUNDS):
            rows = simultaneous(
                pool,
                (VIRS,) * BURST_SIZE,
                references,
            )

            for row in rows:
                row["burst_round"] = i + 1
                print_result(f"Burst {i + 1:02d}", row)

            bursts.extend(rows)

        phases["virs_burst"] = bursts

    memory["after_burst"] = memory_snapshot(args.pid)

    # Confirm that both domains remain operational.
    print("\n--- POST-LOAD RECOVERY ---")

    recovery = []

    for domain in (CNN, VIRS):
        result, _ = measure(domain, references[domain])
        recovery.append(result)
        print_result(f"Recovery {domain}", result)

    phases["recovery"] = recovery
    memory["final"] = memory_snapshot(args.pid)

    summary = {
        name: summarize(rows)
        for name, rows in phases.items()
    }

    overhead = {}

    for domain in (CNN, VIRS):
        solo = summary[f"{domain}_only"]["accepted_latency_ms"]
        mixed = summary[f"mixed_{domain}"]["accepted_latency_ms"]

        if solo and mixed:
            overhead[domain] = {
                "mean_overhead_percent": (
                    mixed["mean"] / solo["mean"] - 1
                ) * 100,
                "p95_overhead_percent": (
                    mixed["p95"] / solo["p95"] - 1
                ) * 100,
            }

    regular_ok = all(
        row["outcome"] == "ok"
        for name, rows in phases.items()
        if name != "virs_burst"
        for row in rows
    )

    burst_ok = all(
        row["outcome"] in ("ok", "capacity_rejected")
        for row in bursts
    )

    burst_progress = all(
        any(
            row["burst_round"] == i + 1
            and row["outcome"] == "ok"
            for row in bursts
        )
        for i in range(BURST_ROUNDS)
    )

    rejection_observed = any(
        row["outcome"] == "capacity_rejected"
        for row in bursts
    )

    if not (regular_ok and burst_ok and burst_progress):
        status = "failed"
    elif not rejection_observed:
        status = "inconclusive"
    else:
        status = "passed"

    report = {
        "experiment_id": "EXP-006",
        "experiment": "Cross-domain workload and admission control",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "server_pid": args.pid,
            "transport": "real_local_tcp",
        },
        "input_sha256": IMAGE_SHA256,
        "iterations": ITERATIONS,
        "burst_rounds": BURST_ROUNDS,
        "burst_size": BURST_SIZE,
        "vector_tolerance": VECTOR_TOLERANCE,
        "summary": summary,
        "cross_domain_overhead": overhead,
        "memory_mib": memory,
        "checks": {
            "regular_requests_successful": regular_ok,
            "burst_responses_valid": burst_ok,
            "every_burst_made_progress": burst_progress,
            "admission_rejection_observed": rejection_observed,
        },
        "limitations": [
            "Single reference image",
            "Single host and server process",
            "Client-side concurrency does not prove overlapping inference",
            "Process peak RSS includes pre-experiment allocations",
            "No identity accuracy assessment",
            "No animal biometrics workload",
        ],
        "observations": phases,
        "status": status,
    }

    output = Path("docs/virs/experiments/EXP-006.json")

    # Preserve earlier experiment results.
    if output.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = output.with_name(f"EXP-006-{stamp}.json")

    output.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("EXPERIMENT SUMMARY")
    print("=" * 72)

    print(json.dumps({
        "summary": summary,
        "cross_domain_overhead": overhead,
        "memory_mib": memory,
        "checks": report["checks"],
        "status": status,
    }, indent=2))

    print(f"\nResearch report: {output}")
    print(f"[{status.upper()}] EXP-006 completed")

    if status != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
