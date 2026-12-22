# FindWay VIRS v1.0

## Research and Engineering Log

Working manuscript title:

Category-Aware Multi-Stage Visual Instance Retrieval
in Distributed Search Systems:
Architecture, Evaluation and Resource Efficiency

## 1. Research objective

Develop a modular, category-aware visual instance
retrieval architecture for distributed search systems.

The architecture separates:

- Object detection
- Region-of-interest extraction
- Global visual representation
- Local geometric verification
- Vector retrieval
- Metadata filtering
- Deterministic decision policy

Machine learning outputs constitute evidence rather
than autonomous identity decisions.

## 2. Architectural decisions

### ADR-001: Independent feature domains

Animal biometrics and physical object retrieval
maintain separate feature namespaces.

Embeddings must not be mixed solely because their
dimensionality or backbone architecture is identical.

### ADR-002: Independent model lifecycle

VIRS maintains an independent model registry,
checkpoint manifest and versioned feature contract.

Existing animal biometrics remain unchanged.

### ADR-003: Offline model initialization

VIRS loads architecture source and checkpoints
from local artifacts.

Checkpoint integrity is verified using SHA256.

Network isolation remains a deployment-level
requirement.

### ADR-004: CPU-first implementation

Initial runtime configuration:

- DINOv2 ViT-S/14
- YOLOv8n
- 384-dimensional global descriptors
- SIFT local descriptors
- Mutual nearest-neighbor matching
- RANSAC homography estimation
- One concurrent VIRS inference request

### ADR-005: Stable API interface

Existing local CNN API port: 8001.

VIRS is exposed through an independent FastAPI router.

Docker and production deployment are outside
the current experimental integration stage.

### ADR-006: Decision separation

Python returns visual and geometric evidence.

Rails is responsible for retrieval orchestration,
persistence and the final decision policy.

Identity thresholds remain undefined until calibration.

## 3. Model provenance

DINOv2 architecture: ViT-S/14

Checkpoint type: Original pretrained

Checkpoint SHA256:

b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9

Three local checkpoint files were verified
to have identical SHA256 hashes.

Three local DINOv2 source trees contained
157 identical Python files each.

No differences were detected.

Horse DINOv2 is not a separately fine-tuned
checkpoint in the audited loading configuration.

## 4. Preprocessing differences

Horse:

- Direct resize to 224 x 224
- ImageNet normalization
- L2-normalized 384D output

VIRS:

- Aspect-ratio-preserving resize
- ImageNet mean padding
- 224 x 224 input
- ImageNet normalization
- L2-normalized 384D output

The impact of aspect ratio preservation on retrieval
quality remains an experimental hypothesis.

## 5. Runtime compatibility experiment

Date: 2026-12-20

Hardware:

AMD Ryzen 7 PRO 4750U

CPU execution with four PyTorch intra-op threads
and one inter-op thread.

### Observed results

Initial process RSS: 216.00 MiB

Horse registry model RSS: 325.24 MiB

Combined DINOv2 model RSS: 405.43 MiB

Incremental VIRS RSS: 80.19 MiB

Common parameter tensors: 175

Shared parameter storage: 0

Different parameter values: 0

Horse inference before VIRS: 77.24 ms

VIRS inference: 75.01 ms

Horse inference after VIRS: 75.95 ms

VIRS repeated inference: 77.31 ms

Horse output maximum absolute difference: 0.0

### Interpretation

The tested model instances were independent.

Sequential inference remained stable after loading
the second model.

This experiment used the existing ModelRegistry
and the independent VIRSModelRegistry.

It did not reproduce the complete HorseVectorService
or full CNN application runtime.

RSS observations are not peak-memory measurements.

No statistical latency equivalence claim is made.

## 6. Software verification

Python core and pipeline tests: 69 passed

Python HTTP contract tests: 24 passed

Rails configuration and contract tests: 65 passed

Total confirmed automated tests: 158 passed

Remaining warnings originate from AnyIO and
Starlette TestClient dependencies.

## 7. Known limitations

- Bicycle is the only implemented VIRS category.
- Identity thresholds are not calibrated.
- Synthetic transformations do not establish
  real-world instance retrieval performance.
- Full application memory consumption is unmeasured.
- Concurrent cross-domain inference is untested.
- Actual animal model loader compatibility requires
  a dedicated experiment.
- Full HTTP request body admission is pending.
- Readiness and complete application integration
  are pending.
- Rails HTTP client and retrieval orchestration
  are pending.
- Production deployment has not been evaluated.

## 8. Proposed research questions

RQ1:
How does category-aware ROI extraction influence
instance retrieval accuracy?

RQ2:
Does geometric verification reduce false matches
between visually similar physical objects?

RQ3:
How does aspect-ratio-preserving preprocessing
affect global descriptor retrieval performance?

RQ4:
What are the computational costs of the proposed
multi-stage architecture on CPU infrastructure?

RQ5:
Can independently versioned inference domains
coexist within a shared application runtime?

All research questions remain open until evaluated
using appropriate experimental datasets.

## 9. Controlled Runtime Initialization

Experiment: EXP-003

Status: Passed

Results:

- Initialization latency: 903.61 ms
- First inference latency: 1171.00 ms
- Mean warm inference latency: 131.43 ms
- Initial RSS: 229.55 MiB
- Preloaded runtime RSS: 372.80 MiB
- Post-inference RSS: 497.95 MiB
- Python automated tests: 116 passed
- Rails automated tests: 65 passed

The experiment distinguishes model initialization
from first inference and repeated inference.

Model preloading does not eliminate all first-inference
computational overhead.

The observed measurements are preliminary and do not
establish statistically representative production latency.

Raw results:
docs/virs/experiments/EXP-003.json

## 10. HTTP Runtime Lifecycle Integration

Status: Implementation pending verification

Architectural decisions:

- Independent runtime manager.
- Side-effect-free readiness inspection.
- Request-triggered controlled model initialization.
- Shared admission control for inference endpoints.
- Initialization failure containment.
- HTTP 503 for unavailable inference runtime.
- Liveness remains independent of model readiness.

Readiness confirms successful mandatory model loading,
not continuous inference health.

Mandatory inference warm-up is not implemented.

Request-triggered initialization requires that readiness
probes do not prevent the initial inference request.

Production readiness-gated routing requires a separate
startup initialization strategy.


## 11. HTTP Runtime Integration Verification

Status: Passed

- Existing HTTP router tests: 24 passed.
- New HTTP readiness tests: 13 passed.
- Complete Python VIRS suite: 129 passed.
- Complete Python suite duration: 2.79 seconds.
- Previously verified Rails suite: 65 passed.

Readiness remains independently accessible during
runtime initialization.

Initialization failures are contained within the
VIRS runtime lifecycle.

These results establish functional correctness under
the tested conditions, not production load capacity.

## 12. Bounded HTTP Request Admission

Status: Implementation pending verification

Architecture reference: ADR-008.

Request admission protection is implemented at the
ASGI boundary, independently of multipart parsing
and machine learning inference.


## 14. ASGI Transport and Runtime Integration

Experiment: EXP-004

Date: 2026-12-20

Status: Passed

Architecture references:
- ADR-007: Independent Runtime Lifecycle Management
- ADR-008: Bounded HTTP Request Admission

### Experimental results

- Integration checks: 14/14 passed.
- Runtime initialization: 956.91 ms.
- Cold HTTP request: 2240.88 ms.
- Mean warm HTTP latency: 143.85 ms.
- Median warm HTTP latency: 147.06 ms.
- Warm latency sample standard deviation: 9.08 ms.
- Warm latency coefficient of variation: 6.31%.
- Maximum embedding repeat difference: 0.0.
- Embedding dimensionality: 384.
- Identical pair cosine similarity: approximately 1.0.
- Identical pair geometric inliers: 1773.
- Identical pair verification latency: 826.77 ms.
- Negative control latency: 185.04 ms.
- Recovery request latency: 123.49 ms.

### Memory observations

- Initial RSS: 243.86 MiB.
- Post-analysis RSS: 523.76 MiB.
- Final RSS: 631.25 MiB.
- Process lifetime peak RSS: 663.84 MiB.

### Preliminary comparative analysis

Compared with EXP-003, mean warm latency increased
by approximately 12.42 ms (9.45%).

This difference represents an observed end-to-end
latency difference between two diagnostic experiments.

It cannot be attributed exclusively to HTTP transport
without controlled paired measurements.

### Architectural properties demonstrated

- Model initialization remains independent of diagnostics.
- Oversized requests are rejected before model loading.
- Model instances are reused across requests.
- Repeated inference produces stable visual descriptors.
- Image integrity is verified using SHA-256.
- Geometric verification is accessible through HTTP.
- Invalid requests do not invalidate the runtime.
- Negative candidates can terminate the cascade early.

### Threats to validity

- Single reference image.
- Five warm latency observations.
- Sequential inference.
- Synthetic negative control.
- In-process ASGI transport.
- No concurrent cross-domain workload.
- No real-world identity accuracy evaluation.
- Full CNN application was not loaded.

Raw experimental results:

docs/virs/experiments/EXP-004.json


## 15. Shared-Process TCP Inference

Experiment: EXP-005

Date: 2026-12-20

Status: Passed

Architecture reference: ADR-009.

### Experimental environment

- Existing FindWay CNN application.
- Single Uvicorn process.
- Local TCP transport, port 8001.
- CPU inference.
- Existing CNN engines initialized.
- Independent VIRS model registry.
- Original server thread configuration preserved.

### Latency results

- Successful sequential requests: 30/30.
- Runtime initialization: 401.36 ms.
- Cold TCP request: 590.08 ms.
- Mean warm latency: 125.95 ms.
- Median latency: 124.43 ms.
- Minimum latency: 120.53 ms.
- Maximum latency: 158.82 ms.
- P95 latency: 135.63 ms.
- P99 latency: 153.21 ms.
- Sample standard deviation: 7.37 ms.
- Coefficient of variation: 5.85%.
- Observed sequential throughput: 7.94 images/s.

### Descriptor reproducibility

- Embedding dimensionality: 384.
- Maximum observed embedding difference: 0.0.
- Feature namespace: virs.bicycle.global.v1.

### Geometric verification

- Identical pair latency: 721.79 ms.
- Identical pair cosine similarity: approximately 1.0.
- Geometric inliers: 1773.
- Negative control latency: 181.70 ms.
- Negative control status: insufficient_evidence.

### Resource consumption

- CNN baseline RSS: 1370.60 MiB.
- RSS after first inference: 1523.59 MiB.
- RSS after sequential benchmark: 1546.03 MiB.
- RSS after pair verification: 1589.92 MiB.
- Final RSS: 1590.45 MiB.
- Process lifetime peak RSS: 1659.19 MiB.
- Final RSS increase: 219.86 MiB.
- Relative RSS increase: 16.04%.
- Baseline native threads: 113.
- Final native threads: 128.

### Observations

VIRS was successfully integrated into the existing
CNN application without introducing a separate
HTTP server or additional worker process.

The experiment demonstrated successful sequential
inference, descriptor repeatability, runtime reuse
and bounded observed resource consumption within
the tested workload.

The observed latency was lower than in the isolated
ASGI experiment. This difference cannot establish
a causal performance advantage because execution
conditions were not experimentally controlled.

### Threats to validity

- Single reference image.
- Thirty sequential observations.
- Synthetic negative control.
- Loopback TCP transport.
- No concurrent cross-domain workload.
- Existing CNN engines initialized but not exercised.
- No long-duration memory stability experiment.
- No production container memory measurements.
- No real-world instance identification evaluation.
- Preliminary tail latency estimates.

Raw experimental results:

docs/virs/experiments/EXP-005.json


## EXP-006: Cross-Domain Workload and Admission Control

Date: 2026-12-20

Status: Passed

### Experimental results

| Metric | Content Safety | VIRS |
|---|---:|---:|
| Independent mean latency (ms) | 38.23 | 132.09 |
| Mixed mean latency (ms) | 43.22 | 172.57 |
| Mean latency overhead (%) | 13.04 | 30.65 |
| Mixed P95 latency (ms) | 49.62 | 180.53 |
| Maximum embedding deviation | 0.0 | 0.0 |

### Admission control

- Regular workload: 120/120 successful requests.
- Concurrent VIRS workload: 20 requests.
- Accepted requests: 5.
- Controlled capacity rejections: 15.
- Mean rejection latency: 5.48 ms.
- Unexpected failures: 0.
- Post-load recovery: successful in both domains.

### Resource utilization

- Initial RSS: 1557.66 MiB.
- Maximum sampled RSS: 1584.13 MiB.
- Final RSS: 1557.75 MiB.
- Net RSS increase: 0.09 MiB.
- Initial and final thread count: 128.

### Architectural interpretation

The experiment demonstrates functional coexistence,
stable feature extraction and bounded VIRS admission
under the evaluated workload.

Mixed-domain latency increases were observed.
Hard computational isolation has not been established.

### Limitations

- Single host and reference image.
- Limited sample size and experiment duration.
- Client-side concurrency does not establish
  simultaneous server-side inference.
- No long-duration memory leak assessment.
- No real-world retrieval accuracy evaluation.
- Reported VmHWM values were not monotonic;
  maximum sampled RSS is reported separately.

### Reproducibility

Benchmark: scripts/items/benchmark_cross_domain.py
Raw observations: docs/virs/experiments/EXP-006.json


## EXP-011 — Full Cascade Integration

Date: 2026-12-20

Status: PASSED

### Architecture

Rails application orchestration, FastAPI inference,
PostgreSQL vector retrieval and sequential geometric
verification through a unified SearchService.

### Quantitative results

- Experimental signatures: 7
- Eligible signatures: 6
- Retrieved candidates: 6
- Geometrically verified candidates: 5
- Unavailable candidates: 0

| Stage | Latency (ms) |
|---|---:|
| Global feature extraction | 125.417 |
| PostgreSQL cosine retrieval | 6.071 |
| Geometric verification | 3085.362 |
| Total cascade | 3217.157 |

### Findings

- Geometric verification represents approximately
  95.9% of total cascade latency.
- Eligibility filtering excluded unauthorized
  experimental candidates.
- The verification budget was correctly enforced.
- Empty eligibility scope skipped pair verification.
- Negative image input terminated the cascade early.
- PostgreSQL and FastAPI cosine measurements remained
  consistent within the configured tolerance.
- Experimental database and storage cleanup passed.

### Limitations

The gallery contains transformations and duplicates
of a single reference image.

The experiment establishes infrastructure correctness
and computational characteristics, not real-world
instance identification accuracy.

Identity decision thresholds remain disabled.

Raw report: experiments/EXP-011.json


## EXP-012A — Image-Level Moderation Gate

Date: 2026-12-20

Status: PASSED

- Successful requests: 5/5
- Mean latency: 45.49 ms
- Minimum latency: 39.27 ms
- Maximum latency: 67.23 ms
- Mean latency excluding first request: 40.06 ms
- Model confidence: 99.49%
- Automatic indexing: disabled

The experiment confirms reuse of the existing CNN
moderation engine through the VIRS HTTP transport.

Moderation evidence is evaluated independently from
legacy 512-dimensional embeddings and record-level
moderation status.

Limitations:
- Single known safe image.
- Sequential local TCP requests.
- No real unsafe-image evaluation.
- No persistent approval evaluated.
- No server-attested image checksum.

Raw report: experiments/EXP-012A.json


## EXP-012B — Persistent Image Approval Lifecycle

Date: 2026-12-20

Status: PASSED

### Performance

- Initial moderation and persistence: 86.355 ms
- Repeated moderation: 78.773 ms
- Explicit revocation: 17.674 ms
- Integration checks: 20/20

### Findings

- Persistent image-level approval is independent
  of visual signature storage.
- Source checksum and policy provenance are preserved.
- Repeated moderation does not create duplicates.
- Restrictive decisions supersede existing approvals.
- Denied and revoked approvals cannot be implicitly
  reactivated by subsequent successful inference.
- Transactional and physical storage cleanup passed.

### Limitations

- Single reference image.
- Controlled synthetic denial response.
- Sequential lifecycle operations.
- Concurrent database transitions not evaluated.
- No server-attested checkpoint provenance.
- Retrieval authorization not yet integrated.

Raw report: experiments/EXP-012B.json


## EXP-013B — Governed Retrieval Eligibility

Date: 2026-12-20

Status: PASSED

### Performance

- Global feature extraction: 124.178 ms
- Governed vector retrieval: 8.525 ms
- Geometric verification: 750.785 ms
- Total search latency: 884.311 ms
- Integration checks: 22/22

### Findings

- Only actively approved image signatures were retrieved.
- Revoked and legacy signatures were excluded.
- Caller-provided scope restricted retrieval.
- Source checksum mismatch prevented retrieval.
- Publication state controlled candidate eligibility.
- Physical embeddings remained independent of
  their logical retrieval eligibility.

### Limitations

- Small transactional experimental gallery.
- Single reference image.
- Experimental caller scope rather than full user policy.
- Concurrent revocation not evaluated.
- Public API integration pending.

Raw report: experiments/EXP-013B.json


## EXP-014A — Distributed Indexing Admission

Date: 2026-12-20

Status: PASSED

### Configuration

- PostgreSQL connection pool: 25
- Admission mechanism: session-level advisory lock
- Indexing capacity: 1
- Blocking wait: disabled
- Queue: virs_indexing
- Automatic indexing: disabled

### Results

- Architectural checks: 8/8
- Concurrent admission rejection: 2/2
- Successful recovery observations: 3/3
- Mean admission rejection latency: 1.736 ms
- Mean recovery admission latency: 2.777 ms
- Remaining advisory locks: 0

### Findings

Independent PostgreSQL sessions demonstrated mutually
exclusive admission under controlled concurrent execution.

Exception recovery, repeated acquisition, query-cache
safety and transaction protection were verified.

The experiment does not establish multi-host fault
tolerance or production workload scalability.

Report: experiments/EXP-014A.json

## EXP-014B — Real Asynchronous Governed Indexing

Date: 2026-12-20

Status: PASSED

### Configuration

- Queue: virs_indexing
- Adapter: ActiveJob AsyncAdapter
- Background worker threads: 1
- CNN endpoint: localhost:8001
- Embedding dimensions: 384
- Category: bicycle

### Results

| Scenario | Execution (ms) | Total latency (ms) |
|---|---:|---:|
| Disabled | 0.331 | 28.441 |
| Normal indexing | 351.343 | 357.027 |
| Repeated indexing | 212.523 | 223.084 |

### Findings

- Real background execution confirmed.
- Feature flag protection verified.
- Persistent image approval and visual signature created.
- Source checksum and ownership preserved.
- Repeated indexing preserved record identities.
- Experimental database and storage cleanup completed.
- Automatic indexing remained disabled after experiment.

### Limitations

Single reference image and single Rails process.
The development queue is non-durable.
Measurements represent individual observations.
Production queue resilience and lifecycle integration
remain unevaluated.

Report: experiments/EXP-014B.json

## EXP-015 — Event-Driven Lifecycle Integration

Date: 2026-12-20

Status: PASSED

### Results

- Architectural checks: 9/9
- Initial dispatch latency: 55.357 ms
- Repeated dispatch latency: 25.478 ms
- Experimental attachments: 2
- Persistent signatures created: 2
- Repeated dispatch of indexed experimental sources: 0

### Findings

Successful legacy moderation outcomes triggered
independent VIRS lifecycle dispatch.

Error, banned and undefined outcomes did not
produce indexing tasks.

Previously indexed experimental attachments were
excluded from repeated dispatch.

Publication eligibility and feature flag protection
were verified.

All experimental records and physical files were
removed. The original publication state was restored.

### Limitations

Legacy moderation outcomes were controlled.
VIRS inference was real.
Queued jobs were captured using ActiveJob TestAdapter.
Concurrent lifecycle events were not evaluated.

Report: experiments/EXP-015.json

## EXP-016 — Governed Reconciliation and Backfill

Date: 2026-12-20

Status: PASSED

### Results

- Architectural checks: 13/13
- Experimental fixtures: 5
- Eligible pending attachments: 2
- Excluded attachments: 3
- Dispatched indexing tasks: 2
- Dry-run latency: 16.261 ms
- Dispatch latency: 15.654 ms

### Findings

Governed reconciliation identified missing visual
signatures while excluding indexed, denied and
revoked sources.

Bounded dispatch, cursor pagination, feature flag
protection and publication eligibility were verified.

Experimental records and physical files were removed.

### Limitations

Single reference image.
Controlled restrictive approval states.
ActiveJob TestAdapter used for queue capture.
Concurrent reconciliation and production-scale
backfill remain unevaluated.

Report: experiments/EXP-016.json

## EXP-017 — End-to-End Governed Visual Search API

Date: 2026-12-20

Status: PASSED

### Experimental Configuration

- Rails: 7.0.8.7
- Ruby: 3.3.0
- Database: PostgreSQL with pgvector
- CNN transport: Real local TCP, port 8001
- Rails transport: In-process Integration Session
- Embedding dimensions: 384
- Experimental records: 4
- Architectural checks: 11/11
- Automated Rails tests: 390
- Automated Python tests: 153

### Performance Results

| Scenario | Candidates | Latency (ms) |
|---|---:|---:|
| Regional retrieval | 2 | 2168.513 |
| Country retrieval | 3 | 2326.853 |
| Second country retrieval | 1 | 859.356 |
| Post-revocation retrieval | 1 | 855.541 |
| Post-unpublication retrieval | 0 | 195.533 |

Mean indexing latency: 302.485 ms.

### Architectural Findings

The experiment confirmed end-to-end integration of
authentication, geographic authorization, image-level
moderation, persistent visual signatures, vector
retrieval, geometric verification and public response
serialization.

Revoked visual signatures remained physically stored
but were excluded from authorized search results.

Unpublished records were excluded independently of
their previously established visual signatures.

The public API did not expose internal storage
identifiers, embeddings or geometric evidence payloads.

All expected candidate counts were reproduced.

### Cleanup

Experimental records, image approvals, signatures,
attachments, blobs and physical image files were removed.

Both functional feature flags were disabled after
experiment completion.

### Limitations

All experimental records used the same reference image.
Independent physical identity accuracy was not evaluated.

Rails requests used an in-process Integration Session,
while CNN communication used real local TCP transport.

The workload was sequential and small-scale.
Latency values represent individual observations,
not statistically validated production benchmarks.

Report: experiments/EXP-017.json


## EXP-018 — Full TCP Governed Visual Search Integration

Date: 2026-12-20

Status: PASSED

### Experimental Configuration

- Rails: 7.0.8.7
- Ruby: 3.3.0
- Rails environment: test
- Database: app_findway_test
- Rails transport: Real local TCP, port 3001
- CNN transport: Real local TCP, port 8001
- Experimental records: 4
- Embedding dimensions: 384
- Architectural checks: 11/11
- Mean indexing latency: 324.999 ms

### Performance Results

| Scenario | Candidates | Latency (ms) |
|---|---:|---:|
| Regional search | 2 | 2498.884 |
| Country search | 3 | 2544.528 |
| Second country search | 1 | 954.025 |
| Post-revocation search | 1 | 886.428 |
| Post-unpublication search | 0 | 239.445 |

### Architectural Findings

The experiment verified the complete network transport
between an independent HTTP client, the Rails API,
PostgreSQL and the FastAPI inference runtime.

Committed experimental records were visible across
independent Rails processes.

Approval revocation and publication changes were
observed by subsequent search requests without runtime
reinitialization.

Revoked visual signatures remained physically stored
but were excluded from authorized retrieval.

Invalid bearer tokens, missing authentication and
incompatible geographic parameters were rejected.

All experimental data and physical image files
were removed after experiment completion.

### Limitations

Rails test environment was used with CSRF protection
disabled.

All experimental records shared one reference image.

Avatar and Searchkick callbacks were disabled only
within the experimental runner.

Runner background jobs used the TestAdapter.

The workload was sequential and small-scale.

Latency observations do not constitute a controlled
comparison of transport overhead or production capacity.

Independent physical object identity accuracy was
not evaluated.

Report: experiments/EXP-018.json

