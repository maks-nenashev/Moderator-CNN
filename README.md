# Moderator-CNN

### Computer Vision Infrastructure for Visual Safety and Instance Retrieval

[FindWay Platform](https://findway.pro) |
[Engineering Portfolio](https://nenashev.net/en/portfolio)

## Overview

Moderator-CNN is a modular computer vision subsystem developed
for the FindWay humanitarian search and data platform.

The system combines visual content moderation, animal
re-identification, object instance retrieval, vector similarity
search, and policy-controlled decision-making within a
distributed asynchronous architecture.

The primary engineering objective is to separate machine learning
inference from application-level decisions, allowing individual
models, retrieval strategies, and verification pipelines to
evolve independently.

## System Architecture

```mermaid
flowchart TD
    A["FindWay Platform"] --> B["Rails · Async Orchestration"]
    B --> C["FastAPI · Computer Vision Engine"]

    C --> D["Visual Safety"]
    C --> E["Visual Instance Retrieval"]

    D --> F["EfficientNet-B0"]

    E --> G["Animal Re-ID"]
    E --> H["Object Re-ID"]
    E -.-> I["Human Biometrics · Disabled"]

    G --> J["Dogs · Cats · Horses"]
    H --> K["VIRS · Category-specific Models"]

    J --> L["Detection · Embeddings · Verification"]
    K --> L

    M["Equine Metric Adapter · M01"] -.-> L

    L --> N["pgvector · Candidate Retrieval"]
    F --> O["Policy Layer"]
    N --> O

    O --> P["Moderation · Search · Review"]

    classDef infra fill:#17365d,stroke:#5684bd,color:#fff
    classDef ml fill:#115e59,stroke:#2dd4bf,color:#fff
    classDef policy fill:#37306b,stroke:#a78bfa,color:#fff
    classDef research fill:#78350f,stroke:#f59e0b,color:#fff
    classDef disabled fill:#374151,stroke:#9ca3af,color:#fff

    class A,B,C,N infra
    class D,E,F,G,H,J,K,L ml
    class O,P policy
    class M research
    class I disabled
```

The diagram represents the logical system architecture.
Research components and disabled biometric capabilities
are distinguished from the operational processing paths.

## Core Subsystems

| Subsystem | Technologies | Purpose |
|---|---|---|
| Visual Safety | EfficientNet-B0 | Image moderation and visual risk assessment |
| Animal Re-identification | YOLO, DINOv2, local feature matching | Individual animal candidate retrieval |
| Visual Instance Retrieval System | YOLO, DINOv2, geometric verification | Category-specific object matching |
| Human Biometrics | ArcFace, 512-dimensional embeddings | Disabled biometric capability |
| Vector Infrastructure | PostgreSQL, pgvector | Embedding storage and similarity retrieval |
| Policy Layer | Thresholds, validation rules, abstention | Application-level decision control |

## Visual Content Moderation

The visual safety subsystem uses lightweight convolutional
neural networks to evaluate potentially unsafe media.

Its responsibilities include:

- NSFW and explicit-content detection;
- visual violence assessment;
- unsafe media classification;
- generation of moderation signals;
- integration with asynchronous moderation workflows.

Model outputs are treated as risk signals rather than
unconditional application-level decisions.

## Animal Re-identification

The animal recognition subsystem supports dedicated
processing pipelines for dogs, cats, and horses.

The architecture combines category-specific detection,
region-of-interest extraction, visual embeddings,
candidate retrieval, and optional local geometric
verification.

### Equine Re-identification

The equine pipeline integrates:

- YOLOv8 horse-head detection;
- DINOv2 global visual descriptors;
- LoFTR local correspondence matching;
- RANSAC geometric verification;
- a research-stage residual metric adapter;
- experimental score-fusion methods.

The equine metric adapter contains 24,576 trainable
parameters and operates on 384-dimensional DINOv2
representations.

The research evaluates representation adaptation,
retrieval performance, geometric verification,
threshold transfer, and selective identity decisions.

Research thresholds are not interpreted as
universally calibrated production decision rules.

## Visual Instance Retrieval System (VIRS)

VIRS extends visual retrieval beyond animal recognition
through independent, category-specific matching pipelines.

The architecture separates:

- object detection;
- region-of-interest preprocessing;
- global descriptor extraction;
- embedding namespace management;
- vector similarity retrieval;
- local geometric verification.

Bicycle retrieval is an initial implementation of
the category-oriented VIRS architecture.

Additional object categories can be introduced through
independent model and pipeline configurations.

## Data Governance and Decision Control

Moderator-CNN separates visual similarity from confirmed
identity and machine learning scores from policy decisions.

The architecture emphasizes:

- versioned embedding representations;
- category-specific similarity namespaces;
- configurable verification thresholds;
- explicit abstention;
- controlled model activation;
- traceable decision signals;
- reproducible research configurations.

Human facial biometric recognition is disabled.
The presence of ArcFace-related implementation code
does not indicate active biometric identification
of individuals.

## Distributed Infrastructure

| Component | Technology |
|---|---|
| Application orchestration | Ruby on Rails |
| Computer vision services | FastAPI / Python |
| Deep learning | PyTorch |
| Computer vision | OpenCV / Kornia / Ultralytics |
| Vector storage | PostgreSQL / pgvector |
| Object storage | AWS S3 |
| Deployment | Docker / Docker Compose |
| Infrastructure | Hetzner Cloud |
| Observability | Prometheus / Grafana |

The system follows a modular, CPU-first inference approach,
with asynchronous application workflows and locally
managed model checkpoints.

## Scientific Research and Reproducibility

### Cross-domain Equine Re-identification:
### Metric Adaptation, Geometric Verification and Threshold Transfer

The research investigates the distinction between
pairwise verification, retrieval quality, geometric
matching, and cross-domain threshold portability.

The accompanying reproducibility package includes:

- experimental configurations;
- trained metric adapter checkpoint;
- evaluation and analysis scripts;
- pseudonymized development pair scores;
- external evaluation protocols;
- statistical bootstrap results;
- numerical reproducibility checks;
- SHA-256 integrity verification.

[Equine Re-identification Research Package](research/publications/equine_reid_v1/)

[Reproduction Instructions](research/publications/equine_reid_v1/README.md)

**Manuscript status:** Prepared for journal submission.

## Engineering Principles

- System architecture over isolated model performance.
- Policy-controlled decisions over unconditional inference.
- Modular pipelines over monolithic implementations.
- Reproducibility over undocumented experimentation.
- Operational stability over unnecessary complexity.

## Author

**Maksym Nenashev**

Systems Engineer | Applied Researcher

Faculty of Social Sciences and Computer Science  
WSB-NLU, Nowy Sącz, Poland

- [Personal Website](https://nenashev.net)
- [ORCID](https://orcid.org/0009-0005-6517-7266)
