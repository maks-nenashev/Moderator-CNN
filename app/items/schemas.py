"""
FindWay VIRS — Data Contracts.

Typed and versioned contracts for visual instance retrieval.

The schema layer is independent of:
    - PyTorch
    - YOLO
    - DINOv2
    - OpenCV
    - Database implementations
    - Business matching policies
"""

from enum import Enum
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    model_validator,
)

from app.items.config import (
    SYSTEM_VERSION,
    SCHEMA_VERSION,
)


# ============================================================
# COMMON TYPES
# ============================================================

Probability = Annotated[
    FiniteFloat,
    Field(ge=0.0, le=1.0),
]

DurationMs = Annotated[
    FiniteFloat,
    Field(ge=0.0),
]

CosineScore = Annotated[
    FiniteFloat,
    Field(ge=-1.0, le=1.0),
]


# ============================================================
# BASE CONTRACT
# ============================================================

class VIRSModel(BaseModel):
    """Common validation rules for all VIRS contracts."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )


# ============================================================
# ENUMERATIONS
# ============================================================

class ItemCategory(str, Enum):
    """Supported and reserved object categories."""

    BICYCLE = "bicycle"
    MOTORCYCLE = "motorcycle"
    CAR = "car"
    PHONE = "phone"
    BAG = "bag"
    JEWELRY = "jewelry"
    KEYS = "keys"
    DOCUMENT = "document"
    OTHER = "other"


class ProcessingStatus(str, Enum):
    """Processing outcome independent of identity decisions."""

    PROCESSED = "processed"
    NOT_DETECTED = "not_detected"
    UNSUPPORTED = "unsupported"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    ERROR = "error"


class FeatureType(str, Enum):
    """Independent visual feature representations."""

    GLOBAL_VISUAL = "global_visual"
    LOCAL_VISUAL = "local_visual"
    PART_VISUAL = "part_visual"


class IdentifierType(str, Enum):
    """Machine-readable object identifiers."""

    VIN = "vin"
    REGISTRATION_PLATE = "registration_plate"
    SERIAL_NUMBER = "serial_number"
    OTHER = "other"


# ============================================================
# IMAGE METADATA
# ============================================================

class ImageMetadata(VIRSModel):
    """Dimensions and fingerprint of the processed image."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)

    sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )


# ============================================================
# BOUNDING BOX
# ============================================================

class BoundingBox(VIRSModel):
    """Bounding box in processed image pixel coordinates."""

    x1: int = Field(ge=0)
    y1: int = Field(ge=0)
    x2: int = Field(gt=0)
    y2: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_coordinates(self):
        if self.x2 <= self.x1:
            raise ValueError("x2 must be greater than x1")

        if self.y2 <= self.y1:
            raise ValueError("y2 must be greater than y1")

        return self


# ============================================================
# OBJECT DETECTION
# ============================================================

class DetectionResult(VIRSModel):
    """Evidence produced by an object detector."""

    category: ItemCategory

    class_id: int = Field(ge=0)
    class_name: str = Field(min_length=1)

    confidence: Probability

    bbox: BoundingBox

    model_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)


# ============================================================
# VISUAL FEATURE REPRESENTATION
# ============================================================

class VisualFeature(VIRSModel):
    """Versioned vector representation of an object."""

    feature_type: FeatureType

    namespace: str = Field(min_length=1)

    model_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)

    checkpoint_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    preprocessing_version: str = Field(min_length=1)

    dimensions: int = Field(gt=0)

    normalized: bool = True

    embedding: list[FiniteFloat] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_embedding(self):
        if len(self.embedding) != self.dimensions:
            raise ValueError(
                "Embedding length does not match dimensions"
            )

        if self.normalized:
            norm = sum(
                value * value for value in self.embedding
            ) ** 0.5

            if abs(norm - 1.0) > 1e-3:
                raise ValueError(
                    "Normalized embedding must have unit L2 norm"
                )

        return self


# ============================================================
# OBJECT IDENTIFIERS
# ============================================================

class IdentifierSignal(VIRSModel):
    """Identifier extracted through OCR or another detector."""

    identifier_type: IdentifierType

    raw_value: str = Field(min_length=1)
    normalized_value: str | None = None

    confidence: Probability

    validated: bool = False

    source: str = Field(min_length=1)


# ============================================================
# GEOMETRIC VERIFICATION
# ============================================================

class GeometricEvidence(VIRSModel):
    """Local feature correspondence and geometric evidence."""

    algorithm: str = Field(min_length=1)

    keypoints_a: int = Field(ge=0)
    keypoints_b: int = Field(ge=0)

    tentative_matches: int = Field(ge=0)
    inliers_count: int = Field(ge=0)

    inlier_ratio: Probability

    reprojection_error: Annotated[
        FiniteFloat,
        Field(ge=0.0),
    ] | None = None

    geometry_estimated: bool = False

    @model_validator(mode="after")
    def validate_matches(self):
        if self.inliers_count > self.tentative_matches:
            raise ValueError(
                "Inliers cannot exceed tentative matches"
            )

        expected_ratio = (
            self.inliers_count / self.tentative_matches
            if self.tentative_matches
            else 0.0
        )

        if abs(self.inlier_ratio - expected_ratio) > 1e-4:
            raise ValueError("Inconsistent inlier ratio")

        if not self.geometry_estimated and self.inliers_count:
            raise ValueError(
                "Inliers require an estimated geometry"
            )

        return self


# ============================================================
# INFERENCE TELEMETRY
# ============================================================

class TimingBreakdown(VIRSModel):
    """Execution time of independent pipeline stages."""

    decode_ms: DurationMs = 0.0
    detection_ms: DurationMs = 0.0
    preprocessing_ms: DurationMs = 0.0
    embedding_ms: DurationMs = 0.0
    verification_ms: DurationMs = 0.0
    ocr_ms: DurationMs = 0.0
    total_ms: DurationMs = 0.0


# ============================================================
# IMAGE ANALYSIS RESPONSE
# ============================================================

class AnalyzeResponse(VIRSModel):
    """Structured evidence for a single analyzed image."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    system_version: str = SYSTEM_VERSION

    category: ItemCategory
    status: ProcessingStatus

    image: ImageMetadata | None = None

    detection: DetectionResult | None = None

    features: list[VisualFeature] = Field(
        default_factory=list
    )

    identifiers: list[IdentifierSignal] = Field(
        default_factory=list
    )

    timing: TimingBreakdown = Field(
        default_factory=TimingBreakdown
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_response(self):
        if self.detection is not None:
            if self.detection.category != self.category:
                raise ValueError("Detection category mismatch")

            if self.image is not None:
                bbox = self.detection.bbox

                if (
                    bbox.x2 > self.image.width
                    or bbox.y2 > self.image.height
                ):
                    raise ValueError(
                        "Bounding box exceeds image dimensions"
                    )

        if self.status == ProcessingStatus.PROCESSED:
            if self.image is None or (
                self.category not in (
                    ItemCategory.BAG,
                    ItemCategory.JEWELRY,
                    ItemCategory.OTHER,
                )
                and self.detection is None
            ):
                raise ValueError(
                    "Processed response requires image and detection"
                )

            if not self.features and not self.identifiers:
                raise ValueError(
                    "Processed response requires extracted evidence"
                )

        return self


# ============================================================
# PAIR VERIFICATION RESPONSE
# ============================================================

class VerifyPairResponse(VIRSModel):
    """Independent matching signals for two physical objects."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    system_version: str = SYSTEM_VERSION

    category: ItemCategory
    status: ProcessingStatus

    cosine_similarity: CosineScore | None = None

    feature_namespace: str | None = None

    geometric_evidence: GeometricEvidence | None = None

    timing: TimingBreakdown = Field(
        default_factory=TimingBreakdown
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_response(self):
        if self.cosine_similarity is not None:
            if not self.feature_namespace:
                raise ValueError(
                    "Similarity requires a feature namespace"
                )

        if self.status == ProcessingStatus.PROCESSED:
            if (
                self.cosine_similarity is None
                and self.geometric_evidence is None
            ):
                raise ValueError(
                    "Processed verification requires evidence"
                )

        return self
