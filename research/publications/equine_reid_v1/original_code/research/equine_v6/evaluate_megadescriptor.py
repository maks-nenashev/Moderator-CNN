"""
MVA V6 — Specialized Animal Re-ID Baseline.

MegaDescriptor-T-224.
Frozen backbone, CPU-only, offline inference.
Original HAF evaluation protocol.
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"

import hashlib
import json
from pathlib import Path
import datetime
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
import timm
import torchvision.transforms as T

from timm.data import (
    resolve_model_data_config,
    create_transform
)


# ============================================================
# CONFIGURATION
# ============================================================

torch.set_num_threads(8)

MODEL_DIR = (
    Path.home()
    / "Downloads/equine_datasets/research_models"
    / "megadescriptor_t224"
)

SOURCE = Path(
    "research/haf2024/evaluate_dino.py"
)

EXPECTED_SOURCE_SHA256 = (
    "72308f4b0d5159a324ec60d72033254f"
    "946632e72f9f904ab3d348147de24bb3"
)

EXPECTED_MODEL_SHA256 = (
    "62f53e6335d5f8ea4d764c91b442f8daa"
    "5ce7f316d388cc890e06c943218190c"
)

ROOT_OUTPUT = Path("runs/equine_v6")


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


# ============================================================
# INTEGRITY VALIDATION
# ============================================================

assert sha256(SOURCE) == EXPECTED_SOURCE_SHA256

assert sha256(
    MODEL_DIR / "pytorch_model.bin"
) == EXPECTED_MODEL_SHA256

metadata = json.loads(
    (MODEL_DIR / "research_metadata.json").read_text()
)

for name, record in metadata["files"].items():

    assert sha256(
        MODEL_DIR / name
    ) == record["sha256"]

print("\n===== MODEL INTEGRITY: PASS =====")

print(
    "Repository:",
    metadata["repository"]
)

print(
    "Revision:",
    metadata["revision"]
)


# ============================================================
# FROZEN MEGADESCRIPTOR SERVICE
# ============================================================

class MegaDescriptorService:

    def __init__(self, mode):

        self.model = timm.create_model(
            f"local-dir:{MODEL_DIR}",
            pretrained=True
        ).to("cpu").eval()

        self.mode = mode

        for parameter in self.model.parameters():

            parameter.requires_grad_(False)

        if mode == "config":

            self.data_config = (
                resolve_model_data_config(
                    self.model
                )
            )

            self.transform = create_transform(
                **self.data_config,
                is_training=False
            )

        elif mode == "card_square":

            self.data_config = {
                "input_size": [3, 224, 224],
                "resize": "square",
                "interpolation": "bilinear",
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5]
            }

            self.transform = T.Compose([
                T.Resize(
                    (224, 224),
                    interpolation=(
                        T.InterpolationMode.BILINEAR
                    ),
                    antialias=True
                ),
                T.ToTensor(),
                T.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5]
                )
            ])

        else:

            raise ValueError(mode)

        self.parameter_count = sum(
            p.numel()
            for p in self.model.parameters()
        )

        print("\n===== MEGADESCRIPTOR =====")

        print("Mode:", mode)

        print(
            "Parameters:",
            self.parameter_count
        )

        print(
            "Preprocessing:",
            self.transform
        )

    @torch.inference_mode()
    def extract_embedding(self, image):

        tensor = self.transform(
            image.convert("RGB")
        ).unsqueeze(0)

        embedding = self.model(tensor)

        assert tuple(
            embedding.shape
        ) == (1, 768), (
            f"Unexpected shape: {embedding.shape}"
        )

        embedding = torch.nn.functional.normalize(
            embedding,
            p=2,
            dim=1
        )

        return (
            embedding.squeeze(0)
            .cpu()
            .numpy()
        )


# ============================================================
# REUSE VERIFIED HAF EVALUATION PROTOCOL
# ============================================================

original = SOURCE.read_text()

original_import = (
    "from app.services.horse_vector_service "
    "import HorseVectorService"
)

assert original_import in original

experiments = {
    "config": "megadescriptor_config_v1",
    "card_square": "megadescriptor_square_v1"
}


for mode, experiment_name in experiments.items():

    output = ROOT_OUTPUT / experiment_name

    assert not output.exists(), (
        f"Output already exists: {output}"
    )

    code = original.replace(
        original_import,
        "# Replaced by frozen MegaDescriptor service"
    )

    code = code.replace(
        'OUTPUT = Path("runs/haf2024/dino_v1")',
        f'OUTPUT = Path("{output.as_posix()}")'
    )

    code = code.replace(
        '"HAF-E01"',
        f'"V6-{experiment_name}"'
    )

    code = code.replace(
        "HAF-E01 FROZEN DINOv2",
        f"V6 MEGADESCRIPTOR {mode}"
    )

    code = code.replace(
        "HAF-E01 COMPLETE",
        f"V6 {experiment_name} COMPLETE"
    )

    extra_metadata = """
metrics.pop("service_sha256", None)

metrics.update({
    "model": "BVRA/MegaDescriptor-T-224",
    "model_revision": metadata["revision"],
    "checkpoint_sha256": EXPECTED_MODEL_SHA256,
    "evaluation_source_sha256": EXPECTED_SOURCE_SHA256,
    "timm_version": timm.__version__,
    "device": "cpu",
    "threads": torch.get_num_threads(),
    "model_parameters": service.parameter_count,
    "preprocessing_mode": service.mode,
    "preprocessing_config": service.data_config,
    "preprocessing_transform": str(service.transform),
    "manifest_sha256": sha256(ROOT / "manifest.csv"),
    "protocol_sha256": sha256(ROOT / "pairs.csv"),
    "training": False,
    "license": "CC-BY-NC-4.0"
})

"""

    marker = "OUTPUT.mkdir(parents=True)"

    assert marker in code

    code = code.replace(
        marker,
        extra_metadata + marker
    )

    namespace = {
        "__name__": "__main__",
        "HorseVectorService": (
            lambda: MegaDescriptorService(mode)
        ),
        "metadata": metadata,
        "EXPECTED_MODEL_SHA256": (
            EXPECTED_MODEL_SHA256
        ),
        "EXPECTED_SOURCE_SHA256": (
            EXPECTED_SOURCE_SHA256
        ),
        "timm": timm,
        "sha256": sha256
    }

    print(
        f"\n===== RUNNING {experiment_name} ====="
    )

    exec(
        compile(
            code,
            str(SOURCE),
            "exec"
        ),
        namespace
    )


# ============================================================
# COMPARATIVE SUMMARY
# ============================================================

print("\n===== FINAL BASELINE COMPARISON =====")

for experiment_name in experiments.values():

    path = (
        ROOT_OUTPUT
        / experiment_name
        / "metrics.json"
    )

    result = json.loads(path.read_text())

    print("\nMODEL:", experiment_name)

    for cohort in [
        "full_cohort",
        "cross_condition_subset"
    ]:

        m = result[cohort]

        print(
            cohort,
            f"AUC={m['roc_auc']:.6f}",
            f"EER={m['eer_approx']:.6f}",
            f"TAR@1%={m['tar_at_far_1pct']:.6f}",
            f"Rank1={m['rank_1']:.6f}",
            f"Rank5={m['rank_5']:.6f}",
            f"mAP={m['image_map']:.6f}"
        )


# ============================================================
# EXPORT RESEARCH ARTIFACTS
# ============================================================

destination = (
    Path.home()
    / "MVA_research_audit"
)

destination.mkdir(exist_ok=True)

stamp = datetime.datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

archive = destination / (
    f"MVA_equine_V6_megadescriptor_{stamp}.zip"
)

with ZipFile(
    archive, "x", ZIP_DEFLATED
) as z:

    for experiment_name in experiments.values():

        directory = (
            ROOT_OUTPUT / experiment_name
        )

        for path in sorted(
            directory.rglob("*")
        ):

            if path.is_file():

                z.write(
                    path,
                    path.as_posix()
                )

    script = Path(__file__)

    z.write(
        script,
        script.as_posix()
    )

    z.write(
        MODEL_DIR / "research_metadata.json",
        "model/research_metadata.json"
    )

    z.write(
        MODEL_DIR / "config.json",
        "model/config.json"
    )

print("\n===== EXPERIMENT COMPLETE =====")

print("ARCHIVE:", archive)

print("SHA256:", sha256(archive))

