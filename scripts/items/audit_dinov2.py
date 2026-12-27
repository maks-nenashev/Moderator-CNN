"""FindWay VIRS — DINOv2 source compatibility audit.

Read-only comparison of local DINOv2 implementations.

Does not:
    - load ML models;
    - modify checkpoints;
    - access remote repositories;
    - modify the existing moderator.
"""

from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

VIRS_SOURCE = (
    ROOT / "models/items/embedding/dinov2_source"
)

HORSE_CANDIDATES = [
    ROOT / "weights/hub/facebookresearch_dinov2_main",
    Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main",
]


# ==========================================================
# Source manifest
# ==========================================================

def source_manifest(directory: Path) -> dict[str, str]:
    """Calculate SHA256 hashes of Python source files."""

    return {
        str(path.relative_to(directory)):
            sha256(path.read_bytes()).hexdigest()

        for path in sorted(directory.rglob("*.py"))
        if path.is_file()
    }


# ==========================================================
# Source comparison
# ==========================================================

def compare_sources(
    horse_source: Path,
    virs_manifest: dict[str, str],
) -> None:

    print("\n" + "-" * 65)
    print(f"Horse source: {horse_source}")

    if not horse_source.is_dir():
        print("[SKIP] Source directory not found")
        return

    horse_manifest = source_manifest(horse_source)

    common = set(horse_manifest) & set(virs_manifest)

    different = sorted(
        name for name in common
        if horse_manifest[name] != virs_manifest[name]
    )

    horse_only = sorted(
        set(horse_manifest) - set(virs_manifest)
    )

    virs_only = sorted(
        set(virs_manifest) - set(horse_manifest)
    )

    print(f"Horse Python files: {len(horse_manifest)}")
    print(f"Common files:       {len(common)}")
    print(f"Identical files:    {len(common) - len(different)}")
    print(f"Different files:    {len(different)}")
    print(f"Horse-only files:   {len(horse_only)}")
    print(f"VIRS-only files:    {len(virs_only)}")

    for name in different:
        print(f"[DIFF] {name}")

    for name in horse_only:
        print(f"[HORSE ONLY] {name}")

    for name in virs_only:
        print(f"[VIRS ONLY] {name}")

    if not common:
        print("[WARNING] No common Python source files")

    elif not different and not horse_only and not virs_only:
        print("[PASS] Python source trees are identical")

    else:
        print("[WARNING] Source trees differ")


# ==========================================================
# Entry point
# ==========================================================

def main() -> None:

    print("=" * 65)
    print("FindWay VIRS — DINOv2 Compatibility Audit")
    print("=" * 65)

    if not VIRS_SOURCE.is_dir():
        raise SystemExit("[ERROR] VIRS source not found")

    virs_manifest = source_manifest(VIRS_SOURCE)

    if not virs_manifest:
        raise SystemExit("[ERROR] VIRS source tree is empty")

    print(f"VIRS source: {VIRS_SOURCE}")
    print(f"VIRS Python files: {len(virs_manifest)}")

    for horse_source in HORSE_CANDIDATES:
        compare_sources(horse_source, virs_manifest)

    print("\n" + "=" * 65)
    print("Source audit completed")
    print("=" * 65)


if __name__ == "__main__":
    main()
