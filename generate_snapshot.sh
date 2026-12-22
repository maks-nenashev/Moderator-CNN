#    chmod +x generate_snapshot.sh

# Универсальный слепок (создаёт SNAPSHOT.md в корне указанного репо)
#    ./generate_snapshot.sh

# С хэшированием весов вне исключённых каталогов
#    ./generate_snapshot.sh --hash-weights


#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="."
OUT_FILE=""
PYTHON_BIN=""
MAX_DEPTH=4
HASH_WEIGHTS=0
MAX_PY_FILES=150
MAX_CFG_FILES=200

usage() {
    cat <<'EOF'
Usage: generate_snapshot.sh [OPTIONS] [REPO_ROOT]

Generates a task-agnostic Markdown snapshot of a repository:
git state, sanitized tree, Python AST symbols & CLI flags,
config/manifest SHA-256 inventory, model checkpoints, and runtime packages.

Options:
  --repo PATH        Repository root (default: current directory)
  --out PATH         Output snapshot path (default: <repo>/SNAPSHOT.md)
  --python PATH      Python interpreter to probe packages (auto-detects venv)
  --max-depth N      Max directory tree depth (default: 4)
  --hash-weights     Compute SHA-256 for weight files (.pt/.pth/.ckpt/.onnx <= 2 GiB)
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 ]] || { echo "Error: --repo requires a path" >&2; exit 1; }
            REPO_ROOT="$2"; shift 2 ;;
        --out)
            [[ $# -ge 2 ]] || { echo "Error: --out requires a path" >&2; exit 1; }
            OUT_FILE="$2"; shift 2 ;;
        --python)
            [[ $# -ge 2 ]] || { echo "Error: --python requires a path" >&2; exit 1; }
            PYTHON_BIN="$2"; shift 2 ;;
        --max-depth)
            [[ $# -ge 2 ]] || { echo "Error: --max-depth requires an integer" >&2; exit 1; }
            MAX_DEPTH="$2"; shift 2 ;;
        --hash-weights)
            HASH_WEIGHTS=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        -*)
            echo "Error: Unknown option: $1" >&2; usage >&2; exit 1 ;;
        *)
            REPO_ROOT="$1"; shift ;;
    esac
done

REPO_ROOT="$(cd "$REPO_ROOT" && pwd)"
REPO_NAME="$(basename "$REPO_ROOT")"
OUT_FILE="${OUT_FILE:-${REPO_ROOT}/SNAPSHOT.md}"

if [[ -z "$PYTHON_BIN" ]]; then
    if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
        PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
    elif [[ -x "${REPO_ROOT}/venv/bin/python" ]]; then
        PYTHON_BIN="${REPO_ROOT}/venv/bin/python"
    elif [[ -x "${REPO_ROOT}/venv_baselines/bin/python" ]]; then
        PYTHON_BIN="${REPO_ROOT}/venv_baselines/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi

command -v python3 >/dev/null 2>&1 || { echo "Error: python3 is required." >&2; exit 1; }

TIMESTAMP_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
TMP_OUT="$(mktemp)"
trap 'rm -f "$TMP_OUT"' EXIT

{
    echo "# SNAPSHOT — ${REPO_NAME}"
    echo
    echo "- **Generated (UTC):** \`${TIMESTAMP_UTC}\`"
    echo "- **Tree max depth:** \`${MAX_DEPTH}\`"
    echo "- **Weights SHA-256:** \`$([[ "$HASH_WEIGHTS" -eq 1 ]] && echo "enabled" || echo "skipped (use --hash-weights)")\`"
    echo

    echo "## 1. Git State"
    echo
    if command -v git >/dev/null 2>&1 && git -C "$REPO_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        GIT_BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "detached")"
        GIT_HEAD="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo "unknown")"
        GIT_ORIGIN="$(git -C "$REPO_ROOT" config --get remote.origin.url 2>/dev/null | sed -E 's#://[^/@]+@#://#' || true)"
        echo "- **Branch:** \`${GIT_BRANCH}\`"
        echo "- **HEAD:** \`${GIT_HEAD}\`"
        if [[ -n "$GIT_ORIGIN" ]]; then
            echo "- **Origin:** \`${GIT_ORIGIN}\`"
        fi

        STATUS_OUT="$(git -C "$REPO_ROOT" status --short 2>/dev/null || true)"
        if [[ -z "$STATUS_OUT" ]]; then
            echo "- **Working tree:** clean"
        else
            STATUS_LINES="$(printf '\%s\n' "$STATUS_OUT" | wc -l | tr -d ' ')"
            echo "- **Working tree:** dirty (${STATUS_LINES} entries)"
            echo
            echo '```text'
            printf '%s\n' "$STATUS_OUT" | head -n 60
            if [[ "$STATUS_LINES" -gt 60 ]]; then
                echo "... (+$((STATUS_LINES - 60)) more entries omitted)"
            fi
            echo '```'
        fi

        echo
        echo "**Recent commits:**"
        echo '```text'
        git -C "$REPO_ROOT" log -n 5 --oneline 2>/dev/null || echo "(no commits)"
        echo '```'
    else
        echo "- Not a git repository (or git unavailable)."
    fi
    echo

    echo "## 2. Runtime Environment"
    echo
    echo "- **OS / Arch:** \`$(uname -smr)\` | **CPU threads:** \`$(command -v nproc >/dev/null 2>&1 && nproc || echo "unknown")\`"
    if command -v "$PYTHON_BIN" >/dev/null 2>&1 \vert{}\vert{} [[ -x "$PYTHON_BIN" ]]; then
        "$PYTHON_BIN" - <<'PY'
import importlib.metadata as md
import os
import sys

exe = sys.executable
home = os.environ.get("HOME", "")
if home and exe.startswith(home):
    exe = "~" + exe[len(home):]

print(f"- **Python:** `{sys.version.split()[0]}` (`{exe}`)")
pkgs = [
    "torch", "torchvision", "timm", "ultralytics", "kornia", "kornia-rs",
    "lightglue", "mobile-sam", "segment-anything", "transformers",
    "datasets", "sentence-transformers", "opencv-python",
    "opencv-python-headless", "numpy", "scipy", "scikit-learn",
    "pillow", "psycopg", "psycopg2", "psycopg2-binary",
    "sqlalchemy", "fastapi", "uvicorn", "celery", "redis", "pgvector",
]
found = []
for p in pkgs:
    try:
        found.append(f"`{p}=={md.version(p)}`")
    except md.PackageNotFoundError:
        pass
print("- **Key packages:** " + (", ".join(found) if found else "none detected in probed interpreter"))
PY
    else
        echo "- **Python probe:** skipped (\`${PYTHON_BIN}\` not found)"
    fi
    echo

    python3 - "$REPO_ROOT" "$OUT_FILE" "$MAX_DEPTH" "$HASH_WEIGHTS" "$MAX_PY_FILES" "$MAX_CFG_FILES" <<'PY'
import ast
import fnmatch
import hashlib
import os
import sys
from pathlib import Path

repo_root = Path(sys.argv[1]).resolve()
exclude_abs = {Path(sys.argv[2]).resolve()}
max_depth = int(sys.argv[3])
hash_weights = bool(int(sys.argv[4]))
max_py_files = int(sys.argv[5])
max_cfg_files = int(sys.argv[6])

NOISE_DIR_EXACT = {
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".ipynb_checkpoints", "node_modules", ".idea", ".vscode",
}
NOISE_DIR_GLOBS = ("venv*", ".venv*", "*.egg-info")

HEAVY_DIR_EXACT = {
    "weights", "checkpoints", "data", "datasets", "images",
    "runs", "logs", "tmp", "artifacts", "cache", "outputs",
}
HEAVY_DIR_GLOBS = ("data_horses*", "raw_data*")

WEIGHT_EXTS = {".pt", ".pth", ".ckpt", ".onnx", ".engine", ".safetensors", ".bin"}
SKIP_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif",
    ".mp4", ".avi", ".mov", ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z",
    ".pkl", ".pickle", ".npy", ".npz", ".h5", ".hdf5",
    ".sqlite", ".sqlite3", ".db", ".parquet", ".feather", ".so", ".pyc", ".pyo",
}
CFG_EXTS = {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".txt", ".sh", ".md"}
KEY_LIBS = {
    "torch", "torchvision", "timm", "ultralytics", "kornia", "lightglue",
    "transformers", "datasets", "sentence_transformers", "cv2", "PIL",
    "numpy", "scipy", "sklearn", "mobile_sam", "segment_anything",
    "psycopg", "psycopg2", "sqlalchemy", "pgvector",
    "fastapi", "flask", "celery", "redis", "rq", "onnxruntime",
}
SECRET_EXTS = {".pem", ".key", ".p12", ".pfx"}


def is_noise_dir(name: str) -> bool:
    return name in NOISE_DIR_EXACT or any(fnmatch.fnmatch(name, g) for g in NOISE_DIR_GLOBS)


def is_heavy_dir(name: str) -> bool:
    return name in HEAVY_DIR_EXACT or any(fnmatch.fnmatch(name, g) for g in HEAVY_DIR_GLOBS)


def is_secret_file(name: str) -> bool:
    low = name.lower()
    if low == ".env" or (low.startswith(".env.") and low != ".env.example"):
        return True
    if Path(low).suffix in SECRET_EXTS:
        return True
    if low.startswith(("id_rsa", "id_ed25519")):
        return True
    return False


def count_files_capped(directory: Path, cap: int = 10000) -> str:
    total = 0
    for _, dirs, files in os.walk(directory, followlinks=False):
        dirs[:] = [d for d in dirs if not is_noise_dir(d)]
        total += len(files)
        if total >= cap:
            return f"{cap}+"
    return str(total)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_size(num: int) -> str:
    if num >= 1024 * 1024:
        return f"{num / (1024 * 1024):.2f} MiB"
    if num >= 1024:
        return f"{num / 1024:.1f} KiB"
    return f"{num} B"


def count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


def parse_py_summary(path: Path):
    src = path.read_text(encoding="utf-8", errors="replace")
    lines = src.count("\n") + (1 if src and not src.endswith("\n") else 0)
    info = {"lines": lines, "doc": "", "defs": [], "flags": [], "libs": []}
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as exc:
        info["doc"] = f"[SyntaxError line {exc.lineno}]"
        return info

    doc = ast.get_docstring(tree)
    if doc:
        info["doc"] = doc.strip().splitlines()[0][:100]

    defs = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            defs.append(f"class {node.name}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.append(f"def {node.name}()")
    info["defs"] = defs

    libs = set()
    flags = []
    seen_flags = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in KEY_LIBS:
                    libs.add(top)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".")[0]
            if top in KEY_LIBS:
                libs.add(top)
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "add_argument":
                for arg in node.args:
                    if (
                        isinstance(arg, ast.Constant)
                        and isinstance(arg.value, str)
                        and arg.value.startswith("-")
                        and arg.value not in seen_flags
                    ):
                        seen_flags.add(arg.value)
                        flags.append(arg.value)

    info["libs"] = sorted(libs)
    info["flags"] = flags
    return info


tree_lines = [f"{repo_root.name}/"]
py_files = []
cfg_files = []
weight_files = []
skipped_secret_count = 0

for root, dirs, files in os.walk(repo_root, topdown=True, followlinks=False):
    root_p = Path(root)
    rel_root = root_p.relative_to(repo_root)
    depth = 0 if str(rel_root) == "." else len(rel_root.parts)

    dirs.sort()
    files.sort()

    kept_dirs = []
    for d in dirs:
        if is_noise_dir(d):
            continue
        d_path = root_p / d
        if is_heavy_dir(d):
            if depth < max_depth:
                tree_lines.append(f"{'  ' * (depth + 1)}{d}/ [excluded heavy dir: {count_files_capped(d_path)} files]")
            continue
        kept_dirs.append(d)
        if depth < max_depth:
            tree_lines.append(f"{'  ' * (depth + 1)}{d}/")

    dirs[:] = kept_dirs

    media_count = 0
    for fn in files:
        fp = root_p / fn
        if fp.resolve() in exclude_abs:
            continue
        if is_secret_file(fn):
            skipped_secret_count += 1
            continue

        ext = fp.suffix.lower()
        rel_fp = fp.relative_to(repo_root).as_posix()
        try:
            size = fp.stat().st_size
        except OSError:
            continue

        if ext in WEIGHT_EXTS:
            weight_files.append((rel_fp, fp, size))
            if depth < max_depth:
                tree_lines.append(f"{'  ' * (depth + 1)}{fn} ({fmt_size(size)})")
            continue

        if ext in SKIP_EXTS:
            media_count += 1
            continue

        if depth < max_depth:
            tree_lines.append(f"{'  ' * (depth + 1)}{fn}")

        if ext == ".py":
            py_files.append((rel_fp, fp, size))
        elif ext in CFG_EXTS:
            cfg_files.append((rel_fp, fp, size))

    if media_count > 0 and depth < max_depth:
        tree_lines.append(f"{'  ' * (depth + 1)}[skipped binary/media files: {media_count}]")

MAX_TREE_LINES = 220
print("## 3. Directory Tree (sanitized)")
print()
print("```text")
for line in tree_lines[:MAX_TREE_LINES]:
    print(line)
if len(tree_lines) > MAX_TREE_LINES:
    print(f"... (+{len(tree_lines) - MAX_TREE_LINES} more lines truncated)")
print("```")
if skipped_secret_count > 0:
    print(f"\n_Skipped {skipped_secret_count} potential secret file(s) (.env*/key/pem)._")
print()

print(f"## 4. Python Modules & CLI Entrypoints ({len(py_files)} files)")
print()
if not py_files:
    print("_No Python files found._")
else:
    for rel_fp, fp, size in py_files[:max_py_files]:
        if size > 512 * 1024:
            print(f"- `{rel_fp}` ({fmt_size(size)}) — skipped AST (>512 KiB)")
            continue
        info = parse_py_summary(fp)
        parts = [f"`{rel_fp}` ({info['lines']} LOC)"]
        if info["libs"]:
            parts.append("libs: " + ", ".join(info["libs"]))
        print("- " + " | ".join(parts))
        if info["doc"]:
            print(f"  - doc: {info['doc']}")
        if info["defs"]:
            shown = info["defs"][:12]
            extra = f" (+{len(info['defs']) - 12} more)" if len(info["defs"]) > 12 else ""
            print("  - symbols: `" + "`, `".join(shown) + "`" + extra)
        if info["flags"]:
            shown = info["flags"][:18]
            extra = f" (+{len(info['flags']) - 18} more)" if len(info["flags"]) > 18 else ""
            print("  - CLI flags: `" + "`, `".join(shown) + "`" + extra)
    if len(py_files) > max_py_files:
        print(f"- ... (+{len(py_files) - max_py_files} more Python files omitted)")
print()

print(f"## 5. Configs, Manifests & Docs ({len(cfg_files)} files)")
print()
if not cfg_files:
    print("_No config/manifest files found._")
else:
    print("| Path | Size | Lines | SHA-256 |")
    print("| :--- | ---: | ---: | :--- |")
    for rel_fp, fp, size in cfg_files[:max_cfg_files]:
        if size <= 50 * 1024 * 1024:
            digest = f"`{sha256_file(fp)}`"
            lines = str(count_lines(fp))
        else:
            digest = "skipped (>50 MiB)"
            lines = "-"
        print(f"| `{rel_fp}` | {fmt_size(size)} | {lines} | {digest} |")
    if len(cfg_files) > max_cfg_files:
        print(f"\n_Omitted {len(cfg_files) - max_cfg_files} additional config/doc file(s)._")
print()

print(f"## 6. Model Checkpoints Outside Heavy Dirs ({len(weight_files)} files)")
print()
if not weight_files:
    print("_No standalone checkpoint files detected outside excluded directories._")
else:
    print("| Path | Size | SHA-256 |")
    print("| :--- | ---: | :--- |")
    for rel_fp, fp, size in weight_files[:100]:
        if hash_weights and size <= 2 * 1024 * 1024 * 1024:
            digest = f"`{sha256_file(fp)}`"
        elif hash_weights:
            digest = "skipped (>2 GiB)"
        else:
            digest = "not computed"
        print(f"| `{rel_fp}` | {fmt_size(size)} | {digest} |")
    if len(weight_files) > 100:
        print(f"\n_Omitted {len(weight_files) - 100} additional checkpoint file(s)._")
PY
} > "$TMP_OUT"

if grep -Eq 'AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY' "$TMP_OUT"; then
    echo "WARNING: Potential secret pattern detected in snapshot — inspect before sharing!" >&2
fi

mkdir -p "$(dirname "$OUT_FILE")"
mv "$TMP_OUT" "$OUT_FILE"
chmod 644 "$OUT_FILE"

OUT_BYTES="$(wc -c < "$OUT_FILE" | tr -d ' ')"
OUT_LINES="$(wc -l < "$OUT_FILE" | tr -d ' ')"
echo "Saved: ${OUT_FILE} (${OUT_LINES} lines, $((OUT_BYTES / 1024)) KiB)"
if [[ "$OUT_BYTES" -gt 61440 ]]; then
    echo "WARNING: Snapshot exceeds 60 KiB — consider lowering --max-depth or adjusting HEAVY_DIR_EXACT." >&2
fi
