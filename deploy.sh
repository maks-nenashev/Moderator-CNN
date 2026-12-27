#!/usr/bin/env bash
# Права на выполнение: chmod +x deploy.sh        ./deploy.sh  

set -euo pipefail

# ------------------------------------------------------------------------------
# 1. Deployment Configuration
# ------------------------------------------------------------------------------

REMOTE_USER="root"
REMOTE_HOST="46.224.148.229"
REMOTE_DIR="/root/moderator_CNN"

SERVICE_NAME="moderator"
CONTAINER_NAME="cnn_moderator"

PORT="8001"
MAX_HEALTH_RETRIES=30
RETRY_INTERVAL=4

TARGET="${REMOTE_USER}@${REMOTE_HOST}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$PROJECT_DIR"

# ------------------------------------------------------------------------------
# 2. Logging
# ------------------------------------------------------------------------------

GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# ------------------------------------------------------------------------------
# 3. Local Pre-flight Validation
# ------------------------------------------------------------------------------

log_info "Validating local project..."

for file in Dockerfile docker-compose.yml requirements.txt; do
    if [[ ! -f "$file" ]]; then
        log_error "Required file not found: $file"
        exit 1
    fi
done

COMMIT_ID="$(git rev-parse --short HEAD)"

if [[ -n "$(git status --porcelain)" ]]; then
    log_warn "Deploying local uncommitted changes."
    COMMIT_ID="${COMMIT_ID}+dirty"
fi

log_info "Deployment revision: $COMMIT_ID"

# ------------------------------------------------------------------------------
# 4. SSH Multiplexing
# ------------------------------------------------------------------------------

SSH_MUX_DIR="$(mktemp -d /tmp/findway-ssh.XXXXXX)"
chmod 700 "$SSH_MUX_DIR"

SSH_SOCKET="${SSH_MUX_DIR}/mux"

SSH_OPTS=(
    -o "ControlPath=${SSH_SOCKET}"
    -o ControlMaster=no
    -o ConnectTimeout=15
    -o ServerAliveInterval=30
    -o ServerAliveCountMax=3
    -o BatchMode=yes
)

cleanup() {
    ssh -S "$SSH_SOCKET" \
        -O exit "$TARGET" \
        >/dev/null 2>&1 || true

    rm -f -- "$SSH_SOCKET"
    rmdir "$SSH_MUX_DIR" 2>/dev/null || true
}

trap cleanup EXIT

log_info "Establishing persistent SSH connection..."

ssh \
    -o "ControlPath=${SSH_SOCKET}" \
    -o ControlMaster=yes \
    -o ControlPersist=5m \
    -o ConnectTimeout=15 \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 \
    -N -f "$TARGET"

log_info "SSH connection established."

# ------------------------------------------------------------------------------
# 5. Remote Pre-flight
# ------------------------------------------------------------------------------

log_info "Checking remote infrastructure..."

ssh "${SSH_OPTS[@]}" "$TARGET" "
    set -e

    test -d '${REMOTE_DIR}'

    docker version --format '{{.Server.Version}}'
    docker compose version

    echo 'Disk availability:'
    df -h '${REMOTE_DIR}'

    echo 'Memory availability:'
    free -h
"

# ------------------------------------------------------------------------------
# 6. Code and Model Synchronization
# ------------------------------------------------------------------------------

log_info "Synchronizing application and model artifacts..."

RSYNC_SSH="ssh -o ControlPath=${SSH_SOCKET} -o ControlMaster=no -o BatchMode=yes"

rsync -avz \
    --no-owner \
    --no-group \
    --delay-updates \
    --human-readable \
    -e "$RSYNC_SSH" \
    --exclude='/weights/pretrained/' \
    --exclude='/weights/research_baselines/' \
    --exclude='/datasets/' \
    --exclude='/data/' \
    --exclude='/runs/' \
    --exclude='/weights/hub/facebookresearch_dinov2_main/' \
    --exclude='/venv/' \
    --exclude='/.venv/' \
    --exclude='/.env' \
    --exclude='/.env.*' \
    --exclude='/SNAPSHOT.md' \
    --exclude='/.ruby-lsp/' \
    --exclude='/.idea/' \
    --exclude='/.vscode/' \
    --exclude='.git' \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    ./ "${TARGET}:${REMOTE_DIR}/"

log_info "Synchronization completed."

# ------------------------------------------------------------------------------
# 7. Build and Model Integrity Validation
# ------------------------------------------------------------------------------

log_info "Building new CNN image..."

if ssh "${SSH_OPTS[@]}" "$TARGET" bash -s -- \
    "$REMOTE_DIR" "$SERVICE_NAME" "$CONTAINER_NAME" \
    "$PORT" "$MAX_HEALTH_RETRIES" "$RETRY_INTERVAL" <<'REMOTE'

set -euo pipefail

REMOTE_DIR="$1"
SERVICE_NAME="$2"
CONTAINER_NAME="$3"
PORT="$4"
MAX_RETRIES="$5"
INTERVAL="$6"

cd "$REMOTE_DIR"

mkdir -p weights data

# Validate Compose configuration.
docker compose config --quiet

# Preserve the last known working image.

IMAGE_REF=$(docker inspect \
    --format '{{.Config.Image}}' "$CONTAINER_NAME" 2>/dev/null || true)

if curl -fsS --max-time 3 \
    "http://127.0.0.1:${PORT}/docs" >/dev/null
then
    if OLD_IMAGE=$(docker inspect \
        --format '{{.Image}}' "$CONTAINER_NAME" 2>/dev/null)
    then
        docker image tag "$OLD_IMAGE" findway-cnn:previous
        echo "[OK] Healthy previous image preserved"
    fi
else
    echo "[WARN] Existing service is not healthy."
    echo "[INFO] Existing rollback image will be retained."
fi

PREVIOUS_IMAGE=$(docker image inspect \
    findway-cnn:previous --format '{{.Id}}' 2>/dev/null || true)

# Build without stopping the existing service.
docker compose build "$SERVICE_NAME"

# Validate VIRS artifacts inside the new image.
docker compose run \
    --rm \
    --no-deps \
    -T \
    --entrypoint python \
    "$SERVICE_NAME" - <<'PYTHON'

from pathlib import Path
import hashlib
import json

root = Path("models/items")
manifest_path = root / "manifest.json"

if not manifest_path.is_file():
    raise SystemExit("[FAIL] VIRS manifest missing")

manifest = json.loads(manifest_path.read_text())

print("=" * 60)
print("VIRS MODEL ARTIFACT VALIDATION")
print("=" * 60)

validated = 0

for model_id, artifact in manifest["models"].items():

    if artifact.get("status") != "ready":
        continue

    path = root / artifact["path"]

    if not path.is_file():
        raise SystemExit(f"[FAIL] Missing checkpoint: {path}")

    expected = artifact.get("sha256")

    if not expected:
        raise SystemExit(f"[FAIL] SHA-256 missing: {model_id}")

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    if digest.hexdigest() != expected:
        raise SystemExit(f"[FAIL] Checksum mismatch: {model_id}")

    source_path = artifact.get("source_path")

    if source_path and not (root / source_path).is_dir():
        raise SystemExit(f"[FAIL] Missing model source: {source_path}")

    validated += 1
    print(f"[OK] {model_id}")

if validated == 0:
    raise SystemExit("[FAIL] No ready models validated")

print("=" * 60)
print(f"Validated models: {validated}")
print("[OK] VIRS model artifacts verified")

import sys
print(f"[INFO] Python: {sys.version}")

from app.items.runtime import RuntimeState
from app.items.router import router

print("[OK] VIRS runtime and router imports verified")


PYTHON

# Healthcheck helper.

wait_for_api() {
    local endpoint="$1"

    for ((i=1; i<=MAX_RETRIES; i++)); do
        if curl -fsS --connect-timeout 2 --max-time 5 \
            "http://127.0.0.1:${PORT}${endpoint}" >/dev/null
        then
            echo "[OK] API available: $endpoint"
            return 0
        fi

        echo "[WAIT] Initialization ${i}/${MAX_RETRIES}"
        sleep "$INTERVAL"
    done

    return 1
}

rollback() {
    echo "[WARN] Attempting rollback..."

    if [[ -z "$PREVIOUS_IMAGE" || -z "$IMAGE_REF" ]]; then
        echo "[FAIL] No previous runnable image available"
        return 1
    fi

    docker image tag "$PREVIOUS_IMAGE" "$IMAGE_REF" || return 1

    docker compose up -d \
        --no-build \
        --no-deps \
        --force-recreate \
        "$SERVICE_NAME" || return 1

    if wait_for_api "/docs"; then
        echo "[OK] Previous CNN image restored"
        return 0
    fi

    echo "[FAIL] Automatic rollback healthcheck failed"
    return 1
}

# Compose recreates the service only when necessary.

if ! docker compose up -d --no-build --no-deps "$SERVICE_NAME" ||
   ! wait_for_api "/api/v1/items/health"
then
    echo "[FAIL] New CNN deployment failed"

    docker logs --tail 100 "$CONTAINER_NAME" || true

    if ! rollback; then
        echo "[ERROR] Manual recovery required"
    fi

    exit 1
fi

echo "[OK] CNN deployment and healthcheck completed"

REMOTE
then
    log_info "New CNN deployment verified."
else
    log_error "Deployment failed. Review validation and rollback output."
    exit 1
fi

# ------------------------------------------------------------------------------
# 9. Resource Allocation Report
# ------------------------------------------------------------------------------

log_info "Fetching container runtime metrics..."

if ! ssh "${SSH_OPTS[@]}" "$TARGET" "
    echo '------------------------------------------------------------'

    docker ps \
        --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}' \
        --filter 'name=${CONTAINER_NAME}' \
        --filter 'name=findway_elasticsearch'

    echo '------------------------------------------------------------'

    docker stats --no-stream \
        '${CONTAINER_NAME}' \
        findway_elasticsearch

    echo '------------------------------------------------------------'

    free -h
"; then
    log_warn "Deployment succeeded, but resource metrics failed."
fi

# ------------------------------------------------------------------------------
# 10. Deployment Summary
# ------------------------------------------------------------------------------

log_info "============================================================"
log_info "FindWay CNN deployment completed successfully."
log_info "Revision: ${COMMIT_ID}"
log_info "Host: ${REMOTE_HOST}"
log_info "Service: ${SERVICE_NAME}"
log_info "Endpoint port: ${PORT}"
log_info "============================================================"