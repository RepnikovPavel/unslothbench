#!/usr/bin/env sh
# install.sh — build and run unslothbench via Docker Compose.
#
#   curl -fsSL https://raw.githubusercontent.com/RepnikovPavel/unslothbench/main/read_me_if_it_is_not_installed/install.sh | sh
#   sh read_me_if_it_is_not_installed/install.sh   # from a clone
#
set -eu

REPO="https://github.com/RepnikovPavel/unslothbench.git"
DEST="${UNB_DEST:-$HOME/unslothbench}"
BRANCH="${UNB_BRANCH:-main}"

msg()  { printf '==> %s\n' "$*"; }
step() { printf '\n[%s] %s\n' "$1" "$2"; }
err()  { printf '==> ERROR: %s\n' "$*" >&2; }
die()  { err "$*"; exit 1; }

STEP=0
next_step() { STEP=$((STEP + 1)); step "$STEP" "$1"; }

# --- prerequisites ------------------------------------------------------------
command -v docker >/dev/null 2>&1 || die "docker is required (https://docs.docker.com/get-docker/)"
if ! docker compose version >/dev/null 2>&1; then
    die "docker compose v2 is required (comes with modern Docker)"
fi

# --- locate / fetch the source ------------------------------------------------
SCRIPT_DIR=$(cd "$(dirname "$0")" 2>/dev/null && pwd) || SCRIPT_DIR=""
if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/../docker-compose.yml" ]; then
    SRC_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
    msg "Building from checkout: $SRC_DIR"
else
    command -v git >/dev/null 2>&1 || die "git is required for remote install."
    SRC_DIR="$DEST"
    if [ -d "$SRC_DIR" ]; then
        msg "Reusing existing clone at $SRC_DIR"
    else
        next_step "Cloning $REPO (branch $BRANCH) → $SRC_DIR"
        git clone --progress --depth 1 --branch "$BRANCH" "$REPO" "$SRC_DIR" || die "git clone failed"
    fi
fi

[ -f "$SRC_DIR/docker-compose.yml" ] || die "docker-compose.yml missing in $SRC_DIR"
[ -f "$SRC_DIR/Dockerfile" ]         || die "Dockerfile missing in $SRC_DIR"

# --- .env (optional HF_TOKEN passthrough) -------------------------------------
if [ ! -f "$SRC_DIR/.env" ]; then
    if [ -f "$SRC_DIR/.env.example" ]; then
        cp "$SRC_DIR/.env.example" "$SRC_DIR/.env"
        msg "Created .env from .env.example (edit to set HF_TOKEN)"
    else
        : > "$SRC_DIR/.env"
    fi
fi
# Pass through HF_TOKEN / HOST_PORT from the calling environment.
if [ -n "${HF_TOKEN:-}" ]; then
    grep -q '^HF_TOKEN=' "$SRC_DIR/.env" 2>/dev/null \
        || printf 'HF_TOKEN=%s\n' "$HF_TOKEN" >> "$SRC_DIR/.env"
fi
if [ -n "${HOST_PORT:-}" ]; then
    if grep -q '^HOST_PORT=' "$SRC_DIR/.env" 2>/dev/null; then
        sed -i "s|^HOST_PORT=.*|HOST_PORT=$HOST_PORT|" "$SRC_DIR/.env"
    else
        printf 'HOST_PORT=%s\n' "$HOST_PORT" >> "$SRC_DIR/.env"
    fi
fi

# --- build + start ------------------------------------------------------------
cd "$SRC_DIR"

next_step "docker compose up -d --build"
docker compose up -d --build

PORT=$(grep -E '^HOST_PORT=' "$SRC_DIR/.env" 2>/dev/null | cut -d= -f2)
PORT="${PORT:-48231}"

next_step "Waiting for health"
i=0
while [ "$i" -lt 30 ]; do
    if docker compose ps 2>/dev/null | grep -q "healthy"; then
        msg "Container is healthy."
        break
    fi
    i=$((i + 1)); sleep 2
done

msg "Done. Web UI:    http://localhost:${PORT}/catalog"
msg "      Endpoints: http://localhost:${PORT}/catalog/api/table"
msg "      Logs:      (cd $SRC_DIR && docker compose logs -f)"
