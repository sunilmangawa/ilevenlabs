#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT_DIR/.venv/bin/python"

echo "[1/3] Compiling Rust WebAssembly DSP module..."
mkdir -p "$ROOT_DIR/frontend/public/wasm"
rustc --edition=2021 --target wasm32-unknown-unknown --crate-type=cdylib \
  -C opt-level=z -C lto=yes -C panic=abort -C strip=symbols \
  "$ROOT_DIR/rust-dsp/src/lib.rs" \
  -o "$ROOT_DIR/frontend/public/wasm/ilevenlabs_dsp.wasm"

echo "[2/3] Building Astro production frontend..."
(cd "$ROOT_DIR/frontend" && pnpm build)

echo "[3/3] Starting Django server (API + built Astro UI) on http://127.0.0.1:8000 ..."
cd "$ROOT_DIR/backend"
"$PY" manage.py migrate --noinput
"$PY" manage.py seed_studio
exec "$PY" manage.py runserver 127.0.0.1:8000
