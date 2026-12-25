#!/bin/bash
# Starts a computation-only worker; no browser or incoming network port.
set -u
cd "$(dirname "$0")" || exit 1
fail() { printf '\n%s\nPress Return to close.\n' "$1" >&2; read -r _unused || true; exit 1; }
[[ -f afm_compute_worker.py && -f remote_processing.py ]] || fail "Put these files beside the AFM application on your Mac."
[[ -s .streamlit/secrets.toml ]] || fail "The existing private OneDrive secrets file is missing."
PY=""
for candidate in .afm-py314/bin/python .afm-mac-venv/bin/python .venv/bin/python; do
  if [[ -x "$candidate" ]] && "$candidate" -c 'import numpy,cv2,certifi,tomllib' >/dev/null 2>&1; then
    PY="$candidate"; break
  fi
done
[[ -n "$PY" ]] || fail "Could not find the installed AFM Python environment. Use the existing local app installation first."
# Use the installed trusted CA bundle, never bypass certificate validation.
SSL_CERT_FILE="$("$PY" -m certifi)" || fail "Could not locate the Python SSL certificates."
export SSL_CERT_FILE
printf 'Starting the Mac scientific processing server. Keep this Terminal open.\n'
printf 'No local web app or network port is needed. Press Control-C to stop.\n'
if command -v caffeinate >/dev/null 2>&1; then
  caffeinate -i "$PY" -u afm_compute_worker.py
else
  "$PY" -u afm_compute_worker.py
fi
status=$?
if [[ $status -ne 0 && $status -ne 130 ]]; then fail "Mac worker stopped. Review the error above."; fi
