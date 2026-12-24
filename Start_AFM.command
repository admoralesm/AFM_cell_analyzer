#!/bin/bash
# Run the GitHub version of AFM Cell Analyzer only on this Mac.
# Installs dependencies in a project-local environment, never system Python.
set -u
set -o pipefail
cd "$(dirname "$0")" || exit 1

pause_error() {
  printf '\n%s\n' "$1" >&2
  printf 'Press Return to close this window.\n'
  read -r unused || true
  exit 1
}

if [[ ! -f app.py || ! -f requirements.txt || ! -f onedrive_store.py ]]; then
  pause_error "Move Start_AFM.command into your extracted AFM Cell Analyzer GitHub folder, alongside app.py, requirements.txt and onedrive_store.py."
fi
if [[ ! -s .streamlit/secrets.toml ]]; then
  pause_error "The local OneDrive settings are missing. Open Open_AFM_Secrets.command first, paste your existing Streamlit app secrets privately, and save."
fi

# Finder-launched Terminal windows may not include Homebrew or python.org paths.
export PATH="/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/3.12/bin:/Library/Frameworks/Python.framework/Versions/3.11/bin:$PATH"
VENV=".afm-mac-venv"
PY="$VENV/bin/python"
if [[ ! -x "$PY" ]]; then
  PYTHON=""
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; assert sys.version_info[:2] in ((3, 11), (3, 12))' >/dev/null 2>&1; then
      PYTHON="$(command -v "$candidate")"
      break
    fi
  done
  if [[ -z "$PYTHON" ]]; then
    pause_error "Install Python 3.12 or 3.11 for macOS from https://www.python.org/downloads/macos/ then launch this file again."
  fi
  printf 'Creating the private AFM Python environment…\n'
  "$PYTHON" -m venv "$VENV" || pause_error "Could not create the local Python environment."
fi
if ! "$PY" -c 'import sys; assert sys.version_info[:2] in ((3, 11), (3, 12))'; then
  pause_error "The existing local AFM environment is incompatible. Rename .afm-mac-venv in this folder and start again with Python 3.12 or 3.11."
fi

STAMP="$VENV/afm-requirements.sha256"
HASH="$(shasum -a 256 requirements.txt | awk '{print $1}')" || pause_error "Could not check requirements.txt."
if [[ ! -f "$STAMP" || "$(cat "$STAMP")" != "$HASH" ]] || ! "$PY" -c 'import streamlit, cv2, numpy, scipy, pandas, plotly' >/dev/null 2>&1; then
  printf '\nInstalling the AFM app dependencies. The first launch can take several minutes.\n'
  "$PY" -m pip install --upgrade pip || pause_error "pip could not update. Check your network and Python installation."
  "$PY" -m pip install -r requirements.txt || pause_error "A required package could not install. Copy the error message (not your secrets) and ask for assistance."
  "$PY" -c 'import streamlit, cv2, numpy, scipy, pandas, plotly' || pause_error "A package installed but could not load."
  printf '%s\n' "$HASH" > "$STAMP" || pause_error "Could not save the installation marker."
fi

printf '\nAFM will run locally at http://127.0.0.1:8501\n'
printf 'Keep this Terminal open during analysis. Press Control-C here to stop.\n'
printf 'If the browser does not open, paste http://127.0.0.1:8501 into Chrome.\n\n'
# Bind to loopback only: no public server, no port forwarding.
# caffeinate prevents idle system sleep only while this process exists.
if command -v caffeinate >/dev/null 2>&1; then
  caffeinate -i "$PY" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless false
else
  "$PY" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless false
fi
STATUS=$?
if [[ $STATUS -ne 0 && $STATUS -ne 130 ]]; then
  pause_error "AFM stopped unexpectedly. Review the error above."
fi
