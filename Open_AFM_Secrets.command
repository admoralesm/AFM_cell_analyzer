#!/bin/bash
# Open a private local secrets file without displaying or overwriting credentials.
set -u
cd "$(dirname "$0")" || exit 1
fail() {
  printf '\n%s\nPress Return to close.\n' "$1" >&2
  read -r unused || true
  exit 1
}
if [[ ! -f app.py || ! -f requirements.txt ]]; then
  fail "Move this file into the extracted AFM Cell Analyzer GitHub folder (beside app.py and requirements.txt)."
fi
umask 077
mkdir -p .streamlit || fail "Could not create the local settings folder."
FILE=".streamlit/secrets.toml"
if [[ ! -e "$FILE" ]]; then
  printf '# Paste the existing Streamlit Cloud app secrets here. Keep this file private.\n' > "$FILE" || fail "Could not create secrets.toml."
fi
chmod 600 "$FILE" || fail "Could not restrict permissions on secrets.toml."
printf 'Opening the local private settings file. Paste your existing secrets, save, then close TextEdit.\n'
printf 'Do not upload secrets.toml or share it.\n'
open -a TextEdit "$FILE" || fail "Could not open TextEdit."
