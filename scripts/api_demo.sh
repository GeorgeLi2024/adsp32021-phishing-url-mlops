#!/usr/bin/env bash
# Capture a short terminal session against the running API container: the container list,
# the /health answer and one /predict call. The output is reports/api_demo.txt.
set -euo pipefail
cd "$(dirname "$0")/.."

out=reports/api_demo.txt
# Single quotes around any argument with spaces or shell characters, as it would be typed.
quote() {
    case "$1" in
        *[!A-Za-z0-9_./:=@-]*) printf " '%s'" "$1" ;;
        *) printf ' %s' "$1" ;;
    esac
}
run() {
    { printf '$'; for arg in "$@"; do quote "$arg"; done; printf '\n'; } >> "$out"
    "$@" >> "$out" 2>&1 || true
    printf '\n' >> "$out"
}
: > "$out"
run docker compose --profile serve ps --format "table {{.Service}}\t{{.Image}}\t{{.Status}}"
run curl -s http://localhost:8000/health
run curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
    -d '{"urls": ["https://www.wikipedia.org", "http://paypal.com.account-verify.example.ru/login.php"]}'
cat "$out"
