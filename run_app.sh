#!/usr/bin/env bash
# DermaScanAI web app (Linux/macOS). Usage: ./run_app.sh [serve|demo|test]
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/web_app/scripts/run_local.sh" "$@"
