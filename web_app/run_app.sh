#!/usr/bin/env bash
# Mid ConvNeXt PWA. From repo root: ./web_app/run_app.sh
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/run_local.sh" "$@"
