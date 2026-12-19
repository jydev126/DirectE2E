#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../../.."
exec bash env/e2e/v4_1/run.sh cpu -m env.e2e.v4_1.entry t "$@"
