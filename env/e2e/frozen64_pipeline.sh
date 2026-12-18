#!/bin/bash
# Reproduction from project root. Uses the sealed historical exports, no training or PPU.
set -eo pipefail
w=work_dirs/e2e/frozen64
mkdir -p "$w"
run_stage() {
    local stage=$1
    shift
    bash env/e2e/frozen64.sh "$stage" "$@" >"$w/$stage-$*.log" 2>&1
}
run_stage gate
run_stage sources
run_stage pool
run_stage track 24
run_stage final
run_stage decompose
run_stage compete
run_stage roadlabels
run_stage roadlabels v5
run_stage road val 10
run_stage road test 10
run_stage roadshape
run_stage roadmargin
run_stage roadsummary
run_stage export
run_stage diversity
run_stage verify
