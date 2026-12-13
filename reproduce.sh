#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
project="$PWD"

usage() {
    cat <<'EOF'
Usage: bash reproduce.sh [all|smoke|methods|clean|summary] [new-output-directory]
  all      Run the full benchmark matrix and correctness checks.
  smoke    Run the ten W5 configurations once, followed by the wait4 audit.
  methods  Run the fusion, pipeline, resource calibration and kernel experiments.
  clean    Replay W5 in a fresh environment using cached downloads.
  summary  Recompute delivery metrics from the packaged run ledgers.
EOF
}

mode=${1:-all}
case "$mode" in
    -h|--help) usage; exit 0 ;;
    all|smoke|methods|clean|summary) ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 2 )); then
    usage >&2
    exit 2
fi
if [[ -n "${2:-}" ]]; then
    mkdir -- "$2"
    output=$(cd -- "$2" && pwd)
else
    output=$(mktemp -d "$project/reproduction-XXXXXX")
fi
printf 'Results: %s\n' "$output"

export DJ_SYSTEM_PYTHON="${DJ_SYSTEM_PYTHON:-python3.10}"
export DJ_STUDY_HOME="${DJ_STUDY_HOME:-$HOME/.cache/dj-course}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$project/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$mode" == summary ]]; then
    "$DJ_SYSTEM_PYTHON" src/summarize_business.py --output "$output/business-metrics.csv"
    exit 0
fi
if [[ "$mode" == clean ]]; then
    "$DJ_SYSTEM_PYTHON" src/clean_replay.py "$output/reproduction/clean" --download-cache "$DJ_STUDY_HOME"
    exit 0
fi

if [[ "${DJ_SKIP_BOOTSTRAP:-0}" != 1 ]]; then
    DJ_REQUIREMENTS="${DJ_REQUIREMENTS:-$project/requirements.lock}" bash src/bootstrap.sh
fi
python="$DJ_STUDY_HOME/venv/bin/python"
rounds="${DJ_REPEATS:-5}"
pilot_rounds="${DJ_REPEATS:-2}"
lpt_rounds="${DJ_REPEATS:-16}"

methods() {
    "$python" src/experiment.py --profile --evidence "$output/pipeline" --repeats "$rounds" --pilot-reps "$pilot_rounds"
    "$python" src/analyze.py "$output/pipeline"
    "$python" src/fusion_bench.py --profile --evidence "$output/fusion" --repeats "$rounds"
    "$python" src/summarize_fusion.py "$output/fusion"
    "$python" src/mechanisms.py --profile --evidence "$output/mechanisms" --repeats "$rounds" --pilot-repeats "$pilot_rounds"
    "$python" src/joint.py --evidence "$output/mechanisms/joint" --repeats "$rounds" --pilot-repeats "$pilot_rounds"
    "$python" src/kernel_bench.py --evidence "$output/mechanisms/kernel" --repeats "$rounds"
    "$python" src/summarize_mechanisms.py "$output/mechanisms"
}

if [[ "$mode" == smoke ]]; then
    "$python" src/measure.py --evidence "$output/main" --cases W5 --repeats 1
    "$python" src/analyze_main.py "$output/main"
    exit 0
fi

methods
if [[ "$mode" == methods ]]; then
    exit 0
fi

"$python" src/measure.py --evidence "$output/main" --repeats "$rounds"
"$python" src/analyze_main.py "$output/main" --thread-study "$output/mechanisms"
"$python" src/extras.py --prepare-large
"$python" src/extras.py --evidence "$output/scaling" --parts filter scaling large --repeats "$rounds"
"$python" src/analyze_extra.py "$output/scaling"
bash src/build_profile.sh
binary=$(cat "${DJ_PROFILE_HOME:-$DJ_STUDY_HOME/profile-ffmpeg}/current-binary.txt")
"$python" src/profile_symbols.py "$output/profiles/symbolized-baseline" "$binary" --mode base
"$python" src/profile_symbols.py "$output/profiles/base" "$binary" --mode base
"$python" src/profile_symbols.py "$output/profiles/FTQ" "$binary" --mode FTQ
"$python" src/extras.py --evidence "$output/area" --parts area --ffmpeg "$binary" --repeats "$rounds"
"$python" src/analyze_extra.py "$output/area"
"$python" src/review.py --evidence "$output/executor" --repeats "$rounds"
"$python" src/analyze_review.py "$output/executor" --reference "$output/main"
"$python" src/strongest.py --evidence "$output/manual-lpt" --repeats "$lpt_rounds"
"$python" src/analyze_review.py "$output/manual-lpt" --reference "$output/main"
"$python" src/target_controls.py "$output/filter-and-thread-controls" --repeats "$rounds"
"$python" src/analyze_targets.py "$output/filter-and-thread-controls"
"$python" src/summarize_business.py --primary "$output/main" --large "$output/scaling/large" \
    --strongest "$output/manual-lpt" --output "$output/business-metrics.csv"
"$DJ_SYSTEM_PYTHON" src/clean_replay.py "$output/reproduction/clean" --download-cache "$DJ_STUDY_HOME"
