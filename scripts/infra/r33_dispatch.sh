#!/usr/bin/env bash
# =============================================================================
# r33_dispatch.sh -- Sprint R3.3 verifier detection-eval orchestration
# =============================================================================
# Launches the parallel (ablation, seed) eval lanes inside one tmux session,
# assembles the canonical metrics files from pair fragments, and reports lane
# progress. Every path/SHA is a baked-in literal; the venv is activated with
# `source wheatley-csi/bin/activate` inside every lane (no conda, no inherited
# shell state).
#
# Usage:
#   bash scripts/infra/r33_dispatch.sh lanes      # launch all 18 eval lanes
#   bash scripts/infra/r33_dispatch.sh status     # fragment counts + lane list
#   bash scripts/infra/r33_dispatch.sh assemble   # after lanes finish: emit
#                                                 # canonical metrics + surface
#                                                 # check (runs in this shell)
#
# Monitor:  tmux attach -t r33      (Ctrl-b d to detach; Ctrl-b n = next lane)
#
# Lane design:
#   * 12 main-grid lanes  (6 ablations x seed split 0,1,2 / 3,4)
#   * 6 sibling lanes     (harq_hist{5,10,20} x seed split), each of which
#     WAITS for its training log to report completion before scoring, so this
#     script can be run while scripts/03_train_verifier.py is still training
#     the sibling detectors.
#   * Each sibling config gets its own --pairs-dir (fragment filenames key on
#     the ablation name, which the hist siblings share with full_fusion).
#   * Lane windows stay open after exit (remain-on-exit) so failures are
#     visible instead of vanishing; logs also land in logs/r33_ev_*.log.
#   * BLAS/OMP threads are pinned to 1 per lane: the bootstrap is index-bound
#     single-thread work, and 18 lanes x default thread pools would thrash.
# =============================================================================
set -u

REPO="/home/ryan/closing-the-loop"
SESSION="r33"
MANIFEST="${REPO}/dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__cd0bf4a889c0.json"
SHA="cd0bf4a889c0"
ACTIVATE="cd ${REPO} && source ${REPO}/wheatley-csi/bin/activate && export PYTHONPATH=${REPO}/src && export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
STAGGER_SECONDS=15

MAIN_ABLATIONS="srs_dmrs_only four_stage_spatial_only reported_only harq_only olla_salad_state_only full_fusion"
HIST_VARIANTS="5 10 20"
SEED_SPLITS="0,1,2 3,4"

usage() {
    grep '^#' "$0" | sed -n '2,20p'
    exit 2
}

ensure_session() {
    if ! tmux has-session -t "${SESSION}" 2>/dev/null; then
        tmux new-session -d -s "${SESSION}" -n ctl
        tmux set-option -t "${SESSION}" remain-on-exit on
        echo "[r33_dispatch] created tmux session '${SESSION}'"
    fi
}

launch_lane() {
    # launch_lane <window-name> <full-command-string>
    local name="$1"
    local cmd="$2"
    if tmux list-windows -t "${SESSION}" -F '#{window_name}' | grep -qx "${name}"; then
        echo "[r33_dispatch] lane '${name}' already exists; skipping launch"
        return 0
    fi
    tmux new-window -d -t "${SESSION}" -n "${name}"
    # send-keys avoids nested-quoting failure modes entirely: the lane command
    # is typed into the window's own login shell verbatim.
    tmux send-keys -t "${SESSION}:${name}" "${ACTIVATE} && ${cmd}" C-m
    echo "[r33_dispatch] launched lane '${name}'"
}

do_lanes() {
    ensure_session

    # ---- 12 main-grid lanes -------------------------------------------------
    for ablation in ${MAIN_ABLATIONS}; do
        for seeds in ${SEED_SPLITS}; do
            tag="${ablation}_${seeds//,/}"
            launch_lane "ev_${tag}" \
                "python3 scripts/04_eval_detection.py --manifest ${MANIFEST} --ablation ${ablation} --seed-list ${seeds} --dataset-short-sha ${SHA} --output-name detection_metrics_lane_${tag}.json 2>&1 | tee logs/r33_ev_${tag}.log"
            sleep "${STAGGER_SECONDS}"
        done
    done

    # ---- 6 sibling lanes (wait for their training log to finish first) -----
    for hist in ${HIST_VARIANTS}; do
        for seeds in ${SEED_SPLITS}; do
            tag="hist${hist}_${seeds//,/}"
            wait_cmd="until grep -q 'emit summary ->' logs/r33_harq${hist}_train.log 2>/dev/null; do echo '[lane ${tag}] waiting for sibling training (logs/r33_harq${hist}_train.log)...'; sleep 60; done"
            launch_lane "ev_${tag}" \
                "${wait_cmd} && python3 scripts/04_eval_detection.py --manifest ${MANIFEST} --config configs/verifier/full_fusion_harq_hist${hist}.yaml --seed-list ${seeds} --pairs-dir results/rq2/_pairs_harq_hist${hist} --dataset-short-sha ${SHA} --output-name detection_metrics_hist${hist}_lane_${seeds//,/}.json 2>&1 | tee logs/r33_ev_${tag}.log"
            sleep "${STAGGER_SECONDS}"
        done
    done

    echo ""
    echo "[r33_dispatch] all 18 lanes dispatched."
    echo "[r33_dispatch] monitor:   tmux attach -t ${SESSION}"
    echo "[r33_dispatch] progress:  bash scripts/infra/r33_dispatch.sh status"
    echo "[r33_dispatch] when 'status' shows 30 main + 3x5 sibling fragments:"
    echo "[r33_dispatch]            bash scripts/infra/r33_dispatch.sh assemble"
}

count_fragments() {
    # count_fragments <dir>
    find "$1" -maxdepth 1 -name 'pair__*.json' 2>/dev/null | wc -l | tr -d ' '
}

do_status() {
    echo "== pair fragments =="
    echo "  main grid          : $(count_fragments "${REPO}/results/rq2/_pairs") / 30"
    for hist in ${HIST_VARIANTS}; do
        echo "  harq_hist${hist} sibling : $(count_fragments "${REPO}/results/rq2/_pairs_harq_hist${hist}") / 5"
    done
    echo ""
    echo "== tmux lanes (${SESSION}) =="
    if tmux has-session -t "${SESSION}" 2>/dev/null; then
        tmux list-windows -t "${SESSION}" -F '  #{window_name}  #{?pane_dead,[exited],[running]}'
    else
        echo "  (no session '${SESSION}')"
    fi
    echo ""
    echo "attach with: tmux attach -t ${SESSION}"
}

do_assemble() {
    # Runs serially in THIS shell (not tmux); fragments only, seconds each.
    # pipefail: the tee pipelines must propagate python's exit status, or a
    # crashed assembly step reports success (the Sprint R3.3 hist20 incident).
    set -o pipefail
    cd "${REPO}"
    # shellcheck disable=SC1091
    source "${REPO}/wheatley-csi/bin/activate"
    export PYTHONPATH="${REPO}/src"

    main_frags="$(count_fragments "${REPO}/results/rq2/_pairs")"
    if [ "${main_frags}" -lt 30 ]; then
        echo "[r33_dispatch] WARNING: main grid has ${main_frags}/30 fragments;"
        echo "               assembly will recompute the missing pairs inline."
    fi

    failures=0

    if ! python3 scripts/04_eval_detection.py --manifest "${MANIFEST}" --ablation all --seeds 5 \
        --dataset-short-sha "${SHA}" 2>&1 | tee logs/r33_assemble_main.log; then
        echo "[r33_dispatch] ERROR: main-grid assembly FAILED (see logs/r33_assemble_main.log)"
        failures=$((failures + 1))
    fi

    for hist in ${HIST_VARIANTS}; do
        if ! python3 scripts/04_eval_detection.py --manifest "${MANIFEST}" \
            --config "configs/verifier/full_fusion_harq_hist${hist}.yaml" --seeds 5 \
            --pairs-dir "results/rq2/_pairs_harq_hist${hist}" \
            --output-name "detection_metrics_harq_hist${hist}.json" \
            --dataset-short-sha "${SHA}" 2>&1 | tee "logs/r33_assemble_h${hist}.log"; then
            echo "[r33_dispatch] ERROR: harq_hist${hist} assembly FAILED (see logs/r33_assemble_h${hist}.log)"
            failures=$((failures + 1))
        fi
    done

    if ! python3 scripts/infra/check_verifier_surface_frozen.py; then
        echo "[r33_dispatch] ERROR: verifier surface-frozen check FAILED"
        failures=$((failures + 1))
    fi

    if [ "${failures}" -gt 0 ]; then
        echo "[r33_dispatch] ASSEMBLY FAILED: ${failures} step(s) did not complete."
        echo "[r33_dispatch] Fragments are intact; rerun this stage after fixing the cause."
        exit 1
    fi
    echo "[r33_dispatch] assembly complete: results/rq2/detection_metrics.json (+3 hist siblings)"
}

case "${1:-}" in
    lanes)    do_lanes ;;
    status)   do_status ;;
    assemble) do_assemble ;;
    *)        usage ;;
esac
