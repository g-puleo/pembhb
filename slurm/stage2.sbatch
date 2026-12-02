#!/bin/bash
# Stage 2 of the 3-stage pipeline on Leonardo Booster: TMNRE with the conv encoder on the full window (round trip),
# static heterodyne with 16000 bins (reference = one blind draw of the starting region).
# Arguments: source tag, observation set, [stage-1 round]
#   with a round: round 1 starts from the stage-1 region of that round (inputs in stage2_r<N>/, --initial-truncation)
#   without:      round 1 starts from the stage-0 (logMchirp, Deltat) box (inputs in stage2/)
#   inputs  $PEMBHB_DATA_DIR/stage_obs_<set>/<tag>/stage2[_r<N>]/: obs_*_het16000_withnoise.{h5,yaml}, het_16000.npz,
#           and with a round prior_after_round_<N>.yaml + truncation_round_<N>.npz (copies from the stage-1 run)
#   config  configs/datagen_stage2_<tag>_<set>[_r<N>]_het.yaml   (slurm/stage2_setup_dbg.sbatch builds obs and config)
#   run     stage2_<tag>_<set>_r<N>  or  stage2_<tag>_<set>_s0box
# e.g.  sbatch -J stage2_logMc5.25 slurm/stage2.sbatch logMc5.25 delayfix 5
# Optional environment: MAX_ROUNDS (80), TRAIN_CONFIG (train_stage2_het16k.yaml), DATAGEN_CONFIG (the config above),
# NAME_SUFFIX (appended to the run name), e.g.
#   MAX_ROUNDS=1 TRAIN_CONFIG=train_stage2_het16k_fixed100k.yaml NAME_SUFFIX=fixed100k sbatch -J stage2_logMc5.25 slurm/stage2.sbatch logMc5.25 delayfix 5
# Resume, chaining and exit rules are those of slurm/conv60k.sbatch (same arguments and environment for every job of a chain).
# Outputs: slurm/logs/<name>_<jobid>.{out,err} (Slurm), slurm/logs/<name>_<jobid>/ (gpu.csv, spin/mask logs, summary)
#SBATCH --job-name=stage2
#SBATCH --account=Sis26_trotta
#SBATCH --partition=boost_usr_prod
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

REPO=$SLURM_SUBMIT_DIR
cd "$REPO"
export PEMBHB_VENV=${PEMBHB_VENV:-$HOME/pembhb/.venv}   # a second checkout shares the venv of ~/pembhb
source "$REPO/activate_venv.sh"   # modules + venv + PEMBHB_* dirs
export PYTHONPATH=$REPO/src       # ...and runs its own source tree
set -uo pipefail

MAX_ROUNDS=${MAX_ROUNDS:-80}
TRAIN_CONFIG=${TRAIN_CONFIG:-train_stage2_het16k.yaml}
SRC=${1:?usage: sbatch slurm/stage2.sbatch logMc<mass> <set> [stage-1 round]}
SET=${2:?observation set, e.g. delayfix}
RND=${3:-}
RUN_NAME=stage2_${SRC}_${SET}_${RND:+r}${RND:-s0box}${NAME_SUFFIX:+_$NAME_SUFFIX}
DATAGEN_CONFIG=${DATAGEN_CONFIG:-datagen_stage2_${SRC}_${SET}${RND:+_r$RND}_het.yaml}
HETDIR=$PEMBHB_DATA_DIR/stage_obs_$SET/$SRC/stage2${RND:+_r$RND}
INIT=()
[[ -z $RND ]] || INIT=(--initial-truncation "$HETDIR/prior_after_round_$RND.yaml")
OBS=$(ls "$HETDIR"/obs_*_het16000_withnoise.h5 2>/dev/null | head -1)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JOBDIR=$REPO/slurm/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}
mkdir -p "$JOBDIR" "$PEMBHB_DATA_DIR/tmp"
export TMPDIR=$PEMBHB_DATA_DIR/tmp   # checkpoint saves stage through TMPDIR

for f in "${OBS:-$HETDIR/obs_het16000_withnoise.h5}" "${OBS%.h5}.yaml" "$HETDIR/het_16000.npz" "configs/$TRAIN_CONFIG" "configs/$DATAGEN_CONFIG" \
         ${RND:+"$HETDIR/prior_after_round_$RND.yaml" "$HETDIR/truncation_round_$RND.npz"}; do
    [[ -f $f ]] || { echo "MISSING INPUT: $f" >&2; exit 2; }
done

# --- where the run stands -----------------------------------------------------
TAGS=($(cd "$PEMBHB_DATA_DIR/logs" 2>/dev/null && ls -d 20*/*/*/channelizedmlp_${RUN_NAME} 2>/dev/null))
(( ${#TAGS[@]} <= 1 )) || { echo "several runs named $RUN_NAME: ${TAGS[*]}" >&2; exit 2; }
TAG=${TAGS[0]:-}
DONE=0
if [[ -n $TAG ]]; then
    D=$PEMBHB_DATA_DIR/$TAG
    while [[ -f $D/prior_after_round_$((DONE + 1)).yaml ]]; do DONE=$((DONE + 1)); done
    NEXT=$((DONE + 1))
    if grep -qs "STOP chain" "$D/chain_convergence.log"; then
        echo "$TAG: chain converged after $DONE rounds, nothing to do"; exit 0; fi
    (( DONE < MAX_ROUNDS )) || { echo "$TAG: $DONE rounds done, nothing to do"; exit 0; }
    if compgen -G "$D/rejected_truncation_round_${NEXT}*" > /dev/null; then
        echo "$TAG: the coverage guard rejected round $NEXT (see $D/rejected_truncation_round_${NEXT}*)" >&2; exit 3; fi
    (( DONE > 0 )) || { echo "$TAG: round 1 never finished; move the run aside by hand" >&2; exit 3; }
    L=$PEMBHB_DATA_DIR/logs/$TAG/round_$NEXT
    if [[ -d $L ]]; then mv "$L" "$L.partial_job$SLURM_JOB_ID"; echo "moved unfinished $L aside"; fi
    ARGS=(--resume "$TAG" --n_rounds $((MAX_ROUNDS - DONE)))
else
    ARGS=(--n_rounds "$MAX_ROUNDS" ${INIT[@]+"${INIT[@]}"})
fi

# --- what ran, where ----------------------------------------------------------
echo "=== job $SLURM_JOB_ID on $(hostname) at $(date -Is) ==="
echo "run      : ${TAG:-new run '$RUN_NAME'} (rounds done: $DONE / $MAX_ROUNDS)"
echo "git      : $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src scripts configs || echo ' +uncommitted changes')"
echo "data dir : $PEMBHB_DATA_DIR"
echo "plots dir: $PEMBHB_PLOTS_DIR"
echo "obs      : $OBS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
cp "configs/$TRAIN_CONFIG" "configs/$DATAGEN_CONFIG" "$JOBDIR/"

# --- GPU usage every 60 s -----------------------------------------------------
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 60 > "$JOBDIR/gpu.csv" &
SMI=$!

# --- the run ------------------------------------------------------------------
# stdout: spin / mask-rejection chatter goes to its own files; tracebacks go to the .err file
python -u scripts/tmnre_joint.py \
    --train-config "$TRAIN_CONFIG" \
    --datagen-config "$DATAGEN_CONFIG" \
    --obs-path "$OBS" \
    "${ARGS[@]}" \
    "$RUN_NAME" \
  | awk -v spin="$JOBDIR/spin.log" -v mask="$JOBDIR/mask.log" '
        /spin rejection/      { print >> spin; next }
        /\[MaskRejectSampler/ { print >> mask; next }
        { print; fflush() }'
status=${PIPESTATUS[0]}

kill $SMI 2>/dev/null

# --- summary ------------------------------------------------------------------
{
    echo "=== exit status $status at $(date -Is) (elapsed ${SECONDS}s) ==="
    echo "peak GPU memory: $(awk -F', ' 'NR>1 {v=$3+0; if (v>m) m=v} END {print m+0}' "$JOBDIR/gpu.csv") MiB"
    grep -h "Stopped after epoch" "$REPO/slurm/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out" | tail -3
    if [[ $status -ne 0 ]]; then
        echo "--- last 30 lines of stderr ---"
        tail -n 30 "$REPO/slurm/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.err"
    fi
} | tee "$JOBDIR/summary.txt"
exit $status
