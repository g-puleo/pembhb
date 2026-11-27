#!/bin/bash
# Stage 1 of the 3-stage pipeline on Leonardo Booster: TMNRE with the conv encoder on the last 8 days,
# native bbhx + tapered noise, on the band and (logMchirp, Deltat) box that stage 0 gave for one source.
# Arguments: the source tag, one of logMc5.25 logMc5.6 logMc5.9 logMc6.2 logMc6.45, and optionally the observation set
# (default m8h; delayfix = observations and stage-0 boxes made after the bbhx orbital-delay patch, which the env must have)
#   config  configs/datagen_stage1_<tag>[_<set>].yaml                (scripts/stage1_prepare.py)
#   obs     $PEMBHB_DATA_DIR/stage_obs_<set>/<tag>/stage1/obs_8d_taperend6h_withnoise.{h5,yaml}
#   run     stage1_<tag>[_<set>]
# e.g.  sbatch -J stage1_logMc6.2 slurm/stage1.sbatch logMc6.2
#       sbatch -J stage1_logMc5.25_delayfix slurm/stage1.sbatch logMc5.25 delayfix
# Resume, chaining and exit rules are those of slurm/conv60k.sbatch (same argument for every job of a chain).
# Outputs: slurm/logs/<name>_<jobid>.{out,err} (Slurm), slurm/logs/<name>_<jobid>/ (gpu.csv, spin/mask logs, summary)

#SBATCH --job-name=stage1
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
source "$REPO/activate_venv.sh"   # modules + venv + PEMBHB_* dirs
set -uo pipefail

MAX_ROUNDS=80
TRAIN_CONFIG=train_conv60k_gpustream.yaml
SRC=${1:?usage: sbatch slurm/stage1.sbatch logMc<mass> [obs set]}
SET=${2:-}
RUN_NAME=stage1_$SRC${SET:+_$SET}
DATAGEN_CONFIG=datagen_stage1_$SRC${SET:+_$SET}.yaml
OBS=$PEMBHB_DATA_DIR/stage_obs_${SET:-m8h}/$SRC/stage1/obs_8d_taperend6h_withnoise.h5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JOBDIR=$REPO/slurm/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}
mkdir -p "$JOBDIR" "$PEMBHB_DATA_DIR/tmp"
export TMPDIR=$PEMBHB_DATA_DIR/tmp   # checkpoint saves stage through TMPDIR

for f in "$OBS" "${OBS%.h5}.yaml" "configs/$TRAIN_CONFIG" "configs/$DATAGEN_CONFIG"; do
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
    ARGS=(--n_rounds "$MAX_ROUNDS")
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
    echo "peak GPU memory: $(awk -F', ' 'NR>1 {gsub(/ MiB/,"",$3); if ($3>m) m=$3} END {print m+0}' "$JOBDIR/gpu.csv") MiB"
    grep -h "Stopped after epoch" "$REPO/slurm/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out" | tail -3
    if [[ $status -ne 0 ]]; then
        echo "--- last 30 lines of stderr ---"
        tail -n 30 "$REPO/slurm/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.err"
    fi
} | tee "$JOBDIR/summary.txt"
exit $status
