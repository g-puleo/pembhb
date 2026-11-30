#!/bin/bash
# Stage-2 setup on Leonardo (debug QoS): bin the fine observation on an existing het_16000.npz, build and cache the
# 16k noise factor, then a one-round, 3-epoch smoke run. Arguments as slurm/stage2.sbatch: source tag, set, [stage-1 round].
#   sbatch slurm/stage2_setup_dbg.sbatch logMc5.25 delayfix 5
# Needs under $PEMBHB_DATA_DIR/stage_obs_<set>/<tag>/: obs_*d_taperend6h_withnoise.{h5,yaml} (the full window, not 8d) and
# stage2_r<N>/{het_16000.npz,fiducial.yaml,prior_after_round_<N>.yaml,truncation_round_<N>.npz}
# (without a round: stage2/{het_16000.npz,fiducial.yaml,box.yaml}); configs/datagen_stage2_<tag>_<set>.yaml.
#SBATCH --job-name=stage2_setup
#SBATCH --account=Sis26_trotta
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

REPO=$SLURM_SUBMIT_DIR
cd "$REPO"
export PEMBHB_VENV=${PEMBHB_VENV:-$HOME/pembhb/.venv}
source "$REPO/activate_venv.sh"
export PYTHONPATH=$REPO/src
set -uo pipefail
SRC=${1:?usage: sbatch slurm/stage2_setup_dbg.sbatch logMc<mass> <set> [stage-1 round]}
SET=${2:?observation set, e.g. delayfix}
RND=${3:-}
D=$PEMBHB_DATA_DIR/stage_obs_$SET/$SRC
S2=$D/stage2${RND:+_r$RND}
HETCONF=datagen_stage2_${SRC}_${SET}${RND:+_r$RND}_het.yaml
if [[ -n $RND ]]; then BOX=(--box "$S2/prior_after_round_$RND.yaml" --masks); INIT=(--initial-truncation "$S2/prior_after_round_$RND.yaml")
else BOX=(--box "$S2/box.yaml" --prior-draws); INIT=(); fi
FINE=$(ls "$D"/obs_*d_taperend6h_withnoise.h5 | grep -v obs_8d | head -1)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$PEMBHB_DATA_DIR/tmp"; export TMPDIR=$PEMBHB_DATA_DIR/tmp
echo "=== $(date -Is) $(hostname) git $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src scripts configs || echo ' +uncommitted changes') fine obs $FINE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -l 20 > slurm/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.gpu.csv &
SMI=$!

python -u scripts/build_heterodyne.py --config configs/datagen_stage2_${SRC}_$SET.yaml --fiducial "$S2/fiducial.yaml" \
    "${BOX[@]}" --obs "$FINE" --n-bins 16000 --reuse-het --out-dir "$S2" --out-config "configs/$HETCONF" \
    | grep -v "spin rejection" || { kill $SMI; exit 1; }
echo "=== build done after ${SECONDS}s; peak GPU so far $(sort -t, -k2 -n slurm/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.gpu.csv | tail -1)"

OBS=$(ls "$S2"/obs_*_het16000_withnoise.h5 | head -1)
python -u scripts/tmnre_joint.py --train-config train_smoke_stage2.yaml --datagen-config "$HETCONF" \
    --obs-path "$OBS" ${INIT[@]+"${INIT[@]}"} --n_rounds 1 smoke_stage2_${SRC}_${SET}_j${SLURM_JOB_ID} | grep -v "spin rejection\|\[MaskRejectSampler"
status=${PIPESTATUS[0]}
kill $SMI
echo "=== smoke exit $status after ${SECONDS}s; peak GPU $(sort -t, -k2 -n slurm/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.gpu.csv | tail -1)"
exit $status
