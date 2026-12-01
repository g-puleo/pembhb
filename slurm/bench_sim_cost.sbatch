#!/bin/bash
# Cost of one round-trip simulation against the lookback and the window length (scripts/bench_sim_cost.py),
# alone on one GPU of Leonardo Booster (¼ node). Debug QoS, a few minutes.
# Argument: [datagen config]   (default: the stage-2 logMc5.25 config; its heterodyne file must be under $PEMBHB_DATA_DIR)
# e.g.  sbatch slurm/bench_sim_cost.sbatch
# Outputs: slurm/logs/bench_sim_<jobid>.{out,err}, slurm/logs/bench_sim_<jobid>/{table.json,gpu.csv}
#SBATCH --job-name=bench_sim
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

CONF=${1:-datagen_stage2_logMc5.25_delayfix_r5_het.yaml}
JOBDIR=$REPO/slurm/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}
mkdir -p "$JOBDIR"

echo "=== job $SLURM_JOB_ID on $(hostname) at $(date -Is) ==="
echo "git : $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src scripts configs || echo ' +uncommitted changes')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -lms 500 > "$JOBDIR/gpu.csv" &
SMI=$!

python -u scripts/bench_sim_cost.py --datagen-config "$CONF" --out "$JOBDIR/table.json"
status=$?

kill $SMI 2>/dev/null
echo "=== exit status $status at $(date -Is) (elapsed ${SECONDS}s) ==="
echo "peak GPU memory (whole device, all settings): $(awk -F', ' 'NR>1 {gsub(/ MiB/,"",$3); if ($3>m) m=$3} END {print m+0}' "$JOBDIR/gpu.csv") MiB"
exit $status
