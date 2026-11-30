#!/bin/bash
# Test suite on a Leonardo compute node (debug QoS, about a minute). Extra arguments go to pytest.
#   sbatch slurm/tests.sbatch
#   sbatch slurm/tests.sbatch test/test_bbhx_orbital_delay.py
# The job's exit code is pytest's: check with  sacct -j <jobid> --format=JobID,State,ExitCode
#SBATCH --job-name=tests
#SBATCH --account=Sis26_trotta
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

REPO=$SLURM_SUBMIT_DIR
cd "$REPO"
export PEMBHB_VENV=${PEMBHB_VENV:-$HOME/pembhb/.venv}
source "$REPO/activate_venv.sh"
export PYTHONPATH=$REPO/src
set -uo pipefail
mkdir -p "$PEMBHB_DATA_DIR/tmp"; export TMPDIR=$PEMBHB_DATA_DIR/tmp
echo "=== $(date -Is) $(hostname) git $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src scripts configs test || echo ' +uncommitted changes')"
python -c "import bbhx, lisatools, torch; print('bbhx', bbhx.__version__, 'lisatools', lisatools.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -m pytest -q -p no:cacheprovider "$@"
RC=$?
echo "=== $(date -Is) pytest exit code $RC"
exit $RC
