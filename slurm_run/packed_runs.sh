#!/bin/bash
#SBATCH --job-name=packed_runs
#SBATCH --partition=shaham-L4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=220G

# Several runs on ONE GPU: each array task runs <runs_per_gpu> (Atari game, run number) pairs at the same time on the
# task's GPU, one CPU core and 55G each (submit with --cpus-per-task=<runs_per_gpu> --mem=<runs_per_gpu * 55>G).
# Every run is an unchanged existing job script (new_agents_suft.sh, EREandasingleotheragent.sh, ...) started with bash
# for a single <Game>:<run_number>, so the runs, the results and the log names are the same as in a one-run-per-GPU array.
# All the runs see the same GPU as cuda:0 (the job has one GPU).
#
# Usage: sbatch --array=0-<K> packed_runs.sh <runs_per_gpu> <job_script> <agent> <tf_lambda> <short_buffer_size> \
#               <sampling_fraction> <Game>:<run_number> [...]
#        array task i runs the pairs i * <runs_per_gpu> ... (i + 1) * <runs_per_gpu> - 1 (0-based)
# <job_script> must be an absolute path (Slurm runs a copy of this script from its spool directory)
# To submit use submit_packed_runs.sh

RUNS_PER_GPU=$1
JOB_SCRIPT=$2
if ! [[ $RUNS_PER_GPU =~ ^[1-9][0-9]*$ ]] || [[ $JOB_SCRIPT != /* ]] || [ ! -f "$JOB_SCRIPT" ] || [ $# -lt 7 ]; then
  echo "Usage: sbatch --array=... packed_runs.sh <runs_per_gpu> </abs/path/job_script.sh> <agent> <tf_lambda> <short_buffer_size> <sampling_fraction> <Game>:<run_number> [...]" >&2
  exit 1
fi
shift 2
RUN_ARGS=("$1" "$2" "$3" "$4")
shift 4
PAIRS=("$@")

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
FIRST=$((TASK_ID * RUNS_PER_GPU))
TASK_PAIRS=("${PAIRS[@]:FIRST:RUNS_PER_GPU}")
if [ ${#TASK_PAIRS[@]} -eq 0 ]; then
  echo "Array task $TASK_ID is past the last of the ${#PAIRS[@]} given <Game>:<run_number>" >&2
  exit 1
fi

echo "Array task $TASK_ID on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-?}: ${#TASK_PAIRS[@]} runs of $(basename "$JOB_SCRIPT") ${RUN_ARGS[*]}: ${TASK_PAIRS[*]}"

# Start every run in the background; the job script sees no array task id, so it runs the single pair it is given
PIDS=()
for PAIR in "${TASK_PAIRS[@]}"; do
  # pipefail: the subshell exits with the job script's status, not sed's
  (set -o pipefail; env -u SLURM_ARRAY_TASK_ID bash "$JOB_SCRIPT" "${RUN_ARGS[@]}" "$PAIR" 2>&1 | sed -u "s/^/[$PAIR] /") &
  PIDS+=($!)
done

# Wait for all of them; the task fails if any run failed
FAILED=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}"
  STATUS=$?
  echo "[${TASK_PAIRS[$i]}] finished $(date '+%F %T') with exit code $STATUS"
  [ "$STATUS" -ne 0 ] && FAILED=$((FAILED + 1))
done
if [ "$FAILED" -gt 0 ]; then
  echo "$FAILED of ${#TASK_PAIRS[@]} runs failed" >&2
  exit 1
fi
