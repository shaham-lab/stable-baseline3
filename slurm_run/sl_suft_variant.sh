#!/bin/bash
#SBATCH --job-name=sl_suft_variant
#SBATCH --partition=shaham-L4
#SBATCH --cpus-per-task=4
#SBATCH --mem=5G

# SUFT term variants of the short-long agents on one MuJoCo v5 environment, same as td3_sl_suft.sh / sac_sl_suft.sh
# except for the agent (first argument) and the python file (mujoco_suft_variants.py):
#   TD3SLQ1    TD3SL with the SUFT term on the first critic only:           (Q1 - Q1_old)^2
#   SACSLMin   SACSL with the SUFT term on the smaller of the two critics:  (min(Q1,Q2) - min(Q1_old,Q2_old))^2
#
# Usage: sbatch sl_suft_variant.sh <Agent> <Env> <short_buffer_size> <tf_lambda> <sampling_fraction> <batch_size> <train_freq> [run_number ...]
#        e.g. sbatch --export=ALL,TIMESTEPS=500000 sl_suft_variant.sh TD3SLQ1 Ant 500 1 0.5 256 1 1    (only run 1)
# Job arrays (comma separated lists), RUNS_PER_TASK, THREADS_PER_RUN and MAX_PARALLEL work as in td3_sl_suft.sh
# To submit everything use submit_td3_sac_sl_suft_variants_500k.sh

AGENT_NAME=$1
if [ "$AGENT_NAME" != TD3SLQ1 ] && [ "$AGENT_NAME" != SACSLMin ]; then
  echo "Unknown agent '$AGENT_NAME' (TD3SLQ1 or SACSLMin)" >&2
  exit 1
fi
shift
ENV_NAME=$1
SHORT_BUFFER_SIZE=$2
TF_LAMBDA=$3
SAMPLING_FRACTION=$4
BATCH_SIZE=$5
TRAIN_FREQ=$6
if [ -z "$ENV_NAME" ] || [ -z "$SHORT_BUFFER_SIZE" ] || [ -z "$TF_LAMBDA" ] || [ -z "$SAMPLING_FRACTION" ] || [ -z "$BATCH_SIZE" ] || [ -z "$TRAIN_FREQ" ]; then
  echo "Usage: sbatch sl_suft_variant.sh <Agent> <Env> <short_buffer_size> <tf_lambda> <sampling_fraction> <batch_size> <train_freq> [run_number ...]" >&2
  exit 1
fi
shift 6
RUNS=${*:-"$(seq -s " " 1 20)"}

# Job array with RUNS_PER_TASK set (the submit scripts set it): split the runs into chunks of RUNS_PER_TASK runs
# and give each array task one chunk; the chunk varies fastest in the task id
TASK_ID=$SLURM_ARRAY_TASK_ID
if [ -n "$SLURM_ARRAY_TASK_ID" ] && [ -n "$RUNS_PER_TASK" ]; then
  read -ra RUN_LIST <<< "$RUNS"
  N_CHUNKS=$(( (${#RUN_LIST[@]} + RUNS_PER_TASK - 1) / RUNS_PER_TASK ))
  RUNS="${RUN_LIST[*]:$((TASK_ID % N_CHUNKS * RUNS_PER_TASK)):RUNS_PER_TASK}"
  TASK_ID=$((TASK_ID / N_CHUNKS))
fi

# Job array: pick this task's combination from the comma separated lists
if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
  REST=$TASK_ID
  # pick <variable>: replace the comma separated list in <variable> by its element for this task
  pick() {
    local -n VALUE=$1
    local LIST
    IFS=',' read -ra LIST <<< "$VALUE"
    VALUE=${LIST[$((REST % ${#LIST[@]}))]}
    REST=$((REST / ${#LIST[@]}))
  }
  pick ENV_NAME
  pick TRAIN_FREQ
  pick BATCH_SIZE
  pick SAMPLING_FRACTION
  pick TF_LAMBDA
  pick SHORT_BUFFER_SIZE
  if [ "$REST" -ne 0 ]; then
    echo "Array task $SLURM_ARRAY_TASK_ID is past the last combination of the given lists" >&2
    exit 1
  fi
  echo "Array task $SLURM_ARRAY_TASK_ID: $AGENT_NAME, $ENV_NAME, short buffer $SHORT_BUFFER_SIZE, TF lambda $TF_LAMBDA, fraction $SAMPLING_FRACTION, batch $BATCH_SIZE, train_freq $TRAIN_FREQ, runs $RUNS"
elif [[ "$ENV_NAME$SHORT_BUFFER_SIZE$TF_LAMBDA$SAMPLING_FRACTION$BATCH_SIZE$TRAIN_FREQ" == *,* ]]; then
  echo "Comma separated lists are only allowed in a job array (sbatch --array=...)" >&2
  exit 1
fi

SB3_DIR=/home/dsi/fiskustal/talfiskus/stable-baselines3-new/stable-baseline3
PYTHON=~/miniconda3/envs/stable-baselines3-mujoco/bin/python

DEVICE="cpu"
RESULTS_DIR=$SB3_DIR/results/$AGENT_NAME
TIMESTEPS=${TIMESTEPS:-500000}  # sbatch --export=ALL,TIMESTEPS=<n> for another length
GYM_ENV_NAME="${ENV_NAME}-v5"
TOTAL_BUFFER_SIZE=1000000
LONG_BUFFER_SIZE=$((TOTAL_BUFFER_SIZE - SHORT_BUFFER_SIZE))

# One core per run: stop PyTorch / NumPy from spawning extra threads
export OMP_NUM_THREADS=${THREADS_PER_RUN:-1}
export MKL_NUM_THREADS=${THREADS_PER_RUN:-1}
export OPENBLAS_NUM_THREADS=${THREADS_PER_RUN:-1}
export PYTHONUNBUFFERED=1
# Import stable_baselines3 from this repo (mujoco_suft_variants.py appends the old repo to sys.path)
export PYTHONPATH="$SB3_DIR${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$RESULTS_DIR"
cd "$SB3_DIR/stable_baselines3" || exit 1

# Start the runs in the background, each with its own log file, at most MAX_PARALLEL at a time
# (one per allocated CPU core unless MAX_PARALLEL is set)
MAX_PARALLEL=${MAX_PARALLEL:-${SLURM_CPUS_PER_TASK:-5}}
PIDS=()
for RUN_NUMBER in $RUNS; do
  # Wait for a free slot before starting the next run
  while (( $(jobs -rp | wc -l) >= MAX_PARALLEL )); do wait -n; done
  LOG_FILE="$RESULTS_DIR/${GYM_ENV_NAME}_${AGENT_NAME}_suft_tf_lambda_${TF_LAMBDA}_timesteps_${TIMESTEPS}_short_buffer_${SHORT_BUFFER_SIZE}_long_buffer_${LONG_BUFFER_SIZE}_fraction_${SAMPLING_FRACTION}_batch_${BATCH_SIZE}_train_freq_${TRAIN_FREQ}_run_${RUN_NUMBER}.log"
  $PYTHON "$SB3_DIR/stable_baselines3/mujoco_suft_variants.py" "$DEVICE" "$TF_LAMBDA" "$AGENT_NAME" "$TIMESTEPS" "$RUN_NUMBER" "$GYM_ENV_NAME" "$LONG_BUFFER_SIZE" \
    "$BATCH_SIZE" "$TRAIN_FREQ" "$SHORT_BUFFER_SIZE" "$SAMPLING_FRACTION" \
    > "$LOG_FILE" 2>&1 &
  PIDS+=($!)
done

# Wait for all the runs (wait PID still returns the status of a run already reaped by wait -n); the job fails if any of them failed
STATUS=0
for PID in "${PIDS[@]}"; do
  wait "$PID" || STATUS=1
done
exit $STATUS
