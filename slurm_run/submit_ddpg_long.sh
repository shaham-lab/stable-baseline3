#!/bin/bash
# Long DDPG SUFT runs: 3M steps on Ant, Hopper and Walker2d, 10 runs each, one job array:
#   ddpg_sl_suft.sh   DDPGSL, short term buffer 1,000 + long term buffer 999,000 (1M in total),
#                     TF lambda 1 (SUFT term on the short term samples), sampling fraction 0.5
# Minibatch 256, train freq 1 (one gradient update per step), Gaussian exploration noise sigma 0.1
# after 10,000 warm-up steps of uniform random actions (set in mujoco_10M.py)
# The runs of each environment are split into chunks of PARALLEL runs (default 5), one array task per chunk,
# each task runs its chunk in parallel, one CPU core and 7G per run (3 environments x 2 chunks = 6 tasks)
# A 3M step run takes ~30 hours (~10 hours per 1M steps at one update per step)
# The baseline (DDPG, a single 1M long term buffer, no SUFT term) is submitted by submit_ddpg_baseline_long.sh
#
# Usage:
#   ./submit_ddpg_long.sh                          Ant Hopper Walker2d, runs 1-10
#   ./submit_ddpg_long.sh Hopper                   only these environments
#   RUNS="1 2" ./submit_ddpg_long.sh               only these runs
#   TIMESTEPS=5000000 ./submit_ddpg_long.sh        another number of steps (default 3M)
#   SHORT_BUFFER_SIZE=500 ./submit_ddpg_long.sh    another short term buffer size (default 1000, long term = 1M - short)
#   TIME=2-00:00:00 ./submit_ddpg_long.sh          a time limit per task (default: the partition's)
#   PARALLEL=10 ./submit_ddpg_long.sh              runs per array task, all in parallel (default 5)
#   DRY_RUN=1 ./submit_ddpg_long.sh                print the sbatch command without submitting
#   PARTITION=shaham-L4 ./submit_ddpg_long.sh      another partition (default shaham-L40-fast)
#   MAIL_USER=... ./submit_ddpg_long.sh            another address for the end of array email
# Logs: results/DDPGSL/..._timesteps_3000000_..._run_<n>.log

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
read -ra RUN_LIST <<< "${RUNS:-$(seq -s " " 1 10)}"
TIMESTEPS=${TIMESTEPS:-10000000}

BATCH_SIZE=256
TRAIN_FREQ=1
SHORT_BUFFER_SIZE=${SHORT_BUFFER_SIZE:-500}
TF_LAMBDA=1
SAMPLING_FRACTION=0.5

N_RUNS=${#RUN_LIST[@]}
PARALLEL=${PARALLEL:-5}
(( PARALLEL > N_RUNS )) && PARALLEL=$N_RUNS
N_CHUNKS=$(( (N_RUNS + PARALLEL - 1) / PARALLEL ))
MEM_PER_RUN_GB=7
PARTITION=${PARTITION:-shaham-L40-fast}
MAIL_USER=${MAIL_USER:-fiskust@biu.ac.il}

if [ $# -gt 0 ]; then
  read -ra ENV_LIST <<< "$*"
else
  ENV_LIST=(Humanoid)
fi
N_TASKS=$((N_CHUNKS * ${#ENV_LIST[@]}))
csv() { local IFS=','; echo "$*"; }

CMD=(sbatch --partition="$PARTITION" --array="0-$((N_TASKS - 1))"
     --cpus-per-task="$PARALLEL" --mem="$((PARALLEL * MEM_PER_RUN_GB))G"
     --export="ALL,RUNS_PER_TASK=$PARALLEL,TIMESTEPS=$TIMESTEPS"
     --mail-type=END --mail-user="$MAIL_USER")
[ -n "$TIME" ] && CMD+=(--time="$TIME")
CMD+=(--job-name="ddpg_suft_long" "$SCRIPT_DIR/ddpg_sl_suft.sh"
      "$(csv "${ENV_LIST[@]}")" "$SHORT_BUFFER_SIZE" "$TF_LAMBDA" "$SAMPLING_FRACTION" "$BATCH_SIZE" "$TRAIN_FREQ"
      "${RUN_LIST[@]}")

if [ -n "$DRY_RUN" ]; then
  echo "${CMD[*]}"
  # Same decoding as the job script: the chunk of runs varies fastest, then the environment
  for ((TASK = 0; TASK < N_TASKS; TASK++)); do
    i=$((TASK % N_CHUNKS))
    echo "  task $TASK: ${ENV_LIST[$((TASK / N_CHUNKS))]}, runs ${RUN_LIST[*]:$((i * PARALLEL)):PARALLEL}"
  done
else
  "${CMD[@]}"
fi
