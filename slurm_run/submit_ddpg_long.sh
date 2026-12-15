#!/bin/bash
# Long DDPG runs: 3M steps on Ant, Hopper and Walker2d, 20 runs each, two job arrays:
#   baseline  ddpg_baseline.sh  DDPG, a single 1M long term buffer, no SUFT term
#   SUFT      ddpg_sl_suft.sh   DDPGSL, short term buffer 500 + long term buffer 999,500 (1M in total),
#                               TF lambda 1 (SUFT term on the short term samples), sampling fraction 0.5
# Both: minibatch 256, train freq 1 (one gradient update per step), Gaussian exploration noise sigma 0.1
# after 10,000 warm-up steps of uniform random actions (set in mujoco_10M.py)
# The runs of each environment are split into chunks of PARALLEL runs (default 5), one array task per chunk,
# each task runs its chunk in parallel, one CPU core and 7G per run (3 environments x 4 chunks = 12 tasks per array)
# A 3M step run takes ~30 hours (~10 hours per 1M steps at one update per step)
#
# Usage:
#   ./submit_ddpg_long.sh                          baseline and SUFT, Ant Hopper Walker2d, runs 1-20
#   ./submit_ddpg_long.sh Hopper                   only these environments
#   RUNS="1 2" ./submit_ddpg_long.sh               only these runs
#   ARMS="suft" ./submit_ddpg_long.sh              only one of the arms (baseline, suft)
#   TIMESTEPS=5000000 ./submit_ddpg_long.sh        another number of steps (default 3M)
#   TIME=2-00:00:00 ./submit_ddpg_long.sh          a time limit per task (default: the partition's)
#   PARALLEL=10 ./submit_ddpg_long.sh              runs per array task, all in parallel (default 5)
#   DRY_RUN=1 ./submit_ddpg_long.sh                print the sbatch commands without submitting
#   PARTITION=L4-12h ./submit_ddpg_long.sh         another partition (default shaham-L4)
#   MAIL_USER=... ./submit_ddpg_long.sh            another address for the end of array email
# Logs: results/DDPG/..._timesteps_3000000_..._run_<n>.log and results/DDPGSL/..._timesteps_3000000_..._run_<n>.log

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
read -ra RUN_LIST <<< "${RUNS:-$(seq -s " " 1 10)}"
read -ra ARM_LIST <<< "${ARMS:-baseline suft}"
TIMESTEPS=${TIMESTEPS:-3000000}

BATCH_SIZE=256
TRAIN_FREQ=1
SHORT_BUFFER_SIZE=500
TF_LAMBDA=1
SAMPLING_FRACTION=0.5

N_RUNS=${#RUN_LIST[@]}
PARALLEL=${PARALLEL:-5}
(( PARALLEL > N_RUNS )) && PARALLEL=$N_RUNS
N_CHUNKS=$(( (N_RUNS + PARALLEL - 1) / PARALLEL ))
MEM_PER_RUN_GB=7
PARTITION=${PARTITION:-shaham-L4}
MAIL_USER=${MAIL_USER:-fiskust@biu.ac.il}

if [ $# -gt 0 ]; then
  read -ra ENV_LIST <<< "$*"
else
  ENV_LIST=(Ant Hopper Walker2d)
fi
N_TASKS=$((N_CHUNKS * ${#ENV_LIST[@]}))
csv() { local IFS=','; echo "$*"; }

for ARM in "${ARM_LIST[@]}"; do
  CMD=(sbatch --partition="$PARTITION" --array="0-$((N_TASKS - 1))"
       --cpus-per-task="$PARALLEL" --mem="$((PARALLEL * MEM_PER_RUN_GB))G"
       --export="ALL,RUNS_PER_TASK=$PARALLEL,TIMESTEPS=$TIMESTEPS"
       --mail-type=END --mail-user="$MAIL_USER")
  [ -n "$TIME" ] && CMD+=(--time="$TIME")
  case $ARM in
    baseline)
      CMD+=(--job-name="ddpg_base_long" "$SCRIPT_DIR/ddpg_baseline.sh"
            "$(csv "${ENV_LIST[@]}")" "$BATCH_SIZE" "$TRAIN_FREQ" "${RUN_LIST[@]}") ;;
    suft)
      CMD+=(--job-name="ddpg_suft_long" "$SCRIPT_DIR/ddpg_sl_suft.sh"
            "$(csv "${ENV_LIST[@]}")" "$SHORT_BUFFER_SIZE" "$TF_LAMBDA" "$SAMPLING_FRACTION" "$BATCH_SIZE" "$TRAIN_FREQ"
            "${RUN_LIST[@]}") ;;
    *)
      echo "Unknown arm $ARM (baseline or suft)" >&2
      exit 1 ;;
  esac
  if [ -n "$DRY_RUN" ]; then
    echo "${CMD[*]}"
    # Same decoding as the job scripts: the chunk of runs varies fastest, then the environment
    for ((TASK = 0; TASK < N_TASKS; TASK++)); do
      i=$((TASK % N_CHUNKS))
      echo "  $ARM task $TASK: ${ENV_LIST[$((TASK / N_CHUNKS))]}, runs ${RUN_LIST[*]:$((i * PARALLEL)):PARALLEL}"
    done
  else
    "${CMD[@]}"
  fi
done
