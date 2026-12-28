#!/bin/bash
# Short-long buffer SUFT runs with TF lambda 0.1 (SUFT term on the short term samples): 500K steps on Ant, HalfCheetah, Hopper and Walker2d,
# 20 runs each, one job array per agent:
#   ddpg_sl_suft.sh  DDPGSL, on shaham-L4-fast
#   td3_sl_suft.sh   TD3SL, on shaham-L4-fast
#   sac_sl_suft.sh   SACSL, on shaham-L40-fast
# Short term buffer 500 + long term buffer 999,500 (1M in total), sampling fraction 0.5, minibatch 256,
# train freq 1 (one gradient update per step), 10,000 warm-up steps of uniform random actions (set in mujoco_10M.py)
# One run per job (array task): 4 CPU cores, 5G RAM, no GPU (none is requested, the runs use the CPU)
# (4 environments x 20 runs = 80 jobs per agent, 240 jobs in total)
# RAM: measured peak of ~1.4G for a 500K step Ant run (~2.2G with the 1M buffer full), less for the other environments;
# Humanoid needs MEM_PER_RUN_GB=7
# One email is sent when each job array ends
# The TF lambda 0 counterpart (TD3 and SAC) is submit_td3_sac_sl_lambda0_500k.sh
#
# Usage:
#   ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh                        DDPG, TD3 and SAC, the 4 environments, runs 1-20
#   ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh Ant Hopper             only these environments
#   AGENTS="SAC" ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh           only this agent (default "TD3 SAC DDPG")
#   RUNS="1 2" ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh             only these runs
#   TIMESTEPS=1000000 ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh      another number of steps (default 500K)
#   SHORT_BUFFER_SIZE=1000 ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh another short term buffer size (default 500, long term = 1M - short)
#   TF_LAMBDA=1 ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh            another TF lambda (default 0.1)
#   CPUS_PER_RUN=1 ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh         CPU cores (and threads) per run (default 4)
#   MEM_PER_RUN_GB=7 ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh       RAM per run in GB (default 5)
#   PARALLEL=5 ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh             runs per job, all in parallel (default 1), the job asks for PARALLEL x the cores and RAM
#   DRY_RUN=1 ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh              print the sbatch commands and every task's runs without submitting
#   DDPG_PARTITION=shaham-L4 ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh   another partition for DDPG (default shaham-L4-fast)
#   TD3_PARTITION=shaham-L4 ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh    another partition for TD3 (default shaham-L4-fast)
#   SAC_PARTITION=shaham-L40 ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh   another partition for SAC (default shaham-L40-fast)
#   MAIL_USER=... ./submit_ddpg_td3_sac_sl_lambda0.1_500k.sh          another address for the end of array emails
# Logs: results/DDPGSL/, results/TD3SL/ and results/SACSL/..._tf_lambda_0.1_timesteps_500000_short_buffer_500_..._run_<n>.log

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
read -ra AGENT_LIST <<< "${AGENTS:-TD3 SAC DDPG}"
read -ra RUN_LIST <<< "${RUNS:-$(seq -s " " 1 20)}"
TIMESTEPS=${TIMESTEPS:-500000}
SHORT_BUFFER_SIZE=${SHORT_BUFFER_SIZE:-500}
TF_LAMBDA=${TF_LAMBDA:-0.1}
SAMPLING_FRACTION=0.5
BATCH_SIZE=256
TRAIN_FREQ=1

N_RUNS=${#RUN_LIST[@]}
PARALLEL=${PARALLEL:-1}
(( PARALLEL > N_RUNS )) && PARALLEL=$N_RUNS
N_CHUNKS=$(( (N_RUNS + PARALLEL - 1) / PARALLEL ))
CPUS_PER_RUN=${CPUS_PER_RUN:-4}
MEM_PER_RUN_GB=${MEM_PER_RUN_GB:-5}
DDPG_PARTITION=${DDPG_PARTITION:-shaham-L4-fast}
TD3_PARTITION=${TD3_PARTITION:-shaham-L4-fast}
SAC_PARTITION=${SAC_PARTITION:-shaham-L40-fast}
MAIL_USER=${MAIL_USER:-fiskust@biu.ac.il}

if [ $# -gt 0 ]; then
  read -ra ENV_LIST <<< "$*"
else
  ENV_LIST=(Ant HalfCheetah Hopper Walker2d)
fi
N_TASKS=$((N_CHUNKS * ${#ENV_LIST[@]}))

for AGENT in "${AGENT_LIST[@]}"; do
  if [ "$AGENT" != DDPG ] && [ "$AGENT" != TD3 ] && [ "$AGENT" != SAC ]; then
    echo "Unknown agent $AGENT (DDPG, TD3 or SAC)" >&2
    exit 1
  fi
done

csv() { local IFS=','; echo "$*"; }

for AGENT in "${AGENT_LIST[@]}"; do
  PARTITION_VAR=${AGENT}_PARTITION
  PARTITION=${!PARTITION_VAR}
  CMD=(sbatch --partition="$PARTITION" --array="0-$((N_TASKS - 1))" --job-name="${AGENT,,}_sl_l${TF_LAMBDA}_${TIMESTEPS}"
       --cpus-per-task="$((PARALLEL * CPUS_PER_RUN))" --mem="$((PARALLEL * MEM_PER_RUN_GB))G"
       --export="ALL,RUNS_PER_TASK=$PARALLEL,TIMESTEPS=$TIMESTEPS,THREADS_PER_RUN=$CPUS_PER_RUN"
       --mail-type=END --mail-user="$MAIL_USER"
       "$SCRIPT_DIR/${AGENT,,}_sl_suft.sh" "$(csv "${ENV_LIST[@]}")" "$SHORT_BUFFER_SIZE" "$TF_LAMBDA" "$SAMPLING_FRACTION"
       "$BATCH_SIZE" "$TRAIN_FREQ" "${RUN_LIST[@]}")
  if [ -n "$DRY_RUN" ]; then
    echo "${CMD[*]}"
    # Same decoding as the job scripts: the chunk of runs varies fastest, then the environment
    for ((TASK = 0; TASK < N_TASKS; TASK++)); do
      i=$((TASK % N_CHUNKS))
      echo "  task $TASK: ${AGENT}SL, ${ENV_LIST[$((TASK / N_CHUNKS))]}, runs ${RUN_LIST[*]:$((i * PARALLEL)):PARALLEL}"
    done
  else
    "${CMD[@]}"
  fi
done
