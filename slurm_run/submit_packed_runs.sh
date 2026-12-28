#!/bin/bash
# Submit (part of) a one-run-per-GPU job array again as ONE packed job array: <runs_per_gpu> runs per GPU (packed_runs.sh)
#
# The runs are named by the task ids of the original array (submit_new_agents_shaham.sh /
# submit_EREandasingleotheragent.sh order: run 1..4, then the 57 games), e.g. the pending tasks 109-227 of a der_sl array.
#
# Usage: ./submit_packed_runs.sh <job_name> <job_script> <agent> <tf_lambda> <short_buffer_size> <sampling_fraction> <task_ids>
#        <job_script>: new_agents_suft.sh, EREandasingleotheragent.sh (in this directory) or an absolute path
#        <task_ids>:   Slurm array style ids of the original array, e.g. 109-227 or 0-227 or 3,7,10-20
#   e.g. ./submit_packed_runs.sh der_sl new_agents_suft.sh DQNSLDER 1 4000 0.5 109-227
#        ./submit_packed_runs.sh ere_single EREandasingleotheragent.sh DQNERE 0 0 0 0-227
#   RUNS_PER_GPU=4 (default 4), MEM_PER_RUN_GB=55, PARTITION=shaham-L4, MAIL_USER=fiskust@biu.ac.il (empty: no email)
#   DRY_RUN=1: print the sbatch command and every array task's runs without submitting
# The task log is slurm-<job id>_<task id>.out, every line starts with the run's [<Game>:<run_number>]

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [ $# -ne 7 ]; then
  sed -n '2,15p' "$0" >&2
  exit 1
fi
JOB_NAME=$1
JOB_SCRIPT=$2
RUN_ARGS=("$3" "$4" "$5" "$6")
TASK_IDS=$7
[[ $JOB_SCRIPT != /* ]] && JOB_SCRIPT="$SCRIPT_DIR/$JOB_SCRIPT"
if [ ! -f "$JOB_SCRIPT" ]; then
  echo "No job script $JOB_SCRIPT" >&2
  exit 1
fi
RUNS_PER_GPU=${RUNS_PER_GPU:-4}
MEM_PER_RUN_GB=${MEM_PER_RUN_GB:-55}
PARTITION=${PARTITION:-shaham-L4}
MAIL_USER=${MAIL_USER-fiskust@biu.ac.il}

# The original array order: run number, then game (same as submit_new_agents_shaham.sh / submit_EREandasingleotheragent.sh)
GAMES="Alien Amidar Assault Asterix Asteroids Atlantis BankHeist BeamRider Berzerk Bowling
Boxing Breakout Centipede ChopperCommand CrazyClimber DoubleDunk Enduro FishingDerby Freeway Frostbite
Gopher Gravitar Hero IceHockey Jamesbond Kangaroo Krull KungFuMaster MsPacman NameThisGame
Pong PrivateEye Qbert Riverraid RoadRunner Robotank Seaquest Skiing SpaceInvaders StarGunner
Surround TimePilot UpNDown Venture WizardOfWor YarsRevenge Zaxxon
Tennis MontezumaRevenge Pitfall Solaris Tutankham DemonAttack Defender VideoPinball BattleZone Phoenix"
read -ra GAME_LIST <<< "$(echo $GAMES)"
ALL_PAIRS=()
for RUN_NUMBER in 1 2 3 4; do
  for GAME in "${GAME_LIST[@]}"; do
    ALL_PAIRS+=("$GAME:$RUN_NUMBER")
  done
done

# Task ids (e.g. 3,7,10-20) -> the runs
PAIRS=()
IFS=',' read -ra RANGES <<< "$TASK_IDS"
for RANGE in "${RANGES[@]}"; do
  if [[ $RANGE =~ ^([0-9]+)-([0-9]+)$ ]]; then
    FROM=${BASH_REMATCH[1]}; TO=${BASH_REMATCH[2]}
  elif [[ $RANGE =~ ^[0-9]+$ ]]; then
    FROM=$RANGE; TO=$RANGE
  else
    echo "Bad task ids '$TASK_IDS'" >&2
    exit 1
  fi
  for ((i = FROM; i <= TO; i++)); do
    if [ "$i" -ge ${#ALL_PAIRS[@]} ]; then
      echo "Task id $i is past the last task (${#ALL_PAIRS[@]} - 1)" >&2
      exit 1
    fi
    PAIRS+=("${ALL_PAIRS[$i]}")
  done
done
N_RUNS=${#PAIRS[@]}
N_TASKS=$(((N_RUNS + RUNS_PER_GPU - 1) / RUNS_PER_GPU))

MAIL_ARGS=()
if [ -n "$MAIL_USER" ]; then
  MAIL_ARGS=(--mail-type=END --mail-user="$MAIL_USER")
fi
CMD=(sbatch --array="0-$((N_TASKS - 1))" --partition="$PARTITION" --job-name="$JOB_NAME" "${MAIL_ARGS[@]}"
     --gres=gpu:1 --cpus-per-task="$RUNS_PER_GPU" --mem="$((RUNS_PER_GPU * MEM_PER_RUN_GB))G"
     "$SCRIPT_DIR/packed_runs.sh" "$RUNS_PER_GPU" "$JOB_SCRIPT" "${RUN_ARGS[@]}" "${PAIRS[@]}")
if [ -n "$DRY_RUN" ]; then
  echo "$JOB_NAME: ${CMD[*]:0:${#CMD[@]}-N_RUNS} <$N_RUNS runs>"
  for ((t = 0; t < N_TASKS; t++)); do
    echo "  task $t: ${PAIRS[*]:t*RUNS_PER_GPU:RUNS_PER_GPU}"
  done
else
  echo -n "$JOB_NAME ($N_RUNS runs, $N_TASKS tasks of $RUNS_PER_GPU): "
  "${CMD[@]}"
fi
