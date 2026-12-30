#!/bin/bash
# Submit the BASELINE (single buffer 1M, TF lambda 0) Rainbow Lite + CER / DER / ERE agents (new_agents_suft.sh) for the
# 47 Atari games that are not long, on the generic and L4-4h partitions (each task starts on whichever is free first).
# One job array per agent:
#
#   CER  RainbowLiteCER  latest CER_N_LATEST transitions in every batch, the rest by PER
#   DER  RainbowLiteDER  H1 (PER) + H2 budget 1M, DER_LAMBDA of each batch from H2
#   ERE  RainbowLiteERE  PER on the most recent transitions after every episode
#   All: Double DQN + n-step 3 + PER 0.5 + dueling
#
# Each array: 47 games * 4 runs = 188 tasks, ONE run per task (1 GPU, 1 CPU core, 55G)
# Total: 3 arrays * 188 tasks = 564 runs
# The tasks are ordered by run number then game (all the games of run 1 first)
# One email is sent to MAIL_USER when each job array has ended
#
# Usage:
#   ./submit_rainbow_lite_replay_baseline_other_games.sh                       the 3 job arrays
#   ./submit_rainbow_lite_replay_baseline_other_games.sh Alien Pong            only these games
#   ONLY="CER DER" ./submit_rainbow_lite_replay_baseline_other_games.sh        only these agents (CER, DER, ERE)
#   RUNS="1 2" ./submit_rainbow_lite_replay_baseline_other_games.sh            only these runs
#   ERE_CONTINUOUS=false ./submit_rainbow_lite_replay_baseline_other_games.sh  ERE updates only (paper), about as many updates as
#                                                                              Rainbow Lite (default true: twice as many)
#   CER_N_LATEST=1 / DER_LAMBDA=0.2                                            other method settings (default train_freq / 0.1)
#   MAIL_USER= ./submit_rainbow_lite_replay_baseline_other_games.sh            no email (default fiskust@biu.ac.il)
#   DRY_RUN=1 ./submit_rainbow_lite_replay_baseline_other_games.sh             print the sbatch commands and every task's run without submitting
# The task log is slurm-<job id>_<task id>.out and its first line names the task's run

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
read -ra RUN_LIST <<< "${RUNS:-1 2 3 4}"
read -ra AGENT_LIST <<< "${ONLY:-CER DER ERE}"
PARTITION=generic,L4-4h
MAIL_USER=${MAIL_USER-fiskust@biu.ac.il}
# Exported to the job script (sbatch passes the environment)
export CER_N_LATEST=${CER_N_LATEST:-train_freq}
export DER_LAMBDA=${DER_LAMBDA:-0.1}
export ERE_CONTINUOUS=${ERE_CONTINUOUS:-true}
# Baseline: TF lambda 0, no short term buffer (short buffer size and sampling fraction are not used)
HPARAMS=(0 0 0)
# One run per task: 1 CPU core and 55G (the 1M transitions peak at ~53.7GB)
MEM_GB=55

# The 57 games of the Atari benchmark without the 10 long ones
GAMES="Alien Amidar Assault Asterix Asteroids Atlantis BankHeist BeamRider Berzerk Bowling
Boxing Breakout Centipede ChopperCommand CrazyClimber DoubleDunk Enduro FishingDerby Freeway Frostbite
Gopher Gravitar Hero IceHockey Jamesbond Kangaroo Krull KungFuMaster MsPacman NameThisGame
Pong PrivateEye Qbert Riverraid RoadRunner Robotank Seaquest Skiing SpaceInvaders StarGunner
Surround TimePilot UpNDown Venture WizardOfWor YarsRevenge Zaxxon"

if [ $# -gt 0 ]; then
  read -ra GAME_LIST <<< "$*"
else
  read -ra GAME_LIST <<< "$(echo $GAMES)"
fi

# Check the agents before submitting anything
for AGENT in "${AGENT_LIST[@]}"; do
  case $AGENT in
    CER|DER|ERE) ;;
    *) echo "Unknown agent $AGENT (CER, DER, ERE)" >&2; exit 1 ;;
  esac
done

# Every (game, run) pair as <Game>:<run_number>, one per array task
RUN_PAIRS=()
for RUN_NUMBER in "${RUN_LIST[@]}"; do
  for GAME in "${GAME_LIST[@]}"; do
    RUN_PAIRS+=("$GAME:$RUN_NUMBER")
  done
done
N_TASKS=${#RUN_PAIRS[@]}

MAIL_ARGS=()
if [ -n "$MAIL_USER" ]; then
  MAIL_ARGS=(--mail-type=END --mail-user="$MAIL_USER")
fi

for AGENT in "${AGENT_LIST[@]}"; do
  AGENT_NAME=RainbowLite$AGENT
  JOB_NAME=rainbow_${AGENT,,}_base_other
  CMD=(sbatch --array="0-$((N_TASKS - 1))" --partition="$PARTITION" --job-name="$JOB_NAME" "${MAIL_ARGS[@]}"
       --gres=gpu:1 --cpus-per-task=1 --mem="${MEM_GB}G"
       "$SCRIPT_DIR/new_agents_suft.sh" "$AGENT_NAME" "${HPARAMS[@]}" "${RUN_PAIRS[@]}")
  if [ -n "$DRY_RUN" ]; then
    echo "$AGENT_NAME: ${CMD[*]:0:${#CMD[@]}-N_TASKS} <$N_TASKS runs>"
    for ((i = 0; i < N_TASKS; i++)); do
      echo "  task $i: ${RUN_PAIRS[$i]}"
    done
  else
    echo -n "$AGENT_NAME ($N_TASKS tasks): "
    "${CMD[@]}" || exit 1
  fi
done
