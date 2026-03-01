#!/bin/bash

ENV=MiniHack-Room-Ultimate-15x15-v0
EXP=ultimate-15x15
STEPS=100000
EPISODES=100

for i in {1..10}; do
  echo "Iteration $i: training"

  python -m dataset_generation.train_minihack \
    --env=$ENV \
    --experiment=$EXP \
    --train_for_env_steps=$STEPS

  echo "Iteration $i: data collection"

  python -m dataset_generation.enjoy_minihack \
    --env=$ENV \
    --experiment=$EXP \
    --no_render \
    --max_num_episodes=$EPISODES \
    --training_iter=$((i * STEPS / 1000))k
done