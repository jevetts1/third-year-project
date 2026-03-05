#!/bin/bash

ENV=MiniHack-River-Narrow-v0
EXP=river
STEPS=100000

for i in {1..10}; do
  echo "Iteration $i: training"

  python -m dataset_generation.train_minihack \
    --env=$ENV \
    --experiment=$EXP \
    --train_for_env_steps=$STEPS
done