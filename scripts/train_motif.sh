python -m dataset_generation.train_minihack \
    --env=MiniHack-Room-Ultimate-15x15-v0 \ 
    --experiment=ultimate-with-reward \
    --train_for_env_steps=1000000 \
    --use_reward_model \
    --reward_model_path=ultimate-15x15_annotated_llm \
    --blstats_keys hitpoints score level_number