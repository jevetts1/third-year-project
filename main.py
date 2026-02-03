from utils import setup_free_gpus
setup_free_gpus()

import os
os.environ['HF_HOME'] = "/mnt/fast1/je688"
os.environ['DEFAULT_TRAIN_DIR'] = "/mnt/fast1/je688/train_dir"

from llm.llm import LLMAnnotator

if __name__ == "__main__":
    import minihack
    import gymnasium as gym

    env = gym.make("MiniHack-Room-5x5-v0")
    obs1, _ = env.reset()
    obs2, _ = env.reset()

    llm = LLMAnnotator("allura-forge/Llama-3.3-8B-Instruct")
    annotated = llm.annotate_pairs([(obs1, obs2)])
    print(annotated)