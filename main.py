from utils import setup_free_gpus
setup_free_gpus()

import os
from dotenv import load_dotenv
load_dotenv()
WORKING_DIR = os.environ.get("WORKING_DIR")

from llm.llm import LLMAnnotator
from dataset_generation.generate_dataset import generate_obs_pairs_from_dir, obs2text

if __name__ == "__main__":
    import minihack
    import gymnasium as gym

    data_dir = "5x5-room"

    X = generate_obs_pairs_from_dir(os.path.join(WORKING_DIR, data_dir), dataset_size=128)

    llm = LLMAnnotator("allura-forge/Llama-3.3-8B-Instruct")
    preferences = llm.annotate_pairs(X, batch_size=32, task="navigation")

    for obs_pair, pref in zip(X, preferences):
        if pref == 0:
            continue
        
        print(
            "STATE 1\n" + \
            obs2text(obs_pair[0], encode_map=True, encode_message=True, encode_stats=True) + \
            "\n\nSTATE 2\n" + \
            obs2text(obs_pair[1], encode_map=True, encode_message=True, encode_stats=True) + \
            "\n\nPREFERENCE:", pref,
            "=" * 100
        )