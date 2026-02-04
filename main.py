from utils import setup_free_gpus
setup_free_gpus()

import os
from dotenv import load_dotenv
load_dotenv()
WORKING_DIR = os.environ.get("WORKING_DIR")

from llm.llm import LLMAnnotator
from llm.state_text_encoding import obs2text

if __name__ == "__main__":
    import minihack
    import gymnasium as gym

    llm = LLMAnnotator("allura-forge/Llama-3.3-8B-Instruct")
    X, y = llm.generate_preference_dataset(os.path.join(WORKING_DIR, "random-room"), dataset_size=64, task="navigation")

    for obs_pair, pref in zip(X, y):
        if y == 0:
            continue
        
        print(
            "STATE 1\n",
            obs2text(obs_pair[0], encode_map=True, encode_message=False, encode_stats=False),
            "\n\nSTATE 2\n",
            obs2text(obs_pair[1], encode_map=True, encode_message=False, encode_stats=False),
            "\n\nPREFERENCE:", pref
        )