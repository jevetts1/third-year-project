import pickle
import os
import random
import numpy as np

from typing import List, Tuple, Dict

STATS_DICT = [
    "x", 
    "y",
    "strength_percentage",
    "strength",
    "dexterity", 
    "constitution", 
    "intelligence", 
    "wisdom", 
    "charisma", 
    "score", 
    "hitpoints", 
    "max_hitpoints", 
    "depth", 
    "gold", 
    "energy", 
    "max_energy", 
    "armor_class", 
    "monster_level", 
    "experience_level", 
    "experience_points", 
    "time", 
    "hunger_state", 
    "carrying_capacity", 
    "dungeon_number", 
    "level_number"
]

def obs2text(
    obs,
    encode_message=True,
    encode_stats=True,
    encode_map=False,
    ) -> str:
    state_texts = []

    if encode_message: 
        message = obs["message"]
        message_text = "".join([chr(c) if c < 256 and c > 0 else "" for c in message])

        state_texts.append(f"State message: ```{message_text}```")

    if encode_stats:
        stats = obs["blstats"]
        stats_text = ", ".join([f"{stat}: {value}" for stat, value in zip(STATS_DICT, stats)])

        state_texts.append(f"Player stats: ```{stats_text}```")

    # Would it be better to calculate a distance metric instead of feeding the raw map?
    if encode_map:
        char_map = ""
        for row in obs["chars"]:
            buffer = ""
            for char in row:
                buffer += chr(char)
            
            # Remove any rows that only consist of spaces
            if set(buffer) != set(" "):
                char_map += buffer + "\n"
        
        state_texts.append(f"Map representation:\n```\n{char_map}```")

    final = "\n\n".join(state_texts)

    return final

def transform_blstats(blstats, keys=None):
    """Convert list of raw blstats into list from specified keys."""
    if keys is None:
        keys = STATS_DICT
    indices = [STATS_DICT.index(key) for key in keys]
    return np.array([blstats[index] for index in indices])

def transform_message(messages: List[List[int]]):
    """Convert messages in list of int format to text format in a numpy array."""
    return np.array(["".join([chr(c) for c in message if c != 0]) for message in messages])

def generate_obs_pairs_from_dir(data_dir, dataset_size=100_000) -> List[Tuple[Dict, Dict]]:
        transformed_obs_data = []

        for root, _, files in os.walk(data_dir):
            for f in files:
                file_path = os.path.join(root, f)
                with open(file_path, "rb") as pkl:
                    raw_observations = pickle.load(pkl)
                    transformed = [
                        {
                            "stats": transform_blstats(obs["blstats"]), 
                            "msg_str": transform_message(obs["message"])
                        }
                        for obs in raw_observations
                    ]
                    transformed_obs_data.extend(transformed)

        assert len(transformed_obs_data) >= 2, "Not enough data found to annotate."

        X = []

        for _ in range(dataset_size):
            pair = random.choice(transformed_obs_data), random.choice(transformed_obs_data)
            X.append({
                "stats_lists": [pair[0]["stats"], pair[1]["stats"]],
                "msg_strs": [pair[0]["msg_str"], pair[1]["msg_str"]],
            })
        
        return X