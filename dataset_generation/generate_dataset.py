import pickle
import os
import random
import numpy as np
from tqdm import tqdm

from typing import List, Tuple, Dict, Iterable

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

def transform_message(message: Iterable[int]):
    """Convert message in list of int format to string."""
    return "".join([chr(int(c)) for c in message if c != 0])

def generate_obs_pairs_from_dir(data_dir, dataset_size=80_000, blstats_keys=None) -> List[Dict]:
    raw_obs_pool = []

    for root, _, files in os.walk(data_dir):
        for f in files:
            file_path = os.path.join(root, f)

            # Open saved observations from data collection stage
            with open(file_path, "rb") as pkl:
                raw_observations = pickle.load(pkl)
                raw_obs_pool.extend(raw_observations)

    assert len(raw_obs_pool) >= 2, "Not enough data found to annotate."

    pairs = []

    for _ in tqdm(range(dataset_size), desc="Generating pairs"):
        obs_1 = random.choice(raw_obs_pool)
        obs_2 = random.choice(raw_obs_pool)
        
        pairs.append({
            "stats_lists": [
                transform_blstats(obs_1["blstats"], keys=blstats_keys), 
                transform_blstats(obs_2["blstats"], keys=blstats_keys)
            ],
            "message_lists": [
                obs_1["message"],
                obs_2["message"]
            ],
            "msg_strs": [
                transform_message(obs_1["message"]), 
                transform_message(obs_2["message"])
            ],
            
        })
    
    return pairs