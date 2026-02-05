import pickle
import os
import random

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

def generate_obs_pairs_from_dir(data_dir, dataset_size=100_000) -> List[Tuple[Dict, Dict]]:
        obs_data = []

        for root, _, files in os.walk(data_dir):
            for f in files:
                file_path = os.path.join(root, f)
                with open(file_path, "rb") as pkl:
                    obs_data.extend(pickle.load(pkl))

        assert len(obs_data) >= 2, "Not enough data found to annotate."

        X = []

        for _ in range(dataset_size):
            pair = (random.choice(obs_data), random.choice(obs_data))
            X.append(pair)
        
        return X