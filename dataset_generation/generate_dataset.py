import pickle
import os
import random
from tqdm import tqdm

from typing import List, Dict

def generate_obs_pairs_from_dir(data_dir: str, dataset_size: int = 80_000) -> List[Dict]:
    raw_obs_pool = []

    for root, _, files in os.walk(data_dir):
        for f in files:
            if not f.endswith('.pkl'):
                continue
                
            file_path = os.path.join(root, f)

            # Open saved observations from the Crafter data collection stage
            with open(file_path, "rb") as pkl:
                raw_observations = pickle.load(pkl)
                raw_obs_pool.extend(raw_observations)

    assert len(raw_obs_pool) >= 2, "Not enough data found to annotate."

    pairs = []

    for _ in tqdm(range(dataset_size), desc="Generating pairs"):
        obs_1 = random.choice(raw_obs_pool)
        obs_2 = random.choice(raw_obs_pool)
        
        pairs.append({
            "obs": [
                obs_1.get("obs", {}), 
                obs_2.get("obs", {}), 
            ],
            "inventory_lists": [
                obs_1.get("inventory", {}), 
                obs_2.get("inventory", {})
            ],
            "achievements_lists": [
                obs_1.get("achievements", {}), 
                obs_2.get("achievements", {})
            ],
        })
    
    return pairs