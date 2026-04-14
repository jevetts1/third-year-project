import random
import json
import pickle
import numpy as np

# Define the keys based on the Crafter environment
INVENTORY_KEYS = [
    'health', 'food', 'drink', 'energy', 'sapling', 'wood', 'stone', 'coal', 'iron', 'diamond',
    'wood_pickaxe', 'stone_pickaxe', 'iron_pickaxe', 'wood_sword', 'stone_sword', 'iron_sword'
]

ACHIEVEMENT_KEYS = [
    'collect_coal', 'collect_diamond', 'collect_drink', 'collect_iron', 'collect_sapling', 'collect_stone', 'collect_wood',
    'defeat_skeleton', 'defeat_zombie', 'eat_cow', 'eat_plant', 'make_iron_pickaxe', 'make_iron_sword',
    'make_stone_pickaxe', 'make_stone_sword', 'make_wood_pickaxe', 'make_wood_sword', 'place_furnace',
    'place_plant', 'place_stone', 'place_table', 'wake_up'
]

# Define ranges for realistic generation
RANGES = {
    'health': (0, 9),
    'food': (0, 9),
    'drink': (0, 9),
    'energy': (0, 9),
    'sapling': (0, 9),
    'wood': (0, 9),
    'stone': (0, 9),
    'coal': (0, 9),
    'iron': (0, 9),
    'diamond': (0, 9),
    'wood_pickaxe': (0, 1),
    'stone_pickaxe': (0, 1),
    'iron_pickaxe': (0, 1),
    'wood_sword': (0, 1),
    'stone_sword': (0, 1),
    'iron_sword': (0, 1),
    # Achievements are counts, so 0 to a reasonable max
    'collect_coal': (0, 10),
    'collect_diamond': (0, 5),
    'collect_drink': (0, 10),
    'collect_iron': (0, 10),
    'collect_sapling': (0, 10),
    'collect_stone': (0, 20),
    'collect_wood': (0, 20),
    'defeat_skeleton': (0, 5),
    'defeat_zombie': (0, 5),
    'eat_cow': (0, 5),
    'eat_plant': (0, 10),
    'make_iron_pickaxe': (0, 1),
    'make_iron_sword': (0, 1),
    'make_stone_pickaxe': (0, 1),
    'make_stone_sword': (0, 1),
    'make_wood_pickaxe': (0, 1),
    'make_wood_sword': (0, 1),
    'place_furnace': (0, 1),
    'place_plant': (0, 5),
    'place_stone': (0, 10),
    'place_table': (0, 1),
    'wake_up': (0, 10),
}

def generate_random_inventory():
    """Generate a random inventory dict."""
    return {key: random.randint(*RANGES[key]) for key in INVENTORY_KEYS}

def generate_random_achievements():
    """Generate a random achievements dict."""
    return {key: random.randint(*RANGES[key]) for key in ACHIEVEMENT_KEYS}

def randomly_generate_dataset(num_pairs, seed=None, output_dir=None):
    """
    Generate a dataset of random observation pairs with good coverage of the observation space.

    Args:
        num_pairs (int): Number of observation pairs to generate.
        seed (int, optional): Random seed for reproducibility.
        output_dir (str, optional): If provided, save the dataset to obs_pairs.pkl in this dir.

    Returns:
        list: List of dicts, each containing 'obs' (list of two inventory dicts)
              and 'achievements' (list of two achievement dicts).
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    dataset = []
    for _ in range(num_pairs):
        obs1 = generate_random_inventory()
        obs2 = generate_random_inventory()
        ach1 = generate_random_achievements()
        ach2 = generate_random_achievements()
        
        pair = {
            'obs': [obs1, obs2],
            'achievements': [ach1, ach2]
        }
        dataset.append(pair)

    if output_dir:
        import os
        os.makedirs(output_dir, exist_ok=True)
        obs_pairs_path = os.path.join(output_dir, 'obs_pairs.pkl')
        with open(obs_pairs_path, 'wb') as f:
            pickle.dump(dataset, f)
        print(f"Dataset saved to {obs_pairs_path}")

    return dataset

if __name__ == "__main__":
    # Example usage
    dataset, prefs = randomly_generate_dataset(10, seed=42)
    print(f"Generated {len(dataset)} pairs")
    print(json.dumps(dataset[0], indent=2))
