import random
import json
import pickle
import numpy as np

# --- 1. Split Inventory into Resources and Tools ---
RESOURCE_KEYS = [
    'health', 'food', 'drink', 'energy', 'sapling', 'wood', 'stone', 'coal', 'iron', 'diamond'
]

TOOL_KEYS = [
    'wood_pickaxe', 'stone_pickaxe', 'iron_pickaxe', 'wood_sword', 'stone_sword', 'iron_sword'
]

# We keep a combined list for easy iteration when printing/formatting
INVENTORY_KEYS = RESOURCE_KEYS + TOOL_KEYS

ACHIEVEMENT_KEYS = [
    'collect_coal', 'collect_diamond', 'collect_drink', 'collect_iron', 'collect_sapling', 'collect_stone', 'collect_wood',
    'defeat_skeleton', 'defeat_zombie', 'eat_cow', 'eat_plant', 'make_iron_pickaxe', 'make_iron_sword',
    'make_stone_pickaxe', 'make_stone_sword', 'make_wood_pickaxe', 'make_wood_sword', 'place_furnace',
    'place_plant', 'place_stone', 'place_table', 'wake_up'
]

# --- 2. Diff Generation Probabilities ---

# Resources can go up or down.
RES_DIFF_CHOICES = [-2, -1, 0, 1, 2]
RES_DIFF_WEIGHTS = [0.015, 0.05, 0.87, 0.05, 0.015]

# Tools STRICTLY go up by 1 (or stay 0). Crafting a tool is an event, so +1 is slightly rare.
TOOL_DIFF_CHOICES = [0, 1]
TOOL_DIFF_WEIGHTS = [0.95, 0.05]

# Achievements strictly go UP (0, +1, or +2).
ACH_DIFF_CHOICES = [0, 1, 2]
ACH_DIFF_WEIGHTS = [0.87, 0.10, 0.03]


def generate_diff_inventory():
    """Generate a sparse diff vector handling resources and tools differently."""
    diff = {}
    
    # 1. Generate Resource Diffs
    for key in RESOURCE_KEYS:
        diff[key] = random.choices(RES_DIFF_CHOICES, weights=RES_DIFF_WEIGHTS, k=1)[0]
        
    # 2. Generate Tool Diffs (Strictly 0 or +1)
    for key in TOOL_KEYS:
        diff[key] = random.choices(TOOL_DIFF_CHOICES, weights=TOOL_DIFF_WEIGHTS, k=1)[0]
        
    return diff

def generate_diff_achievements():
    """Generate a sparse diff vector for achievements."""
    return {key: random.choices(ACH_DIFF_CHOICES, weights=ACH_DIFF_WEIGHTS, k=1)[0] for key in ACHIEVEMENT_KEYS}

def randomly_generate_dataset(num_pairs, seed=None, output_dir=None):
    """
    Generate a dataset of random observation diff pairs.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    dataset = []
    for _ in range(num_pairs):
        # Generate two completely unrelated sparse diffs
        inv_diff_1 = generate_diff_inventory()
        inv_diff_2 = generate_diff_inventory()
        
        ach_diff_1 = generate_diff_achievements()
        ach_diff_2 = generate_diff_achievements()
        
        # Wrapped in nested lists to simulate the sequence extraction logic
        pair = {
            'obs': [[inv_diff_1], [inv_diff_2]],
            'inventory_lists': [[inv_diff_1], [inv_diff_2]],
            'achievements_lists': [[ach_diff_1], [ach_diff_2]]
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
    dataset = randomly_generate_dataset(10)
    print(f"Generated {len(dataset)} diff pairs\n")

    print(dataset[0])