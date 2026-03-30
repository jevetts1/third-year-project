from typing import Dict

def obs2text(
    obs: Dict,
    encode_inventory: bool = True,
    encode_achievements: bool = True,
) -> str:
    """
    Converts a Crafter observation/info dictionary into a text prompt for the LLM.
    """
    state_texts = []

    if encode_inventory and "inventory" in obs:
        inv = obs["inventory"]
        # Format the inventory dictionary into a readable string (e.g. "wood: 2, stone: 0")
        if isinstance(inv, dict):
            inv_text = ", ".join([f"{k}: {v}" for k, v in inv.items()])
        else:
            inv_text = str(inv)
            
        state_texts.append(f"Player inventory: ```{inv_text}```")

    if encode_achievements and "achievements" in obs:
        ach = obs["achievements"]
        # Format the achievements dictionary into a readable string
        if isinstance(ach, dict):
            ach_text = ", ".join([f"{k}: {v}" for k, v in ach.items()])
        else:
            ach_text = str(ach)
            
        state_texts.append(f"Player achievements: ```{ach_text}```")

    final = "\n\n".join(state_texts)

    return final