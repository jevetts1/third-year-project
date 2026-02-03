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

def obs2text(obs) -> str:
    stats = obs["blstats"]
    message = obs["message"]

    message_text = "".join([chr(c) if c < 256 and c > 0 else "" for c in message])
    stats_text = ", ".join([f"{stat}: {value}" for stat, value in zip(STATS_DICT, stats)])

    output = f"State message: ```{message_text}```\n\nPlayer stats: ```{stats_text}```"
    print(output)
    return output

def obs_diff(obs1, obs2):
    pass


if __name__ == "__main__":
    import minihack
    import gymnasium as gym

    env = gym.make("MiniHack-Room-5x5-v0")
    obs, _ = env.reset()

    obs2text(obs)