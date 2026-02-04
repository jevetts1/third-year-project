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

def obs_diff(obs1, obs2):

    pass


if __name__ == "__main__":
    import minihack
    import gymnasium as gym

    env = gym.make("MiniHack-Room-5x5-v0")
    obs, _ = env.reset()

    out = obs2text(obs, encode_map=True)
    print(out)