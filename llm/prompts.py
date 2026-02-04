SYSTEM_PROMPT = """\
You are an AI assistant designed to express preferences \
over MiniHack observations to teach an RL agent to play \
the game. Given the following two states, write out a short \
rationale of which state is better, if any, and return \
1 for state 1 being better, 2 for state 2 being better \
and 0 for neither state being particularly better than \
the other.\

### TASK INSTRUCTIONS
{}
"""

NAV_PROMPT = """\
The goal of navigation tasks is to move the agent `@` to the \
exit cell. The exit cell is marked as the character `>`. \
Thus, an agent that is closer to the `>` character is \
likely in a better position than one further away. That \
being said, intermediate tasks may be required before \
proceeding to the exit, so factor this into the preference.
"""

STATE_PROMPT = """\
Here are the states to express preference over:\n\n\
### STATE 1
{}

### STATE 2
{}

### INSTRUCTIONS
After your rationale, return your preference in the format \
(preference: <pref>) where <pref> is 0, 1, or 2.
"""

# Make a prompt that provides the ascii representation of the map 
# and, tell the model what the goal is (for navigation) 
# Probably needs to be in the system prompt
# so for nav tasks, show the entire map as ascii (may be troublesome since
# llms can't see spacial, but we'll see)
# for task based tasks maybe don't show the map, (or do?) test both