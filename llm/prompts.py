SYSTEM_PROMPT = """\
You are an AI assistant designed to express preferences \
over changes in MiniHack observations (state diffs) to teach an RL agent \
to survive and progress in the game. 

Instead of full absolute states, you will primarily be shown the difference (diff) \
between the current time step and the previous one for numerical stats (like hitpoints, score, or x/y coordinates). \
The 'message' field will show the absolute text message displayed to the agent at the current step.

- A positive value (e.g., +1) means an increase in that stat (e.g., gained health, increased score, or moved positively on the grid).
- A negative value (e.g., -1) means a decrease in that stat (e.g., lost health, or moved negatively on the grid).
- A value of 0 means no change occurred for that stat.

Given the following two sets of changes and messages, write out a short \
rationale explaining which outcome represents better progress or survival \
for the agent, if any. Then, return \
1 for diff 1 being better, 2 for diff 2 being better, \
and 0 for neither diff being particularly better than the other.

### TASK SPECIFIC INSTRUCTIONS
{}
"""

NAV_PROMPT = """\
The goal of navigation tasks is to move the agent `@` to the \
exit cell. The exit cell is marked as the character `>`. \
Thus, an agent that is closer to the `>` character is \
likely in a better position than one further away. That \
being said, intermediate tasks may be required before \
proceeding to the exit, so factor this into the preference. \
"""

RIVER_PROMPT = (
    "Prefer agents that interact with boulders; boulders are used to cross the river which is the goal. "
    "Agents that are pushing boulders should be favoured. " 
    "This is because the exit is over the river on the right side of the map. Boulders must be pushed "
    "this way to reach the exit. "
    "The river begins at X coordinate 44, so an agent with X coordinate 44 or higher is highly favoured. "
    "Otherwise, favour interactions with boulders AND higher X coordinates, with preference first for "
    "boulder interaction. "
)

ULTIMATE_PROMPT = (
    "The goal is to find the exit (a downward staircase) in a dark 15x15 room. "
    "To achieve this, the agent must systematically explore the unlit room, survive or defeat hostile monsters, "
    "and avoid hidden teleportation traps that disrupt exploration. "
    "When evaluating states, prioritize the following criteria: "
    "1. Survival: States with higher HP in the blstats are better. Messages indicating successful combat are good, while messages about taking damage are bad. "
    "2. Exploration: States that indicate the agent is successfully moving around the map (i.e. NOT 'It's solid stone.') are better. "
)

STATE_PROMPT = """\
Now, here are the states to express preference over:\n\n\
### STATE 1
{}

### STATE 2
{}

### INSTRUCTIONS
After your rationale, return your preference in the format \
(preference: <pref>) where <pref> is 0, 1, or 2.
"""

task_goals = {
    "river": RIVER_PROMPT,
    "ultimate": ULTIMATE_PROMPT,
    'score': "Prefer agents that maximize the score in the game, for instance by killing monsters.",
    'zeroknowledge': '',
    'combat': "Prefer agents that engage in combat, for instance by killing monsters. But never prefer agents that collect ANY gold or that go down the dungeon.",
    'gold': "Prefer agents that maximize their gold. But never prefer agents that maximize the score in other ways (e.g., by engaging in combat or killing monsters) or that go down the dungeon.",
    'stairs': "Prefer agents that go down the dungeon as much as possible. But never prefer agents that maximize the score (e.g., by engaging in combat) or that collect ANY gold.",
    'navigation': "Prefer agents that focus heavily on exploring the map and finding the exit to escape. But never prefer agents that waste time engaging in combat, fighting monsters, or gathering unnecessary items.",
    'survival': "Prefer agents that focus strictly on staying alive, for instance by maintaining high health, eating food, and actively running away from threats. But never prefer agents that engage in unnecessary combat, attack monsters, or take risks for points.",
}