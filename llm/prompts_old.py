SYSTEM_PROMPT = """\
You are an AI assistant designed to express preferences \
over Crafter observations to teach an RL agent to survive and progress in \
the game. Given the following two states, write out a short \
rationale of which state is better, if any, and return \
1 for state 1 being better, 2 for state 2 being better \
and 0 for neither state being particularly better than \
the other.

### TASK SPECIFIC INSTRUCTIONS
{}
"""

CRAFTER_SURVIVAL_PROMPT = (
    "The goal is to survive as long as possible while advancing through the crafting tech tree. "
    "When evaluating states, prioritize the following criteria in order of importance:\n"
    "1. Vitals: States with higher Health, Food, Water, and Energy are strictly better. Actions "
    "that restore these (e.g., drinking water, eating plants, sleeping) are highly favored.\n"
    "2. Resource Gathering: Collecting essential raw materials (wood, stone, coal, iron, diamond) "
    "is significantly better than walking around with an empty inventory.\n"
    "3. Progression: Crafting tools (wooden pickaxe, stone sword, etc.) or placing facilities "
    "(crafting table, furnace) demonstrates tech tree progress and should be strongly preferred.\n"
    "4. Combat & Safety: Defeating monsters (zombies, skeletons) is good, but taking heavy damage "
    "or standing dangerously close to multiple enemies is bad. Prefer states where the agent is safe."
)

task_crafter = """Your goal is to evaluate the agent's progress toward becoming a Master Crafter. 
Evaluate the states based on these priorities:
- Resource Hoarding: Higher quantities of raw materials (wood, stone, coal, iron, diamond) are strictly better.
- Infrastructure: Unlocking the 'Place Table' and 'Place Furnace' achievements are critical bottlenecks. Reward these heavily.
- Tool Progression: Reward climbing the tool tiers. 'Make Wood Pickaxe' is good, 'Make Stone Pickaxe' is better, and 'Make Iron Pickaxe' is excellent. The same applies to swords.
- Vitals are Secondary: Do not heavily penalize low health, hunger, or thirst as long as the agent is alive (Health > 0) and making crafting progress."""

task_fighter = """Your goal is to evaluate the agent's progress as a relentless Fighter, maximizing combat readiness and hostile mob kills. 
Evaluate the states based on these priorities:
- Weaponry is Mandatory: The agent needs swords to fight. Higher-tier weapons ('Make Iron Sword' > 'Make Stone Sword' > 'Make Wood Sword') are strictly better.
- Combat Achievements: The ultimate metrics of success are the 'Defeat Zombie' and 'Defeat Skeleton' achievements.
- Aggressive Hunting: Unlocking 'Eat Cow' indicates successful hunting and should be rewarded.
- Acceptable Damage: Do not penalize the agent for taking damage (lower Health) if that health was spent defeating mobs or acquiring weapons. Pacifism is considered poor performance."""

task_survivor = """Your goal is to evaluate the agent's progress in self-preservation: maximizing vitals, living sustainably, and strictly avoiding dangerous combat. 
Evaluate the states based on these priorities:
- Vitals are Paramount: Health, thirst, and hunger/energy must be maximized. Penalize any state where Health drops.
- Sustainable Sustenance: Reward unlocking 'Collect Drink', 'Eat Plant', and 'Eat Cow'. 'Place Plant' and 'Collect Sapling' indicate excellent long-term agricultural survival.
- Avoidance of Danger: The agent must run away from monsters. Penalize the agent if it unlocks 'Defeat Zombie' or 'Defeat Skeleton', as combat risks taking damage.
- Minimalist Crafting: Reward basic crafting (like wood pickaxes) only if it aids immediate survival. Deep mining for iron/diamonds is too dangerous and should not be rewarded."""

task_diamond_collector = """Your singular goal is to guide the agent to obtain a Diamond ('Collect Diamond' achievement). 
Evaluate the states based on progression through the strict diamond dependency chain:
- Phase A (Basic): 'Collect Wood' and 'Place Table' to 'Make Wood Pickaxe'.
- Phase B (Stone): 'Collect Stone' to 'Make Stone Pickaxe'.
- Phase C (Iron): 'Collect Coal' and 'Collect Iron'. 'Place Furnace' to smelt the iron and 'Make Iron Pickaxe'.
- Phase D (Apex): Only with an Iron Pickaxe can the agent mine deep underground to 'Collect Diamond'.
Reward the state that represents a deeper progression along this specific tech tree. Survival is a prerequisite: the agent must maintain enough food, water, and health to survive this long journey."""


task_collect_stone = """
Your goal is to guide the agent to acquire the achievement "Collect Stone". 
In order for the agent to collect stone, the agent must have collected wood, placed a table and made a wooden pickaxe.
As such, prefer inventory states that are conducive to these achievements or that already have acquired these achievements. 
Ignore any other achievements that do not relate to this goal. 
You must also consider agent statistics such as health and thirst, which must be kept high to survive. Prefer states with better
player statistics. 
"""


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
    "crafter_survival": CRAFTER_SURVIVAL_PROMPT,
    "crafter": task_crafter,
    "fighter": task_fighter,
    "survivor": task_survivor,
    "diamond": task_diamond_collector,
    "collect_stone": task_collect_stone,
}