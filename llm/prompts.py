SYSTEM_PROMPT = """\
You are an AI assistant designed to express preferences \
over changes in Crafter observations (state diffs) to teach an RL agent \
to survive and progress in the game. 

Instead of absolute inventories, you will be shown the difference (diff) \
between the current time step and the previous one. 
- A positive value (e.g., +1) means the agent gained a resource, acquired a tool, or unlocked an achievement.
- A negative value (e.g., -1) means the agent lost health, food, or a resource.
- A negative resource diff means the agent has used the resource to feed themselves or make a tool, so this isn't bad.
- Negative resource diffs should largely be ignored, focusing on positive diffs and achievement diffs.
- A value of 0 means no change occurred for that item.

Given the following two state diffs, write out a short \
rationale explaining which set of changes represents a better outcome \
for the agent, if any. Then, return \
1 for diff 1 being better, 2 for diff 2 being better, \
and 0 for neither diff being particularly better than the other.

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


task_collect_stone = """\
Your goal is to guide the agent to acquire the achievement "Collect Stone". 
In order for the agent to collect stone, it must first collect wood, place a table, and make a wooden pickaxe.

As such, prefer state diffs that show the agent actively acquiring these prerequisite items (e.g., +1 wood, +1 place_table, +1 wood_pickaxe) or finally collecting stone (+1 collect_stone). 
Ignore diffs involving items or achievements that do not relate to this specific goal. 

You must also consider agent survival statistics such as health, food, and drink. Prefer diffs that show an increase or maintenance of these stats, and heavily penalize diffs that show a decrease (e.g., -1 health), as the agent must survive long enough to mine the stone.
"""

task_collect_iron = """\
Your goal is to guide the agent to acquire the achievement "Collect Iron". 
In order for the agent to collect stone, it must first collect wood, place a table, make a wooden pickaxe, collect stone, make a stone pickaxe and then collect iron.

As such, prefer state diffs that show the agent actively acquiring these prerequisite items (e.g., +1 wood, +1 place_table, +1 wood_pickaxe) or finally collecting stone (+1 collect_stone). 
Ignore diffs involving items or achievements that do not relate to this specific goal. 

You must also consider agent survival statistics such as health, food, and drink. Prefer diffs that show an increase or maintenance of these stats, and heavily penalize diffs that show a decrease (e.g., -1 health), as the agent must survive long enough to mine the iron.
"""

task_collect_diamond= """\
Your goal is to guide the agent to acquire the achievement "Collect Diamond". To obtain this achievement, the agent must first:
1. Collect wood
2. Place table
3. Create wood pickaxe
4. Collect stone
5. Create stone pickaxe
6. Collect iron
7. Create iron pickaxe
8. Collect diamond

As such, prefer state diffs that show the agent actively acquiring prerequisite items or finally collecting diamond. 
Ignore diffs involving items or achievements that do not relate to this specific goal. 

You must also consider agent survival statistics such as health, food, and drink. Prefer diffs that show an increase or maintenance of these stats, and heavily penalize diffs that show a decrease (e.g., -1 health), as the agent must survive long enough to mine the diamond.
"""

task_kill_zombie = """\
Your goal is to guide the agent to acquire the achievement "Defeat Zombie". 
Combat in this environment is dangerous, but it is made significantly easier and safer if the agent is armed with a weapon.

As such, strongly prefer state diffs that show the agent acquiring a weapon (e.g., +1 wood_sword, +1 stone_sword, or +1 iron_sword) or successfully securing the kill (+1 defeat_zombie). 
Ignore diffs involving items or achievements that do not relate to combat preparation or this specific goal. 

You must also consider agent survival statistics such as health, food, and drink. Engaging zombies will likely cause the agent to take damage. Prefer diffs that show an increase or maintenance of survival stats. If a diff shows a loss of health (e.g., -1 health), it should be heavily penalized UNLESS it is directly accompanied by a successful zombie kill (+1 defeat_zombie) or the acquisition of a sword.
"""

task_completionist = """\
Your goal is to guide the agent to become an ultimate completionist, maximizing its overall score by acquiring ALL available achievements. Because some achievements require long, complex dependency chains, you must prioritize deeper, more difficult milestones while ensuring the agent sustains itself long enough to reach them.

Evaluate the state diffs based on these strict priorities:
- Deep Tech Tree Progression: Strongly prefer diffs that unlock advanced or terminal achievements (e.g., +1 collect_diamond, +1 defeat_skeleton, +1 make_iron_pickaxe, +1 place_furnace). These are significantly more valuable and difficult to obtain than early-game achievements (e.g., +1 collect_wood, +1 place_table).
- Survival as a Foundation: The agent cannot complete the tech tree if it starves or dies. Reward diffs that increase or maintain vitals (health, food, drink, energy). Heavily penalize diffs that show a decrease in health (e.g., -1 health) UNLESS the damage was a necessary trade-off accompanied by a difficult combat achievement (+1 defeat_zombie) or the acquisition of advanced resources.
- Continuous Accumulation: Any positive diff showing the acquisition of tools, weapons, or raw materials (+1 stone, +1 coal, +1 iron, +1 sword) is good, as continuous hoarding is necessary for later progression. 
- Sustainable Living: Actions that secure long-term survival, such as establishing food sources (+1 place_plant, +1 eat_cow) and resting (+1 wake_up), should be heavily favored, as they buy the agent the time required to safely mine deep underground.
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
    "collect_diamond": task_collect_diamond,
    "kill_zombie": task_kill_zombie,
    "completionist": task_completionist,
}