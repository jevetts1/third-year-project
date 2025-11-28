## 18/11/2025

Starting work on learning more detail on the system, and finding a suitable simpler environment

Some potential environments
- babyAI and BabyAI-text
    - takes natural language input as a task and fulfills in the environment
    - replace the "human in the loop" with llm
- minigrid environment - parameterizable as to adjust difficulty
- crafter
    - similar to nethack but simplified 
    - challenges - generating the dataset $D$ to be annotated for skill reward design
        - randomly generate samples?
    - positives - super fast - a billion steps in under an hour on a single GPU
    - inspired by nethack
    - lends itself well to skill hierarchies
    - has open ai gym 
    - has built in textual environment description

Installed crafter: had to use CMD instead of PS and set environment variable `set PYTHONUTF8=1` before pip install.

## 19/11/2025

Looking into minihack
- Seems to be much more configurable than crafter - can range from super rich levels like nethack to simple rooms
- this requires manual configuration though, might be hard to learn the language required to make the `des-file`
    - they provide a level generator wrapper 

For Motif, they generate $\mathcal{D}$ using the NLE RL baseline agent, collecting episodes every 100 million steps
- this number should be lower in a less complex environment

crafter
- can train a PPO agent for a few million steps to collect the dataset $\mathcal{D}$
- can record myself playing for an hour to generate richer data, for example collecting diamonds, which the crafter paper shows the PPO agent was not successful in doing

## 20/11/2025

Gaining better understand of Motif and MaestroMotif:

1. Generate dataset $\mathcal{D}$.
    - This involves training an agent (e.g. PPO) on the environment and collecting episodes from it.
    - In the case of crafter, using a simple algorithm like PPO likely won't result in a comprehensive dataset, so human play can be used to augment it.
2. Generate LLM preferences over $\mathcal{D}$.
    - This step generates a new dataset $\mathcal{D}_{\text{pref}}$ that a reward model is trained on.
3. Train reward model $r_\phi$. 
    - Given two state inputs and the LLM preference between them, the loss has three components:
        1. If state 1 is preferred, maximise the reward for state 1 over state 2.
        2. If state 1 is preferred, maximise the reward for state 2 over state 1.
        3. If no state is preferred, minimise the difference between the two.
    - The reward models correspond to each skill.
4. Create intrinsic reward model $r_{\text{int}}$.
    - This is a function of $r_\phi$ that scales rewards based on number of interactions with the observation.
    - It also has a $\mathbb{1}[r_\phi>\epsilon]$ "gatekeeper", which requires $r_\phi$ to output a value larger than some $\epsilon$ to reduce noise in rewards resulting from noisy LLM preferences.
5. Generate skill initiation and termination functions using LLM.
    - The LLM produces code that initiates and terminates each separate skill. This is based on the prompt and the skill descriptors designed by the researchers.
6. Generate skill policy using LLM.
    - The LLM also codes a policy over the skills that selects the skill at training time. This policy takes observations, current skill and other parameters to select the appropriate skill, as determined by the LLMs code.
7. RL training.
    - In this step the RL agent is finally trained, with the LLM policy selecting the skill at any given time. 
    - In the paper, the authors use a one hot vector as input to the agent's network to tell it which skill to use. 
    - The corresponding reward function is used to reward the skill selected by the LLM policy.

Once this process is complete, the designer can input a natural language description of a task they wish to carry out and the LLM will code a new policy to select between the trained skills to carry out the task.