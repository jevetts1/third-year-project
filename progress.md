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