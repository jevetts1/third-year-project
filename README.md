# Dissertation: learning rewards from LLM preferences

My final-year dissertation project for Computer Science & AI at the University of Bath.

An LLM compares pairs of game observations and picks the one that better fits a goal, such as "maximise the score". A reward model learns from those choices. A reinforcement learning agent then trains in [MiniHack](https://github.com/facebookresearch/minihack) with the learned reward added to the game's own.

The method builds on [Motif](https://github.com/facebookresearch/motif).

## Pipeline

`main.py` runs four steps:

1. **Collect**: train a baseline agent and save its observations.
2. **Annotate**: ask an LLM which observation in each pair it prefers.
3. **Train the reward model** on those preferences.
4. **Train the final agent** with the learned and game rewards.

A rerun skips steps whose output already exists.

## Code

| Path | Contents |
|---|---|
| `dataset_generation/` | Saving observations and converting them to text |
| `llm/` | Prompts, LLM providers and pair annotation |
| `reward_model/` | Reward model and observation encoders |
| `scripts/` | MiniHack training and evaluation |
| `sample_factory/` | Modified copy of [Sample Factory](https://github.com/alex-petrenko/sample-factory) (MIT) |

Experiments with the Crafter environment are on the `crafter` and `crafter-diff-raw` branches.

## Running it

```sh
pip install -r requirements.txt
export WORKING_DIR=/path/to/output
export DEEPSEEK_API_KEY=...
python main.py
```

Set the environment, goal and reward weights in the `MotifConfig` at the bottom of `main.py`. Annotation can also use OpenAI or a local model.
