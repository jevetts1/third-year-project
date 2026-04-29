import gymnasium as gym
import minihack
import wandb
import numpy as np
from collections import deque
from dataset_generation.custom_envs import EpisodicStatsWrapper

def make_env(env_name):
    def thunk():
        env = gym.make(env_name, observation_keys=("blstats",))
        env = EpisodicStatsWrapper(env)
        return env
    return thunk

def run_parallel_eval(env_name="MiniHack-Room-Ultimate-15x15-v0", total_steps=10_000_000, num_envs=24, iter_=1):
    wandb.init(
        project="motif-minihack", 
        name=f"parallel_random_{env_name}_{iter_}",
        config={"env": env_name, "total_steps": total_steps, "num_envs": num_envs}
    )

    envs = gym.vector.AsyncVectorEnv([make_env(env_name) for _ in range(num_envs)])
    obs, info = envs.reset()

    recent_returns = deque(maxlen=100)
    recent_scores = deque(maxlen=100)
    recent_hitpoints = deque(maxlen=100)

    episodes_completed = 0
    global_step = 0
    log_interval = 10_000 

    print(f"Starting parallel evaluation for {total_steps} steps across {num_envs} workers...")

    while global_step < total_steps:
        actions = envs.action_space.sample()
        
        obs, rewards, terminated, truncated, infos = envs.step(actions)
        
        global_step += num_envs

        if "final_info" in infos:
            for is_terminal, final_info in zip(infos.get("_final_info", []), infos.get("final_info", [])):
                if is_terminal and final_info is not None:
                    extra_stats = final_info.get("episode_extra_stats", {})
                    
                    recent_returns.append(extra_stats.get("extrinsic_episode_return", 0))
                    recent_scores.append(extra_stats.get("final_score", 0))
                    recent_hitpoints.append(extra_stats.get("final_hitpoints", 0))
                    
                    episodes_completed += 1

        if global_step % log_interval < num_envs and len(recent_returns) > 0:
            wandb.log({
                "global_step": global_step,
                "reward/reward": np.mean(recent_returns),
                "policy_stats/avg_final_score": np.mean(recent_scores),
                "policy_stats/avg_final_hitpoints": np.mean(recent_hitpoints),
            })

    envs.close()
    wandb.finish()
    
    print(f"Finished {episodes_completed} episodes. Data synced to W&B.")

if __name__ == "__main__":
    for i in range(3):
        run_parallel_eval(iter_=i)