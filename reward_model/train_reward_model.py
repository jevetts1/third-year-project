import sys
import os
import argparse
import pickle
import torch
from torch import nn
import torch.nn.functional as F
from torch.optim import Adam
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from dotenv import load_dotenv

load_dotenv()
WORKING_DIR = os.environ.get("WORKING_DIR", "./")

import gymnasium as gym

# Import the new Crafter specific encoder
from reward_model.reward_encoder import CrafterRewardEncoder
from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from utils import setup_free_gpus


def add_extra_params(parser):
    parser.set_defaults(
        batch_size=32,
    )
    parser.add_argument("--data_dir", type=str, default="crafter_annotated_llm", help="Directory containing obs_pairs.pkl and preferences.npy.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")

    return parser


def parse_args(argv=None, evaluation=False):
    parser, _ = parse_sf_args(argv=argv, evaluation=evaluation)
    add_extra_params(parser)
    final_cfg = parse_full_cfg(parser, argv)

    return final_cfg


def collect_train_norm_quantiles(cfg, reward_model, obs_pairs):
    reward_model.eval()
    rewards = []

    with torch.no_grad():
        for i in range(0, len(obs_pairs), cfg.batch_size):
            batch = obs_pairs[i:i+cfg.batch_size]
            batch_rewards = reward_model.forward_pair(batch).view(-1).cpu()
            rewards.append(batch_rewards)

    rewards = torch.cat(rewards).float()

    reward_mean = rewards.mean().item()
    reward_var = rewards.var().item()
    rewards_norm = (rewards - reward_mean) / np.sqrt(reward_var + 1e-8)

    quantiles = np.arange(0.05, 1.00, 0.05)
    quantiles = np.round(quantiles, 2)
    
    reward_quantiles = []
    for q in quantiles:
        reward_quantiles.append(torch.quantile(rewards_norm, q).item())

    df = pd.DataFrame([reward_quantiles], columns=quantiles)
    
    csv_path = os.path.join(WORKING_DIR, cfg.data_dir, "train_norm_quantiles.csv")
    df.to_csv(csv_path, index=False)
    
    print(f"Saved reward quantiles to: {csv_path}")
    print(f"Dataset Reward Mean: {reward_mean:.4f} | Var: {reward_var:.4f}")
    
    return reward_mean, reward_var


def train_reward(cfg):                                
    # Updated to safely catch "cuda" or "gpu" strings
    device_str = "cuda" if cfg.device in ["gpu", "cuda"] and torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    
    # Note: If your Crafter env needs the Sample Factory wrapper to output dicts instead of flat images, 
    # you may need to use `create_env` from sample_factory.envs.create_env instead of gym.make here.
    import crafter
    from custom_crafter.env_wrappers import CrafterGymnasiumWrapper
    base_env = crafter.Env()
    dummy_env = CrafterGymnasiumWrapper(base_env)
    dummy_obs, _ = dummy_env.reset()

    # Instantiate the Crafter version
    reward_model = CrafterRewardEncoder(cfg, dummy_obs)
    reward_model.to(device)

    optimizer = torch.optim.Adam(reward_model.parameters(), lr=cfg.lr)
    loss_fn = lambda logprobs, target: -(target * logprobs).sum() / logprobs.shape[0]

    with open(os.path.join(WORKING_DIR, cfg.data_dir, "obs_pairs.pkl"), "rb") as f:
        raw_obs_pairs = pickle.load(f)
    
    with open(os.path.join(WORKING_DIR, cfg.data_dir, "preferences.npy"), "rb") as f:
        preferences = torch.from_numpy(np.load(f))

    print(f"Loaded {len(raw_obs_pairs)} obs_pairs and {len(preferences)} preferences.")

    if len(preferences) < len(raw_obs_pairs):
        print("Found fewer preferences than observation pairs. Truncating obs_pairs.")
        raw_obs_pairs = raw_obs_pairs[:len(preferences)]

    valid_mask = (preferences != 3)
    valid_indices = torch.nonzero(valid_mask).flatten().tolist()

    # grab only raw observations, not dictionary versions
    obs_pairs = [raw_obs_pairs[i]["obs"] for i in valid_indices]
    preferences = preferences[valid_mask]

    n_samples = len(obs_pairs)
    indices = np.random.permutation(n_samples)
    split_idx = int(n_samples * 0.9)
    
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    train_obs = [obs_pairs[i] for i in train_idx]
    test_obs = [obs_pairs[i] for i in test_idx]
    
    train_prefs = preferences[train_idx]
    test_prefs = preferences[test_idx]

    print(f"Training on {len(train_obs)} samples, validating on {len(test_obs)} samples.")

    for epoch in range(cfg.epochs):
        reward_model.train()
        train_loss = 0.0
        train_acc = 0.0
        num_train_batches = 0
        
        for i in range(0, len(train_obs), cfg.batch_size):
            obs_pair_batch = train_obs[i: i+cfg.batch_size]
            pref_batch = train_prefs[i: i+cfg.batch_size]

            # forward_pair now processes images and stats directly
            rewards = reward_model.forward_pair(obs_pair_batch).squeeze(-1)
            
            labels = pref_batch.to(device=device, dtype=torch.float)
            labels[torch.where(labels > 1)[0]] = 0.5
            
            soft_labels = torch.zeros(len(rewards), 2, device=device)
            soft_labels[:, 1] = labels
            soft_labels[:, 0] = 1.0 - labels

            predicted_log_probs = nn.functional.log_softmax(rewards, dim=1)
            loss = loss_fn(predicted_log_probs, soft_labels)

            train_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            reward_argmax = np.argmax(rewards.detach().cpu().numpy(), axis=1)
            np_labels = labels.cpu().numpy()
            
            valid_acc_indices = np_labels != 0.5
            if valid_acc_indices.any():
                train_acc += np.mean(reward_argmax[valid_acc_indices] == np_labels[valid_acc_indices])
            
            num_train_batches += 1
        
        avg_train_loss = train_loss / num_train_batches
        avg_train_acc = train_acc / num_train_batches if num_train_batches > 0 else 0.0

        reward_model.eval()
        val_loss = 0.0
        val_acc = 0.0
        num_val_batches = 0

        with torch.no_grad():
            for i in range(0, len(test_obs), cfg.batch_size):
                obs_pair_batch = test_obs[i: i+cfg.batch_size]
                pref_batch = test_prefs[i: i+cfg.batch_size]

                rewards = reward_model.forward_pair(obs_pair_batch).squeeze(-1)

                labels = pref_batch.to(device=device, dtype=torch.float)
                labels[torch.where(labels > 1)[0]] = 0.5
                
                soft_labels = torch.zeros(len(rewards), 2, device=device)
                soft_labels[:, 1] = labels
                soft_labels[:, 0] = 1.0 - labels

                predicted_log_probs = nn.functional.log_softmax(rewards, dim=1)
                loss = loss_fn(predicted_log_probs, soft_labels)

                val_loss += loss.item()

                reward_argmax = np.argmax(rewards.detach().cpu().numpy(), axis=1)
                np_labels = labels.cpu().numpy()
                
                valid_acc_indices = np_labels != 0.5
                if valid_acc_indices.any():
                    val_acc += np.mean(reward_argmax[valid_acc_indices] == np_labels[valid_acc_indices])
                
                num_val_batches += 1

        avg_val_loss = val_loss / num_val_batches if num_val_batches > 0 else 0.0
        avg_val_acc = val_acc / num_val_batches if num_val_batches > 0 else 0.0

        print(f"==== Epoch {epoch+1} ====\n"
              f"Train Loss: {avg_train_loss:.4f} | Train Acc: {avg_train_acc:.4f}\n"
              f"Val Loss:   {avg_val_loss:.4f} | Val Acc:   {avg_val_acc:.4f}")

    reward_mean, reward_var = collect_train_norm_quantiles(cfg, reward_model, obs_pairs)

    save_path = os.path.join(WORKING_DIR, cfg.data_dir, "reward_model.pth")
    print(f"Saving trained reward model dictionary to: {save_path}")
    
    checkpoint = {
        'model': reward_model.state_dict(),
        'reward_mean': reward_mean,
        'reward_var': reward_var,
    }
    torch.save(checkpoint, save_path)

def main():
    cfg = parse_args()
    if cfg.device in ["gpu", "cuda"]:
        setup_free_gpus(num_gpus=1, min_memory_threshold_mb=5000, max_usage_threshold=50)
    train_reward(cfg)


if __name__ == '__main__':
    """python -m scripts.train_reward_model --data_dir=crafter_annotated_llm --env=CrafterReward-v1"""
    sys.exit(main())