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

import minihack
import gymnasium as gym

from reward_model.custom_encoders import RewardEncoder, RunningMeanStd

from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from utils import setup_free_gpus


def add_extra_params(parser):
    parser.set_defaults(
        batch_size=32,
    )
    parser.add_argument("--data_dir", type=str, default="river-narrow_annotated_llm", help="Directory containing obs_pairs.pkl and preferences.pkl.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--blstats_keys", nargs="+", type=str, default=None, help="Keys to use in blstats.")
    parser.add_argument("--sent_emb_model", type=str, default="sentence-transformers/sentence-t5-base", help="Name of sentence embedding model.")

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
            
            # forward_pair outputs shape [B, 2, 1]. view(-1) flattens it into a 1D list of scores
            batch_rewards = reward_model.forward_pair(batch).view(-1)
            rewards.append(batch_rewards)

    rewards = torch.cat(rewards)

    quantiles = np.arange(0.05, 1.00, 0.05)
    quantiles = np.round(quantiles, 2)
    
    reward_quantiles = []
    for q in quantiles:
        reward_quantiles.append(torch.quantile(rewards.float(), q).item())

    df = pd.DataFrame([reward_quantiles], columns=quantiles)
    
    csv_path = os.path.join(WORKING_DIR, cfg.data_dir, "train_norm_quantiles.csv")
    df.to_csv(csv_path, index=False)
    
    print(f"Saved reward quantiles to: {csv_path}")

def train_reward(cfg):                                
    dummy_env = gym.make(cfg.env)
    dummy_obs, _ = dummy_env.reset()

    reward_model = RewardEncoder(cfg, dummy_obs)

    optimizer = torch.optim.Adam(reward_model.parameters(), lr=cfg.lr)
    loss_fn = lambda logprobs, target: -(target * logprobs).sum() / logprobs.shape[0]

    with open(os.path.join(WORKING_DIR, cfg.data_dir, "obs_pairs.pkl"), "rb") as f:
        raw_obs_pairs = pickle.load(f)
    
    with open(os.path.join(WORKING_DIR, cfg.data_dir, "preferences.npy"), "rb") as f:
        preferences = torch.from_numpy(np.load(f))

    print(f"Loaded {len(raw_obs_pairs)} obs_pairs and {len(preferences)} preferences.")

    if len(preferences) < len(raw_obs_pairs):
        print("Found less preferences than observation pairs. Truncating obs_pairs.")
        raw_obs_pairs = raw_obs_pairs[:len(preferences)]

    valid_mask = (preferences != 3)
    valid_indices = torch.nonzero(valid_mask).flatten().tolist()

    obs_pairs = [raw_obs_pairs[i] for i in valid_indices]
    preferences = preferences[valid_mask]

    n_samples = len(obs_pairs)
    indices = np.random.permutation(n_samples)
    split_idx = int(n_samples * 0.9)
    
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    train_obs = [obs_pairs[i] for i in train_idx]
    test_obs = [obs_pairs[i] for i in test_idx]

    print(train_obs[0])
    
    train_prefs = preferences[train_idx]
    test_prefs = preferences[test_idx]

    print(f"Training on {len(train_obs)} samples, validating on {len(test_obs)} samples.")

    device = "cuda" if cfg.device == "gpu" else "cpu"
    reward_model.to(device)

    tot_num_iter = 0
    
    for epoch in range(cfg.epochs):
        reward_model.train()
        train_loss = 0.0
        train_acc = 0.0
        num_train_batches = 0
        
        # Training loop
        for i in range(0, len(train_obs), cfg.batch_size):
            obs_pair_batch = train_obs[i: i+cfg.batch_size]
            pref_batch = train_prefs[i: i+cfg.batch_size]

            rewards = reward_model.forward_pair(obs_pair_batch).squeeze(-1)
            
            # Convert labels to soft
            labels = pref_batch.to(device).type(torch.float)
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
            
            tot_num_iter += 1
            num_train_batches += 1
        
        avg_train_loss = train_loss / num_train_batches
        avg_train_acc = train_acc / num_train_batches if num_train_batches > 0 else 0.0

        # Evaluate model after each epoch
        reward_model.eval()
        val_loss = 0.0
        val_acc = 0.0
        num_val_batches = 0

        with torch.no_grad():
            for i in range(0, len(test_obs), cfg.batch_size):
                obs_pair_batch = test_obs[i: i+cfg.batch_size]
                pref_batch = test_prefs[i: i+cfg.batch_size]

                rewards = reward_model.forward_pair(obs_pair_batch).squeeze(-1)

                labels = pref_batch.to(device).type(torch.float)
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

    save_path = os.path.join(WORKING_DIR, cfg.data_dir, "reward_model.pth")
    print(f"Saving trained reward model to: {save_path}")
    print(reward_model.state_dict().keys())
    torch.save(reward_model.state_dict(), save_path)

    collect_train_norm_quantiles(cfg, reward_model, obs_pairs)


def get_rms(cfg, reward_model, all_msgs_input, device):
    print("Calculating RMS of the reward function...")
    reward_rms = RunningMeanStd(device)
    all_msgs_rewards = []
    dataset_size = len(all_msgs_input['message'])
    with torch.no_grad():
        num_iterations = int(dataset_size / cfg.batch_size) + 1
        for i in range(num_iterations):
            indices = range(i * cfg.batch_size, min((i+1) * cfg.batch_size, dataset_size) )

            mb = {}
            mb['message'] = all_msgs_input['message'][indices]
            mb['diffstats'] = all_msgs_input['diffstats'][indices]
            result = reward_model(mb)

            rewards = result.rewards # sequence length x BS x 2
            rewards = rewards.reshape(-1, 1)
            all_msgs_rewards.append(rewards)
            reward_rms.update(rewards)

    all_msgs_rewards = torch.vstack(all_msgs_rewards)
    return reward_rms, all_msgs_rewards.flatten()


def main():
    setup_free_gpus()

    cfg = parse_args()
    train_reward(cfg)
    return


if __name__ == '__main__':
    """python -m scripts.train_reward_model --data_dir=ultimate-15x15_annotated_llm --env=MiniHack-Room-Ultimate-15x15-v0 --blstats_keys hitpoints score level_number"""
    sys.exit(main())