from utils import setup_free_gpus
setup_free_gpus()

import os
import argparse
from dotenv import load_dotenv
load_dotenv()
WORKING_DIR = os.environ.get("WORKING_DIR")

import pickle
import numpy as np

from llm.annotators import LLMAnnotator, RandomAnnotator 
from dataset_generation.generate_dataset import generate_obs_pairs_from_dir

def parse_arguments():
    parser = argparse.ArgumentParser(description="Generate and annotate observation pairs.")
    
    parser.add_argument("--model", type=str, default="allura-forge/Llama-3.3-8B-Instruct", help="The LLM model path or identifier to use.")
    parser.add_argument("--dataset_size", type=int, default=80_000, help="Number of pairs to generate and annotate.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for annotation.")
    parser.add_argument("--task", type=str, default="navigation", help="The specific task context for annotation.")
    parser.add_argument("--data_dir", type=str, default="5x5-room", help="Directory containing the environment data.")
    parser.add_argument("--annotator", type=str, default="llm", choices=["llm", "random"], help="Type of annotator to use (llm or random).")
    parser.add_argument("--save_path", type=str, default=None, help="Directory to save annotated pairs.")

    return parser.parse_args()

if __name__ == "__main__":
    import minihack
    import gymnasium as gym

    args = parse_arguments()

    data_path = os.path.join(WORKING_DIR, args.data_dir)
    print(f"Generating pairs from: {data_path}...")
    X = generate_obs_pairs_from_dir(data_path, dataset_size=args.dataset_size)

    # Select Annotator
    if args.annotator == "llm":
        print(f"Using LLM Annotator with model: {args.model}")
        annotator = LLMAnnotator(args.model)
    elif args.annotator == "random":
        print("Using Random Annotator")
        annotator = RandomAnnotator() 
    else:
        raise ValueError(f"Unknown annotator type: {args.annotator}")

    # Run Annotation
    print(f"Starting annotation (Task: {args.task}, Batch Size: {args.batch_size})...")
    preferences = annotator.annotate_pairs(X, batch_size=args.batch_size, task=args.task)

    if args.save_path is not None:
        save_path = os.path.join(WORKING_DIR, args.save_path)
    else:
        save_path = data_path +  "_annotated_" + args.annotator
    
    print(f"Annotation complete. Saving to {save_path}...")

    # Save data
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    with open(os.path.join(save_path, "obs_pairs.pkl"), "wb") as f:
        pickle.dump(X, f)
    
    with open(os.path.join(save_path, "preferences.npy"), "wb") as f:
        np.save(f, np.array(preferences))