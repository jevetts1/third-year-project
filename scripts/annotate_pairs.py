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
from llm.llms import LocalLLM, OpenAILLM, GoogleLLM  # Import the new LLM abstractions
from dataset_generation.generate_dataset import generate_obs_pairs_from_dir

def parse_arguments():
    parser = argparse.ArgumentParser(description="Generate and annotate observation pairs.")
    
    parser.add_argument("--model", type=str, default="allura-forge/Llama-3.3-8B-Instruct", help="The LLM model path or identifier to use.")
    parser.add_argument("--llm_provider", type=str, default="local", choices=["local", "openai", "google"], help="Whether to run the LLM locally or via an API.")
    parser.add_argument("--dataset_size", type=int, default=80_000, help="Number of pairs to generate and annotate.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for annotation (or concurrent requests for API).")
    parser.add_argument("--task", type=str, default="navigation", help="The specific task context for annotation.")
    parser.add_argument("--data_dir", type=str, default="5x5-room", help="Directory containing the environment data.")
    parser.add_argument("--annotator", type=str, default="llm", choices=["llm", "random"], help="Type of annotator to use (llm or random).")
    parser.add_argument("--save_path", type=str, default=None, help="Directory to save annotated pairs.")
    parser.add_argument("--blstats_keys", nargs="+", type=str, default=None, help="Keys to use in blstats.")

    return parser.parse_args()

if __name__ == "__main__":
    """
    python -m scripts.annotate_pairs --data_dir=ultimate-15x15 --blstats_keys hitpoints score level_number --llm_provider=google --model=gemini-3-flash-preview --task=ultimate --dataset_size=128
    """
    args = parse_arguments()

    # Generate observation pairs from dataset directory
    data_path = os.path.join(WORKING_DIR, args.data_dir)
    print(f"Generating pairs from: {data_path}...")
    X = generate_obs_pairs_from_dir(data_path, dataset_size=args.dataset_size, blstats_keys=args.blstats_keys)

    # Create path for annotated dataset
    if args.save_path is not None:
        save_path = os.path.join(WORKING_DIR, args.save_path)
    else:
        save_path = data_path +  "_annotated_" + args.annotator

    # Save obs_pairs
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    with open(os.path.join(save_path, "obs_pairs.pkl"), "wb") as f:
        pickle.dump(X, f)

    # Select annotator
    if args.annotator == "llm":
        print(f"Using LLM Annotator with model: {args.model} via provider: {args.llm_provider}")
        
        # Instantiate the correct LLM backend based on user argument
        if args.llm_provider == "local":
            llm_backend = LocalLLM(model_name=args.model)
        elif args.llm_provider == "openai":
            # Using batch_size to control the max concurrent workers for the API
            llm_backend = OpenAILLM(model_name=args.model, max_workers=args.batch_size)
        elif args.llm_provider == "google":
            # Using batch_size to control concurrent requests for Google's API
            llm_backend = GoogleLLM(model_name=args.model, max_workers=args.batch_size)
        else:
            raise ValueError(f"Unknown LLM provider: {args.llm_provider}")
            
        annotator = LLMAnnotator(llm=llm_backend)
        
    elif args.annotator == "random":
        print("Using Random Annotator")
        annotator = RandomAnnotator() 
    else:
        raise ValueError(f"Unknown annotator type: {args.annotator}")

    print(f"Starting annotation. task={args.task} | dataset size={args.dataset_size} | dir={args.data_dir}")
    preferences = annotator.annotate_pairs(
        X, 
        save_path=save_path,
        batch_size=args.batch_size, 
        task=args.task, 
        blstats_keys=args.blstats_keys
    )