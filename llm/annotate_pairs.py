from utils import setup_free_gpus

import os
import argparse
from dotenv import load_dotenv
load_dotenv()
WORKING_DIR = os.environ.get("WORKING_DIR")

import pickle
import numpy as np
import asyncio

from llm.annotators import LLMAnnotator, RandomAnnotator 
from llm.llms import LocalLLM, OpenAILLM 
from dataset_generation.generate_dataset import generate_obs_pairs_from_dir

def parse_arguments():
    parser = argparse.ArgumentParser(description="Generate and annotate observation pairs.")
    
    parser.add_argument("--model", type=str, default="allura-forge/Llama-3.3-8B-Instruct", help="The LLM model path or identifier to use.")
    parser.add_argument("--llm_provider", type=str, default="local", choices=["local", "openai", "deepseek", "google"], help="Whether to run the LLM locally or via an API.")
    parser.add_argument("--dataset_size", type=int, default=80_000, help="Number of pairs to generate and annotate.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for annotation (or concurrent requests for API).")
    parser.add_argument("--task", type=str, default="crafter_survival", help="The specific task context for annotation.")
    parser.add_argument("--data_dir", type=str, default="crafter-baseline", help="Directory containing the environment data.")
    parser.add_argument("--annotator", type=str, default="llm", choices=["llm", "random"], help="Type of annotator to use (llm or random).")
    parser.add_argument("--save_path", type=str, default=None, help="Directory to save annotated pairs.")

    return parser.parse_args()

if __name__ == "__main__":
    async def main():
        args = parse_arguments()

        data_path = os.path.join(WORKING_DIR, args.data_dir)

        if args.save_path is not None:
            save_path = os.path.join(WORKING_DIR, args.save_path)
        else:
            save_path = f"{data_path}_annotated_{args.task}_{args.annotator}"

        obs_pairs_file = os.path.join(save_path, "obs_pairs.pkl")

        if os.path.exists(obs_pairs_file):
            print(f"Found existing observation pairs at {obs_pairs_file}. Loading...")
            with open(obs_pairs_file, "rb") as f:
                X = pickle.load(f)
        else:
            print(f"Generating pairs from: {data_path}...")
            X = generate_obs_pairs_from_dir(data_path, dataset_size=args.dataset_size)
            
            os.makedirs(save_path, exist_ok=True)
            with open(obs_pairs_file, "wb") as f:
                pickle.dump(X, f)

        if args.annotator == "llm":
            print(f"Using LLM Annotator with model: {args.model} via provider: {args.llm_provider}")
            
            if args.llm_provider == "local":
                setup_free_gpus()
                llm_backend = LocalLLM(model_name=args.model)
            elif args.llm_provider == "openai":
                llm_backend = OpenAILLM(model_name=args.model, max_workers=args.batch_size)
            elif args.llm_provider == "deepseek":
                llm_backend = OpenAILLM(model_name=args.model, max_workers=args.batch_size, base_url="https://api.deepseek.com", api_key=os.environ.get("DEEPSEEK_API_KEY"))
            elif args.llm_provider == "google":
                llm_backend = OpenAILLM(model_name=args.model, max_workers=args.batch_size, base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=os.environ.get("GEMINI_API_KEY"))
            else:
                raise ValueError(f"Unknown LLM provider: {args.llm_provider}")
                
            annotator = LLMAnnotator(llm=llm_backend)
            
        elif args.annotator == "random":
            print("Using Random Annotator")
            annotator = RandomAnnotator() 
        else:
            raise ValueError(f"Unknown annotator type: {args.annotator}")

        print(f"Starting annotation. task={args.task} | dataset size={len(X)} | dir={args.data_dir}")
        preferences = await annotator.annotate_pairs(
            X, 
            save_path=save_path,
            batch_size=args.batch_size, 
            task=args.task
        )

        print(f"Annotation complete. Saved to {save_path}")

    asyncio.run(main())