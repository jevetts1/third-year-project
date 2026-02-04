import sys
import logging

from sample_factory.enjoy import enjoy
from dataset_generation.train_minihack import register_custom_components, parse_args

import os
from dotenv import load_dotenv
load_dotenv()
WORKING_DIR = os.environ.get("WORKING_DIR")

def main():
    """Script entry point."""
    cfg = parse_args(evaluation=True)
    print("Working directory:", cfg.train_dir)
    register_custom_components(cfg.env, evaluation=True)
    status = enjoy(cfg)

    return status

if __name__ == "__main__":
    sys.exit(main())