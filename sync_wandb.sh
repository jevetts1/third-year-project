#!/bin/bash

# Target the wandb directory
TARGET_DIR="/home/jayden/Documents/repos/third-year-project-crafter/.crafter/wandb"

# Check if the directory actually exists
if [ ! -d "$TARGET_DIR" ]; then
  echo "Error: Directory '$TARGET_DIR' not found."
  exit 1
fi

echo "Starting sync for all runs in '$TARGET_DIR'..."

# Loop through all directories inside the target folder
for run_dir in "$TARGET_DIR"/*/; do
  # Check if it is a directory (and not just a stray file)
  if [ -d "$run_dir" ]; then
    echo "=================================================="
    echo "Syncing: $run_dir"
    
    # Run the wandb sync command
    wandb sync "$run_dir"
    
  fi
done

echo "=================================================="
echo "All syncs complete!"