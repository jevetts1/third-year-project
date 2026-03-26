import subprocess
import sys
import os
from dataclasses import dataclass, field
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()
WORKING_DIR = os.environ.get("WORKING_DIR", "./")

@dataclass
class MotifConfig:
    env: str = "MiniHack-River-v0"
    baseline_experiment: str = "river_baseline"
    final_experiment: str = "river_motif_final"
    
    collection_iterations: int = 10
    steps_per_iteration: int = 100000
    episodes_per_iteration: int = 100
    
    task: str = "river"
    dataset_size: int = 128
    llm_provider: str = "deepseek"
    llm_model: str = "deepseek-chat"
    annotator: str = "llm"
    
    final_train_steps: int = 1000000
    blstats_keys: List[str] = field(default_factory=lambda: ["hitpoints", "score", "level_number"])
    reward_epochs: int = 10
    
    intrinsic_reward_coeff: float = 0.1
    extrinsic_reward_coeff: float = 1.0
    
    raw_data_dir: Optional[str] = None
    annotated_data_dir: Optional[str] = None
    train_dir: str = WORKING_DIR + "/train_dir"
    
    device: str = "gpu"

    min_gpu_mem: float = 5000
    max_gpu_usage: float = 50

    with_wandb: bool = True
    wandb_project: str = "motif-nethack"
    wandb_user: str = "" 
    wandb_dir: str = WORKING_DIR

class MotifPipeline:
    def __init__(self, config: MotifConfig):
        self.cfg = config
        
        self.raw_data_dir = self.cfg.raw_data_dir or self.cfg.baseline_experiment
        self.annotated_data_dir = self.cfg.annotated_data_dir or f"{self.raw_data_dir}_annotated_{self.cfg.task}_{self.cfg.annotator}"
        
        print(f"Pipeline initialized. All directories will be relative to WORKING_DIR: {WORKING_DIR}")

    def _run_cmd(self, cmd: List[str]):
        cmd_str = " ".join(cmd)
        print(f"\n{'='*80}")
        print(f"Executing: {cmd_str}")
        print(f"{'='*80}\n")
        
        try:
            subprocess.run(cmd, check=True, stdout=sys.stdout, stderr=sys.stderr)
        except subprocess.CalledProcessError as e:
            print(f"\n[ERROR] Command failed with exit code {e.returncode}")
            # sys.exit(e.returncode)

    def _get_wandb_flags(self) -> List[str]:
        flags = [f"--with_wandb={self.cfg.with_wandb}"]
        if self.cfg.with_wandb:
            flags.append(f"--wandb_project={self.cfg.wandb_project}")
            flags.append(f"--wandb_dir={self.cfg.wandb_dir}")
            if self.cfg.wandb_user:
                flags.append(f"--wandb_user={self.cfg.wandb_user}")
        return flags

    def run_step_collection(self):
        print("\n--- Starting Iterative Baseline Training & Data Collection ---")
        
        for i in range(1, self.cfg.collection_iterations + 1):
            print(f"\n>>> Iteration {i}/{self.cfg.collection_iterations}: Training")
            
            train_cmd = [
                "python", "-m", "scripts.train_minihack",
                f"--env={self.cfg.env}",
                f"--experiment={self.cfg.baseline_experiment}",
                f"--train_for_env_steps={self.cfg.steps_per_iteration}",
                "--num_workers=8",
                "--num_envs_per_worker=10",
                "--with_wandb=False",
            ]
            
            self._run_cmd(train_cmd)

            print(f"\n>>> Iteration {i}/{self.cfg.collection_iterations}: Data Collection")
            
            enjoy_cmd = [
                "python", "-m", "scripts.enjoy_minihack",
                f"--env={self.cfg.env}",
                f"--experiment={self.cfg.baseline_experiment}",
                "--no_render",
                f"--max_num_episodes={self.cfg.episodes_per_iteration}",
                f"--training_iter={int((i * self.cfg.steps_per_iteration) / 1000)}k", 
            ]
            self._run_cmd(enjoy_cmd)

    def run_step_annotation(self):
        print("\n--- Starting LLM Data Annotation ---")
        
        cmd = [
            "python", "-m", "llm.annotate_pairs",
            f"--data_dir={self.raw_data_dir}",
            f"--llm_provider={self.cfg.llm_provider}",
            f"--model={self.cfg.llm_model}",
            f"--task={self.cfg.task}",
            f"--dataset_size={self.cfg.dataset_size}",
            "--blstats_keys"
        ] + self.cfg.blstats_keys
        
        self._run_cmd(cmd)

    def run_step_train_reward_model(self):
        print("\n--- Starting Training Reward Model ---")
        
        cmd = [
            "python", "-m", "reward_model.train_reward_model",
            f"--data_dir={self.annotated_data_dir}",
            f"--env={self.cfg.env}",
            f"--epochs={self.cfg.reward_epochs}",
            f"--device={self.cfg.device}",
            "--blstats_keys"
        ] + self.cfg.blstats_keys
        
        self._run_cmd(cmd)

    def run_step_final_rl(self):
        print("\n--- Starting Final RL Training with Intrinsic Rewards ---")
        
        cmd = [
            "python", "-m", "scripts.train_minihack",
            f"--env={self.cfg.env}",
            f"--experiment={self.cfg.final_experiment}",
            f"--train_for_env_steps={self.cfg.final_train_steps}",
            "--use_reward_model",
            f"--reward_model_path={self.annotated_data_dir}",
            f"--intrinsic_reward={self.cfg.intrinsic_reward_coeff}",
            f"--extrinsic_reward={self.cfg.extrinsic_reward_coeff}",
            "--num_workers=8",
            "--num_envs_per_worker=10",
            f"--device={self.cfg.device}",
            f"--min_gpu_mem={self.cfg.min_gpu_mem}",
            f"--max_gpu_usage={self.cfg.max_gpu_usage}",
            "--blstats_keys",
        ] + self.cfg.blstats_keys + self._get_wandb_flags()
        
        self._run_cmd(cmd)

    def upload_wandb(self):
        if self.cfg.with_wandb:
            target_dir = os.path.join(self.cfg.train_dir, self.cfg.final_experiment, ".summary/0")
            
            print(f"\n--- Syncing Offline W&B Data from {target_dir} ---")
            
            # export_api_key = ["export", f"WANDB_API_KEY={os.environ.get('WANDB_API_KEY')}"]
            cmd = ["wandb", "sync", target_dir]
            
            # self._run_cmd(export_api_key)
            self._run_cmd(cmd)

    def run_all(self):
        full_raw_dir = os.path.join(WORKING_DIR, self.raw_data_dir)
        full_annotated_dir = os.path.join(WORKING_DIR, self.annotated_data_dir)
        
        reward_model_path = os.path.join(full_annotated_dir, "reward_model.pth")
        preferences_path = os.path.join(full_annotated_dir, "preferences.npy")
        
        if os.path.exists(reward_model_path):
            print(f"\n[SKIP] Found existing reward model at {reward_model_path}")
            print("Skipping data collection, annotation, and reward model training.")
            self.run_step_final_rl()
            self.upload_wandb()
            print("\nMotif Pipeline Completed Successfully!")
            return
            
        if os.path.exists(preferences_path):
            print(f"\n[SKIP] Found existing LLM annotations at {preferences_path}")
            print("Skipping data collection and annotation.")
            self.run_step_train_reward_model()
            self.run_step_final_rl()
            self.upload_wandb()
            print("\nMotif Pipeline Completed Successfully!")
            return
            
        has_raw_data = False
        if os.path.exists(full_raw_dir):
            for root, _, files in os.walk(full_raw_dir):
                if any(f.endswith('.pkl') for f in files):
                    has_raw_data = True
                    break
                    
        if has_raw_data:
            print(f"\n[SKIP] Found existing raw pickle data in {full_raw_dir}")
            print("Skipping data collection.")
            self.run_step_annotation()
            self.run_step_train_reward_model()
            self.run_step_final_rl()
            self.upload_wandb()
            print("\nMotif Pipeline Completed Successfully!")
            return

        print("\n--- Running Full Pipeline ---")
        self.run_step_collection()
        self.run_step_annotation()
        self.run_step_train_reward_model()
        self.run_step_final_rl()
        self.upload_wandb()
        print("\nMotif Pipeline Completed Successfully!")

if __name__ == "__main__":
    ultimate_config = MotifConfig(
        env="MiniHack-Room-Ultimate-15x15-v0",
        baseline_experiment="ultimate-15x15",
        final_experiment="ultimate-score-t+1-reward",
        
        collection_iterations=10,
        steps_per_iteration=100_000,
        episodes_per_iteration=100,
        
        task="defaultgoal",
        dataset_size=10_000,
        
        final_train_steps=1_000_000,
        blstats_keys=["hitpoints", "score"],
        
        intrinsic_reward_coeff=0.1,
        extrinsic_reward_coeff=0.0,

        reward_epochs=10,

        device="gpu",
        with_wandb=True
    )

    river_config = MotifConfig(
        env="MiniHack-River-v0",
        baseline_experiment="river",
        final_experiment="river-int-new-prompt",
        
        collection_iterations=10,
        steps_per_iteration=100_000,
        episodes_per_iteration=100,
        
        task="river",
        dataset_size=10_000,
        
        final_train_steps=10_000_000,
        blstats_keys=["x"],
        
        intrinsic_reward_coeff=0.1,
        extrinsic_reward_coeff=0.0,

        reward_epochs=10,

        device="gpu",
        min_gpu_mem=3000,
    
        with_wandb=True
    )
    
    pipeline = MotifPipeline(river_config)
    pipeline.run_all()