import subprocess
import sys
import os
from dataclasses import dataclass, field
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()
WORKING_DIR = os.environ.get("WORKING_DIR", "./")

@dataclass
class CrafterConfig:
    env: str = "CrafterReward-v1"
    baseline_experiment: str = "crafter_baseline"
    final_experiment: str = "crafter_motif_final"
    
    num_runs: int = 1
    wandb_run_name: str = "crafter_motif_run"
    
    collection_iterations: int = 10
    steps_per_iteration: int = 100000
    episodes_per_iteration: int = 100
    
    task: str = "crafter_survival"
    dataset_size: int = 128
    llm_provider: str = "deepseek"
    llm_model: str = "deepseek-chat"
    annotator: str = "llm"
    
    final_train_steps: int = 1000000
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
    wandb_project: str = "motif-crafter"
    wandb_user: str = "" 
    wandb_dir: str = WORKING_DIR
    wandb_mode: str = "offline"

    use_artificial_dataset: bool = True
    artificial_dataset_size: int = 10_000

class CrafterPipeline:
    def __init__(self, config: CrafterConfig):
        self.cfg = config
        
        self.raw_data_dir = self.cfg.raw_data_dir or self.cfg.baseline_experiment
        self.annotated_data_dir = self.cfg.annotated_data_dir or f"{self.raw_data_dir}_annotated_{self.cfg.task}_{self.cfg.annotator}"
        
        print(f"Pipeline initialized. All directories will be relative to WORKING_DIR: {WORKING_DIR}")
        print(f"Base Dataset Directory: {self.raw_data_dir}")
        print(f"Annotated Directory: {self.annotated_data_dir}")

    def _run_cmd(self, cmd: List[str], ignore_error=False):
        cmd_str = " ".join(cmd)
        print(f"\n{'='*80}")
        print(f"Executing: {cmd_str}")
        print(f"{'='*80}\n")
        
        try:
            subprocess.run(cmd, check=True, stdout=sys.stdout, stderr=sys.stderr)
        except subprocess.CalledProcessError as e:
            print(f"\n[ERROR] Command failed with exit code {e.returncode}")
            if not ignore_error:
                sys.exit(e.returncode)

    def generate_artificial_dataset(self):
        print("\n--- Generating Artificial Dataset ---")
        
        from dataset_generation.randomly_generate_dataset_diff import randomly_generate_dataset
        output_dir = os.path.join(WORKING_DIR, self.raw_data_dir)
        os.makedirs(output_dir, exist_ok=True)
        
        randomly_generate_dataset(
            num_pairs=self.cfg.artificial_dataset_size,
            seed=42,
            output_dir=output_dir
        )

    def _get_wandb_flags(self) -> List[str]:
        flags = [f"--with_wandb={self.cfg.with_wandb}"]
        if self.cfg.with_wandb:
            flags.append(f"--wandb_project={self.cfg.wandb_project}")
            flags.append(f"--wandb_dir={self.cfg.wandb_dir}")
            flags.append(f"--wandb_mode={self.cfg.wandb_mode}")
            if self.cfg.wandb_user:
                flags.append(f"--wandb_user={self.cfg.wandb_user}")
        return flags

    def run_step_collection(self):
        print("\n--- Starting Iterative Baseline Training & Data Collection ---")
        
        for i in range(1, self.cfg.collection_iterations + 1):
            print(f"\n>>> Iteration {i}/{self.cfg.collection_iterations}: Training")
            
            train_cmd = [
                "python", "-m", "scripts.train_crafter",
                f"--env={self.cfg.env}",
                f"--experiment={self.raw_data_dir}",
                f"--train_for_env_steps={self.cfg.steps_per_iteration}",
                "--num_workers=8",
                "--num_envs_per_worker=10",
                "--with_wandb=False",
            ]
            
            self._run_cmd(train_cmd)

            print(f"\n>>> Iteration {i}/{self.cfg.collection_iterations}: Data Collection")
            
            enjoy_cmd = [
                "python", "-m", "scripts.enjoy_crafter",
                f"--env={self.cfg.env}",
                f"--experiment={self.raw_data_dir}",
                "--no_render",
                f"--max_num_episodes={self.cfg.episodes_per_iteration}",
                f"--training_iter={int((i * self.cfg.steps_per_iteration) / 1000)}k", 
            ]
            self._run_cmd(enjoy_cmd, ignore_error=True)

    def run_step_annotation(self):
        print("\n--- Starting LLM Data Annotation ---")
        
        cmd = [
            "python", "-m", "llm.annotate_pairs",
            f"--data_dir={self.raw_data_dir}",
            f"--save_path={self.annotated_data_dir}",
            f"--llm_provider={self.cfg.llm_provider}",
            f"--model={self.cfg.llm_model}",
            f"--task={self.cfg.task}",
            f"--dataset_size={self.cfg.dataset_size}"
        ]
        
        self._run_cmd(cmd)

    def run_step_train_reward_model(self):
        print("\n--- Starting Training Reward Model ---")
        
        cmd = [
            "python", "-m", "reward_model.train_reward_model",
            f"--data_dir={self.annotated_data_dir}",
            f"--env={self.cfg.env}",
            f"--epochs={self.cfg.reward_epochs}",
            f"--device={self.cfg.device}"
        ]
        
        self._run_cmd(cmd)

    def run_step_final_rl(self, run_idx: int):
        experiment_name = f"{self.cfg.final_experiment}_{run_idx}" if self.cfg.num_runs > 1 else self.cfg.final_experiment
        
        print(f"\n--- Starting Final RL Training with Intrinsic Rewards (Run {run_idx}/{self.cfg.num_runs}) ---")
        
        cmd = [
            "python", "-m", "scripts.train_crafter",
            f"--env={self.cfg.env}",
            f"--experiment={experiment_name}",
            f"--train_for_env_steps={self.cfg.final_train_steps}",
            "--use_reward_model",
            f"--reward_model_path={self.annotated_data_dir}",
            f"--intrinsic_reward={self.cfg.intrinsic_reward_coeff}",
            f"--extrinsic_reward={self.cfg.extrinsic_reward_coeff}",
            "--num_workers=8",
            "--num_envs_per_worker=10",
            f"--device={self.cfg.device}",
            f"--min_gpu_mem={self.cfg.min_gpu_mem}",
            f"--max_gpu_usage={self.cfg.max_gpu_usage}"
        ] + self._get_wandb_flags()
        
        self._run_cmd(cmd, ignore_error=True)

    def upload_wandb(self, run_idx: int):
        if self.cfg.with_wandb:
            experiment_name = f"{self.cfg.final_experiment}_{run_idx}" if self.cfg.num_runs > 1 else self.cfg.final_experiment
            run_name = f"{self.cfg.wandb_run_name}_{run_idx}" if self.cfg.num_runs > 1 else self.cfg.wandb_run_name
            target_dir = os.path.join(self.cfg.train_dir, experiment_name, ".summary/0")
            
            print(f"\n--- Syncing Offline W&B Data from {target_dir} ---")
            
            cmd = ["wandb", "sync", target_dir, f"--id={run_name}"]
            self._run_cmd(cmd)

    def _execute_final_runs(self):
        """Finds the latest run directory and resumes from there, skipping completed runs."""
        start_run = 1
        for i in range(self.cfg.num_runs, 0, -1):
            experiment_name = f"{self.cfg.final_experiment}_{i}" if self.cfg.num_runs > 1 else self.cfg.final_experiment
            target_dir = os.path.join(self.cfg.train_dir, experiment_name)
            
            if os.path.exists(target_dir):
                print(f"\n[INFO] Found existing data for Run {i} at {target_dir}")
                if i > 1:
                    print(f"[INFO] Assuming Runs 1 to {i-1} are complete. Resuming pipeline from Run {i}.")
                start_run = i
                break

        for i in range(start_run, self.cfg.num_runs + 1):
            self.run_step_final_rl(run_idx=i)
            self.upload_wandb(run_idx=i)

    def run_all(self):
        full_raw_dir = os.path.join(WORKING_DIR, self.raw_data_dir)
        full_annotated_dir = os.path.join(WORKING_DIR, self.annotated_data_dir)
        
        reward_model_path = os.path.join(full_annotated_dir, "reward_model.pth")
        preferences_path = os.path.join(full_annotated_dir, "preferences.npy")

        # Check for completed reward model
        if os.path.exists(reward_model_path):
            print(f"\n[SKIP] Found existing reward model at {reward_model_path}")
            print("Skipping data generation, annotation, and reward model training.")
            self._execute_final_runs()
            print("\nCrafter Pipeline Completed Successfully!")
            return
            
        # Check for completed LLM annotations
        if os.path.exists(preferences_path):
            print(f"\n[SKIP] Found existing LLM annotations at {preferences_path}")
            print("Skipping data collection and annotation.")
            self.run_step_train_reward_model()
            self._execute_final_runs()
            print("\nCrafter Pipeline Completed Successfully!")
            return
            
        # Data Generation or Collection
        has_raw_data = False
        if os.path.exists(full_raw_dir):
            for root, _, files in os.walk(full_raw_dir):
                if any(f.endswith('.pkl') for f in files):
                    has_raw_data = True
                    break
                    
        if has_raw_data:
            print(f"\n[SKIP] Found existing raw pickle data in {full_raw_dir}")
            print("Skipping data generation/collection.")
        else:
            if self.cfg.use_artificial_dataset:
                self.generate_artificial_dataset()
            else:
                self.run_step_collection()

        # Proceed with Annotation and Training
        self.run_step_annotation()
        self.run_step_train_reward_model()
        self._execute_final_runs()
        print("\nCrafter Pipeline Completed Successfully!")

    def run_random_baseline(self):
        print("\n--- Starting Super-Fast Random Agent Baseline ---")
        
        experiment_name = f"{self.cfg.env}_random_baseline"
        
        cmd = [
            "python", "-m", "scripts.train_crafter", # Or train_minihack
            f"--env={self.cfg.env}",
            f"--experiment={experiment_name}",
            f"--train_for_env_steps={self.cfg.final_train_steps}",
            
            # --- The Lobotomy Flags (Make it fast and random) ---
            "--learning_rate=0.0",
            "--exploration_loss_coeff=10.0", # Force maximum entropy (random actions)
            "--num_epochs=1",                # Skip optimization time
            "--num_batches_per_epoch=1",     # Skip optimization time
            "--encoder_mlp_layers=[16]",     # Tiny brain = fast forward pass
            "--encoder_conv_mlp_layers=[16]",
            "--rnn_size=16",                 
            
            # --- Standard System Flags ---
            "--num_workers=8",
            "--num_envs_per_worker=10",
            f"--device={self.cfg.device}",
        ] + self._get_wandb_flags()
        
        # Override the run name for wandb
        wandb_override = [flag for flag in cmd if not flag.startswith("--wandb_run_name")]
        wandb_override.append(f"--wandb_run_name=random_baseline_{self.cfg.env}")
        
        self._run_cmd(wandb_override, ignore_error=True)
        
        if self.cfg.with_wandb:
            target_dir = os.path.join(self.cfg.train_dir, experiment_name, ".summary/0")
            print(f"\n--- Syncing Offline W&B Data from {target_dir} ---")
            sync_cmd = ["wandb", "sync", target_dir, f"--id=random_baseline_{self.cfg.env}"]
            self._run_cmd(sync_cmd)

if __name__ == "__main__":
    crafter_config_zombie = CrafterConfig(
        env="CrafterReward-v1",
        raw_data_dir="crafter_kill_zombie_diff",
        annotated_data_dir="crafter_kill_zombie_diff",

        final_experiment="crafter_kill_zombie_int_diff",
        
        num_runs=3,
        wandb_run_name="kill_zombie_int_diff",
        
        collection_iterations=10,
        steps_per_iteration=100_000,
        episodes_per_iteration=100,
        
        task="kill_zombie",
        dataset_size=10_000,
        
        final_train_steps=10_000_000,
        
        intrinsic_reward_coeff=0.1,
        extrinsic_reward_coeff=0.0,

        reward_epochs=30,

        device="gpu",
        min_gpu_mem=3000,
    
        with_wandb=True,

        use_artificial_dataset=True,
        artificial_dataset_size=10_000,
    )

    crafter_config_stone = CrafterConfig(
        env="CrafterReward-v1",
        raw_data_dir="crafter_collect_stone_diff",
        annotated_data_dir="crafter_collect_stone_diff",

        final_experiment="collect_stone_int_ext_diff",
        
        num_runs=3,
        wandb_run_name="collect_stone_int_ext_diff",
        
        collection_iterations=10,
        steps_per_iteration=100_000,
        episodes_per_iteration=100,
        
        task="collect_stone",
        dataset_size=10_000,
        
        final_train_steps=10_000_000,
        
        intrinsic_reward_coeff=0.1,
        extrinsic_reward_coeff=0.1,

        reward_epochs=30,

        device="gpu",
        min_gpu_mem=3000,
    
        with_wandb=True,

        use_artificial_dataset=True,
        artificial_dataset_size=10_000,
    )

    crafter_config_ext = CrafterConfig(
        env="CrafterReward-v1",
        raw_data_dir="crafter_collect_stone_diff",
        annotated_data_dir="crafter_collect_stone_diff",

        final_experiment="ext",
        
        num_runs=3,
        wandb_run_name="ext",
        
        collection_iterations=10,
        steps_per_iteration=100_000,
        episodes_per_iteration=100,
        
        task="collect_stone",
        dataset_size=10_000,
        
        final_train_steps=10_000_000,
        
        intrinsic_reward_coeff=0.0,
        extrinsic_reward_coeff=0.1,

        reward_epochs=30,

        device="gpu",
        min_gpu_mem=3000,
    
        with_wandb=True,

        use_artificial_dataset=True,
        artificial_dataset_size=10_000,
    )
    
    pipeline = CrafterPipeline(crafter_config_ext)
    pipeline.run_all()