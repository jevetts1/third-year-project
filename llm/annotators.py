import numpy as np
import re
import os
import random
from tqdm import tqdm
from typing import List

from llm.prompts import SYSTEM_PROMPT, STATE_PROMPT, task_goals
from dataset_generation.generate_dataset import obs2text
from llm.transforms import convert_obs_to_llm_format
from llm.llms import BaseLLM
from abc import ABC, abstractmethod

class AnnotationIdx:
    FIRST = 0
    SECOND = 1
    TIE = 2
    UNKNOWN = 3

class Annotator(ABC):
    @abstractmethod
    def generate(self, prompts, system_prompt=None):
        pass
    
    @abstractmethod
    def annotate_pairs(self, pairs, batch_size, task):
        pass

class LLMAnnotator(Annotator):
    def __init__(self, llm: BaseLLM):
        """
        Accepts any LLM instance that conforms to the BaseLLM interface.
        """
        self.llm = llm

    @staticmethod
    def parse_response(response: str) -> int:
        match = re.search(r"preference\s*:\s*([0-2])", response, re.IGNORECASE)
        if match:
            result = match.group(1)
            if int(result) == 0:
                return AnnotationIdx.TIE
            elif int(result) == 1:
                return AnnotationIdx.FIRST
            elif int(result) == 2:
                return AnnotationIdx.SECOND
        else:
            return AnnotationIdx.UNKNOWN

    def generate(self, prompts: List[str], system_prompt: str) -> List[int]:
        # Delegate the raw text generation to the injected LLM instance
        raw_responses = self.llm.generate(prompts, system_prompt)
        
        # Parse the raw responses into AnnotationIdx integers
        return [self.parse_response(response) for response in raw_responses]

    def annotate_pairs(
        self, 
        obs_pairs, 
        save_path: str,
        batch_size: int = 32,
        task: str = "river",
        blstats_keys: List = None,
        checkpoint_interval=1000
    ) -> List[int]:
        annotations = []
        
        # Guard against zero-division if batch_size > checkpoint_interval
        batch_checkpoint_interval = max(1, checkpoint_interval // batch_size)

        for i in tqdm(range(0, len(obs_pairs) - 1, batch_size), desc="LLM pair annotation"):
            batch = obs_pairs[i:i+batch_size]
                   
            system_prompt = SYSTEM_PROMPT.format(task_goals[task])

            # Encode observation pairs into text for LLM prompting
            obs_llm_texts = [convert_obs_to_llm_format(pair, blstats_keys) for pair in batch]

            # Format states into prompt ready for LLM
            formatted_prompts = [STATE_PROMPT.format(*obs_pair) for obs_pair in obs_llm_texts]

            # Collect LLM annotation
            annotations.extend(self.generate(formatted_prompts, system_prompt))
            
            # Checkpoint
            if i > 0 and (i // batch_size) % batch_checkpoint_interval == 0:
                print("Checkpointing LLM annotations...")
                with open(os.path.join(save_path, "preferences.npy"), "wb") as f:
                    np.save(f, np.array(annotations))
        
        # Save final preferences
        with open(os.path.join(save_path, "preferences.npy"), "wb") as f:
            np.save(f, np.array(annotations))

        return annotations
    
class RandomAnnotator(Annotator):
    def __init__(self, model_name=None, num_gpus=4, seed=0):
        random.seed(seed)
        np.random.seed(seed)

    @staticmethod
    def parse_response(response) -> int:
        return random.randint(0, 2)

    def generate(self, prompts, system_prompt=None):
        # We simulate message formatting just like the original code for debugging
        messages = [[{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}] for prompt in prompts]
        # Only print the first two message traces for debug clarity
        print(messages[:2])
        return [random.randint(0, 2) for _ in prompts]

    def annotate_pairs(
        self, 
        obs_pairs, 
        save_path: str,
        batch_size: int = 32,
        task: str = "river",
        blstats_keys: List = None,
        checkpoint_interval=1000
    ) -> List[int]:
        annotations = []

        for i in tqdm(range(0, len(obs_pairs) - 1, batch_size), desc="Random pair annotation"):
            batch = obs_pairs[i:i+batch_size]
                   
            system_prompt = SYSTEM_PROMPT.format(task_goals[task])

            # Encode observation pairs into text for LLM prompting
            obs_llm_texts = [convert_obs_to_llm_format(pair, blstats_keys) for pair in batch]

            # Format states into prompt ready for LLM
            formatted_prompts = [STATE_PROMPT.format(*obs_pair) for obs_pair in obs_llm_texts]

            # Collect Random annotation
            annotations.extend(self.generate(formatted_prompts, system_prompt))
            
        # Ensure it actually saves out the file like the LLMAnnotator does
        with open(os.path.join(save_path, "preferences.npy"), "wb") as f:
            np.save(f, np.array(annotations))

        return annotations
    
class RandomAnnotator(Annotator):
    def __init__(self, model_name=None, num_gpus=4, seed=0):
        random.seed(seed)
        np.random.seed(seed)

    @staticmethod
    def parse_response(response) -> int:
        return random.randint(0, 2)

    def generate(self, prompts, system_prompt=None):
        messages = [[{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}] for prompt in prompts]
        return [random.randint(0, 2) for _ in prompts]

    def annotate_pairs(
        self, 
        obs_pairs, 
        save_path: str,
        batch_size: int = 32,
        task: str = "river",
        blstats_keys: List = None,
        checkpoint_interval=1000
    ) -> List[int]:
        annotations = []

        for i in tqdm(range(0, len(obs_pairs) - 1, batch_size), desc="Random pair annotation"):
            batch = obs_pairs[i:i+batch_size]
                   
            system_prompt = SYSTEM_PROMPT.format(task_goals[task])

            # Encode observation pairs into text for LLM prompting
            obs_llm_texts = [convert_obs_to_llm_format(pair, blstats_keys) for pair in batch]

            # Format states into prompt ready for LLM
            formatted_prompts = [STATE_PROMPT.format(*obs_pair) for obs_pair in obs_llm_texts]

            # Collect Random annotation
            annotations.extend(self.generate(formatted_prompts, system_prompt))
            
        # Ensure it actually saves out the file like the LLMAnnotator does
        with open(os.path.join(save_path, "preferences.npy"), "wb") as f:
            np.save(f, np.array(annotations))

        return annotations