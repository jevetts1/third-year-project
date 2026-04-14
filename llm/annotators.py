import numpy as np
import re
import os
import random
from tqdm import tqdm
from typing import List

from llm.prompts import SYSTEM_PROMPT, STATE_PROMPT, task_goals
from llm.transforms import obs2text
from llm.llms import BaseLLM
from abc import ABC, abstractmethod

class AnnotationIdx:
    FIRST = 0
    SECOND = 1
    TIE = 2
    UNKNOWN = 3

class Annotator(ABC):
    @abstractmethod
    async def generate(self, prompts, system_prompt=None):
        pass
    
    @abstractmethod
    async def annotate_pairs(self, pairs, batch_size, task):
        pass

class LLMAnnotator(Annotator):
    def __init__(self, llm: BaseLLM):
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

    async def generate(self, prompts: List[str], system_prompt: str) -> List[int]:
        raw_responses = await self.llm.generate(prompts, system_prompt)
        return [self.parse_response(response) for response in raw_responses]

    async def annotate_pairs(
        self, 
        obs_pairs, 
        save_path: str,
        batch_size: int = 32,
        task: str = "crafter_survival",
        checkpoint_interval: int = 1000
    ) -> List[int]:
        annotations = []
        batch_checkpoint_interval = max(1, checkpoint_interval // batch_size)

        for i in tqdm(range(0, len(obs_pairs), batch_size), desc="LLM pair annotation"):
            batch = obs_pairs[i:i+batch_size]
                   
            system_prompt = SYSTEM_PROMPT.format(task_goals[task])

            obs_llm_texts = []
            for pair in batch:
                obs1 = {
                    "inventory": pair["inventory_lists"][0],
                    "achievements": pair["achievements_lists"][0]
                }
                obs2 = {
                    "inventory": pair["inventory_lists"][1],
                    "achievements": pair["achievements_lists"][1]
                }
                obs_llm_texts.append((obs2text(obs1), obs2text(obs2)))

            formatted_prompts = [STATE_PROMPT.format(*obs_pair) for obs_pair in obs_llm_texts]

            annotations.extend(await self.generate(formatted_prompts, system_prompt))
            
            if i > 0 and (i // batch_size) % batch_checkpoint_interval == 0:
                print("Checkpointing LLM annotations...")
                with open(os.path.join(save_path, "preferences.npy"), "wb") as f:
                    np.save(f, np.array(annotations))
        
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

    async def generate(self, prompts, system_prompt=None):
        messages = [[{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}] for prompt in prompts]
        return [random.randint(0, 2) for _ in prompts]

    async def annotate_pairs(
        self, 
        obs_pairs, 
        save_path: str,
        batch_size: int = 32,
        task: str = "crafter_survival",
        checkpoint_interval: int = 1000
    ) -> List[int]:
        annotations = []

        for i in tqdm(range(0, len(obs_pairs), batch_size), desc="Random pair annotation"):
            batch = obs_pairs[i:i+batch_size]
                   
            system_prompt = SYSTEM_PROMPT.format(task_goals[task])

            obs_llm_texts = []
            for pair in batch:
                obs1 = {
                    "inventory": pair["inventory_lists"][0],
                    "achievements": pair["achievements_lists"][0]
                }
                obs2 = {
                    "inventory": pair["inventory_lists"][1],
                    "achievements": pair["achievements_lists"][1]
                }
                obs_llm_texts.append((obs2text(obs1), obs2text(obs2)))

            formatted_prompts = [STATE_PROMPT.format(*obs_pair) for obs_pair in obs_llm_texts]

            annotations.extend(await self.generate(formatted_prompts, system_prompt))
            
        with open(os.path.join(save_path, "preferences.npy"), "wb") as f:
            np.save(f, np.array(annotations))

        return annotations