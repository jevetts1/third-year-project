import torch
from vllm import LLM, SamplingParams
import numpy as np
import re
import os
import pickle
import random
from tqdm import tqdm

from llm.prompts import SYSTEM_PROMPT, STATE_PROMPT, NAV_PROMPT
from dataset_generation.generate_dataset import obs2text

from typing import List
from abc import ABC, abstractmethod

class Annotator(ABC):
    @abstractmethod
    def generate(self, prompts, system_prompt=None):
        pass
    
    @abstractmethod
    def annotate_pairs(self, pairs, batch_size, task):
        pass

class LLMAnnotator(Annotator):
    def __init__(self, model_name, num_gpus=4, seed=0):
        self.llm = LLM(
            model_name, 
            tensor_parallel_size=num_gpus, 
            gpu_memory_utilization=0.7, 
            #dtype="float16",
            seed=seed,
        )
        self.sampling_params = SamplingParams(
            top_k=50, max_tokens=4096,
            temperature=0.1, top_p=0.95,
        )

    @staticmethod
    def parse_response(response) -> int:
        match = re.search(r"preference\s*:\s*([0-2])", response, re.IGNORECASE)
        if match:
            result = match.group(1)
            return int(result)
        else:
            return -1

    def generate(self, prompts, system_prompt=None):
        messages = [[{"role": "system", "content": system_prompt or SYSTEM_PROMPT}, {"role": "user", "content": prompt}] for prompt in prompts]

        outputs = self.llm.chat(
            messages=messages, 
            sampling_params=self.sampling_params, 
            use_tqdm=False
        )

        return [self.parse_response(output.outputs[0].text) for output in outputs]

    def annotate_pairs(
        self, 
        obs_pairs, 
        batch_size=32,
        task="navigation",
    ) -> List[int]:
        annotations = []

        for i in tqdm(range(0, len(obs_pairs) - 1, batch_size), desc="LLM pair annotation"):
            batch = obs_pairs[i:i+batch_size]
                   
            system_prompt = None
            
            if task == "navigation":
                # For navigation, encode the screen map as well as message and stats
                encoding_kwargs = {"encode_map": True, "encode_message": True, "encode_stats": True}
                system_prompt = SYSTEM_PROMPT.format(NAV_PROMPT)
            else:
                # Don't encode map for task based challenges
                encoding_kwargs = {"encode_map": False, "encode_message": True, "encode_stats": True}

            # Encode observation pairs into text for LLM prompting
            obs_texts = [(obs2text(obs1, **encoding_kwargs), (obs2text(obs2, **encoding_kwargs))) for obs1, obs2 in batch]

            # Format states into prompt ready for LLM
            formatted_prompts = [STATE_PROMPT.format(*obs_pair) for obs_pair in obs_texts]

            # Collect LLM annotation
            annotations.extend(self.generate(formatted_prompts, system_prompt))
        return annotations
    
class RandomAnnotator(Annotator):
    def __init__(self, **kwargs):
        pass

    def generate(self, **kwargs):
        return 

    def annotate_pairs(
        self, 
        obs_pairs,
        **kwargs,
    ) -> List[int]:
        return [random.randint(0, 2) for _ in range(len(obs_pairs))]