import torch
from vllm import LLM, SamplingParams
import numpy as np
import re
import os
import pickle
import random
from tqdm import tqdm

from llm.prompts import SYSTEM_PROMPT, STATE_PROMPT, NAV_PROMPT
from llm.state_text_encoding import obs2text


class LLMAnnotator:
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
    def parse_response(response):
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

    def annotate_pairs(self, obs_pairs, task):
        system_prompt = None
        
        if task == "navigation":
            kwargs = {"encode_map": True, "encode_message": True, "encode_stats": False}
            system_prompt = SYSTEM_PROMPT.format(NAV_PROMPT)
        else:
            kwargs = {"encode_map": False, "encode_message": True, "encode_stats": True}

        obs_texts = [(obs2text(obs1, **kwargs), (obs2text(obs2, **kwargs))) for obs1, obs2 in obs_pairs]
        formatted_prompts = [STATE_PROMPT.format(*obs_pair) for obs_pair in obs_texts]
        return self.generate(formatted_prompts, system_prompt)

    def generate_preference_dataset(
        self, 
        data_dir,
        batch_size=32,
        dataset_size=100_000,
        task : str = "navigation",
    ):
        obs_data = []

        for root, _, files in os.walk(data_dir):
            for f in files:
                file_path = os.path.join(root, f)
                with open(file_path, "rb") as pkl:
                    obs_data.extend(pickle.load(pkl))

        assert len(obs_data) >= 2, "Not enough data found to annotate."

        X = []
        y = []
        
        for _ in tqdm(range(int(dataset_size / batch_size)), desc="LLM pair annotation"):
            # Sample two random observations for annotation (annotated in batches)
            pairs_batch = [(random.choice(obs_data), random.choice(obs_data)) for _ in range(batch_size)]
            X.extend(pairs_batch)

            preferences = self.annotate_pairs(pairs_batch, task=task)
            y.extend(preferences)

        return X, y
