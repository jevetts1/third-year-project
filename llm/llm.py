import torch
from vllm import LLM, SamplingParams
import numpy as np
import re

from llm.prompts import SYSTEM_PROMPT, STATE_PROMPT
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

    def generate(self, prompts):
        messages = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}] for prompt in prompts]

        outputs = self.llm.chat(
            messages=messages, 
            sampling_params=self.sampling_params, 
            use_tqdm=True
        )

        for prompt, output in zip(prompts, outputs):
            print(f"Prompt: {prompt}\nOutput: {output.outputs[0].text}")

        return [self.parse_response(output.outputs[0].text) for output in outputs]

    def annotate_pairs(self, obs_pairs):
        obs_texts = [(obs2text(obs1), (obs2text(obs2))) for obs1, obs2 in obs_pairs]
        formatted_prompts = [STATE_PROMPT.format(*obs_pair) for obs_pair in obs_texts]
        return self.generate(formatted_prompts)