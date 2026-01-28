import os
os.environ['CUDA_VISIBLE_DEVICES'] = "0,1,2,3,4,5"

import torch
from vllm import LLM, SamplingParams
import numpy as np
from prompts import SYSTEM_PROMPT

class LLMAnnotator:
    def __init__(self, model_name):
        self.llm = LLM(model_name, tensor_parallel_size=4, gpu_memory_utilization=0.9, max_model_len=1024)
        self.sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

    def generate(self, prompts):
        messages = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}] for prompt in prompts]

        outputs = self.llm.chat(
            messages=messages, 
            sampling_params=self.sampling_params, 
            use_tqdm=True
        )

        print(outputs)


if __name__ == "__main__":
    llm = LLMAnnotator("mistralai/Mistral-7B-Instruct-v0.3")
    prompts = ["Hello!", "What do you know about MiniHack?"]
    llm.generate(prompts)