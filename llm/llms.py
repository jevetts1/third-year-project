import os
import asyncio
import concurrent.futures
from abc import ABC, abstractmethod
from typing import List

class BaseLLM(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    async def generate(self, prompts: List[str], system_prompt: str) -> List[str]:
        """
        Takes a list of string prompts and a system prompt,
        returning a list of string responses.
        """
        pass

class LocalLLM(BaseLLM):
    """LLM implementation utilizing vLLM for local, optimized inference."""
    
    def __init__(self, model_name: str, num_gpus: int = 4, seed: int = 0):
        # Importing inside or at the top level is fine; assuming vllm is installed.
        from vllm import LLM, SamplingParams
        
        self.llm = LLM(
            model=model_name, 
            tensor_parallel_size=num_gpus, 
            gpu_memory_utilization=0.7, 
            seed=seed,
        )
        self.sampling_params = SamplingParams(
            top_k=50, 
            max_tokens=4096,
            temperature=0.1, 
            top_p=0.95,
        )

    async def generate(self, prompts: List[str], system_prompt: str) -> List[str]:
        # Format messages according to vLLM's chat API requirements
        messages = [
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}] 
            for prompt in prompts
        ]

        # Run the synchronous vLLM call in a thread
        outputs = await asyncio.to_thread(
            self.llm.chat,
            messages=messages, 
            sampling_params=self.sampling_params, 
            use_tqdm=False
        )

        # Extract and return the generated text
        return [output.outputs[0].text for output in outputs]

class OpenAILLM(BaseLLM):
    """LLM implementation utilizing OpenAI's API with asynchronous requests."""
    
    def __init__(
        self, 
        model_name: str = "gpt-4.1", 
        max_workers: int = 10, 
        api_key: str = None,
        base_url: str = None,
    ):
        from openai import AsyncOpenAI
        
        # Falls back to OPENAI_API_KEY environment variable if api_key is None
        self.client = AsyncOpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"), base_url=base_url)
        self.model_name = model_name
        self.max_workers = max_workers

    async def _generate_single(self, prompt: str, system_prompt: str) -> str:
        """Helper method to make a single API call."""
        response = await self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            top_p=0.95,
            max_tokens=4096,
        )
        return response.choices[0].message.content

    async def generate(self, prompts: List[str], system_prompt: str) -> List[str]:
        # Create tasks for all prompts
        tasks = [self._generate_single(p, system_prompt) for p in prompts]
        
        # Gather all results concurrently
        results = await asyncio.gather(*tasks)
        return results