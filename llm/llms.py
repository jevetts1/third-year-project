import os
import concurrent.futures
from abc import ABC, abstractmethod
from typing import List

class BaseLLM(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    def generate(self, prompts: List[str], system_prompt: str) -> List[str]:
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

    def generate(self, prompts: List[str], system_prompt: str) -> List[str]:
        # Format messages according to vLLM's chat API requirements
        messages = [
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}] 
            for prompt in prompts
        ]

        outputs = self.llm.chat(
            messages=messages, 
            sampling_params=self.sampling_params, 
            use_tqdm=False
        )

        # Extract and return the generated text
        return [output.outputs[0].text for output in outputs]

class OpenAILLM(BaseLLM):
    """LLM implementation utilizing OpenAI's API with concurrent requests."""
    
    def __init__(self, model_name: str = "gpt-4.1", max_workers: int = 10, api_key: str = None):
        from openai import OpenAI
        
        # Falls back to OPENAI_API_KEY environment variable if api_key is None
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model_name = model_name
        self.max_workers = max_workers

    def _generate_single(self, prompt: str, system_prompt: str) -> str:
        """Helper method to make a single API call."""
        response = self.client.chat.completions.create(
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

    def generate(self, prompts: List[str], system_prompt: str) -> List[str]:
        results = []
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [executor.submit(self._generate_single, p, system_prompt) for p in prompts]
            for future in futures:
                results.append(future.result())
                
        return results

class GoogleLLM(BaseLLM):
    """LLM implementation utilising Google's GenAI API with concurrent requests."""
    
    def __init__(
        self, 
        model_name: str = "gemini-3-flash-preview", 
        max_workers: int = 10, 
        api_key: str = None, 
        use_search: bool = False, 
        thinking_level: str = None
    ):
        from google import genai
        
        self.client = genai.Client(api_key=api_key or os.environ.get("GOOGLE_API_KEY"))
        self.model_name = model_name
        self.max_workers = max_workers
        self.use_search = use_search
        self.thinking_level = thinking_level

    def _generate_single(self, prompt: str, system_prompt: str) -> str:
        from google.genai import types
        
        # Configure request, natively handling the system instruction
        config_kwargs = {
            "system_instruction": system_prompt,
            "temperature": 0.0,
            "top_p": 0.95,
        }
        
        # Optionally add the thinking configuration
        if self.thinking_level:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
            # When utilizing high reasoning models, it's often best practice to omit manual temperature overrides
            config_kwargs.pop("temperature", None)
            config_kwargs.pop("top_p", None)
            
        # Optionally add Google Search grounding
        if self.use_search:
            config_kwargs["tools"] = [types.Tool(googleSearch=types.GoogleSearch())]
            
        config = types.GenerateContentConfig(**config_kwargs)

        # Using standard text generation (not streaming) to match BaseLLM interface
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=config,
        )
        return response.text

    def generate(self, prompts: List[str], system_prompt: str) -> List[str]:
        results = []
        
        # Use a ThreadPoolExecutor to handle concurrent network requests
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Using map preserves the order of the inputs
            futures = [executor.submit(self._generate_single, p, system_prompt) for p in prompts]
            for future in futures:
                results.append(future.result())
                
        return results