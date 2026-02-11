import os
import subprocess

def setup_free_gpus(min_memory_threshold_mib=7900):
    """
    Checks available GPUs and sets os.environ['CUDA_VISIBLE_DEVICES'] 
    to a list of GPUs that have at least `min_memory_threshold_mib` free memory.
    
    Args:
        min_memory_threshold_mib (int): The minimum required free memory in MiB.
        
    Returns:
        list: A list of the string indices of the enabled GPUs (e.g., ['0', '2']).
    """
    cmd = [
        'nvidia-smi', 
        '--query-gpu=index,memory.free', 
        '--format=csv,nounits,noheader'
    ]
    result = subprocess.check_output(cmd, encoding='utf-8')
    
    free_gpus = []
    lines = result.strip().split('\n')

    def mib2mb(mib):
        return mib / 1.048576
    
    for line in lines:
        if not line: continue
        
        parts = line.split(',')
        gpu_index = parts[0].strip()
        free_memory = int(parts[1].strip())
        
        if free_memory >= mib2mb(min_memory_threshold_mib):
            free_gpus.append(gpu_index)
    
    if free_gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(free_gpus)
        print(f"[GPU Setup] Enabled GPUs: {free_gpus}")
    else:
        raise MemoryError(f"[GPU Setup] No GPUs found with >= {min_memory_threshold_mib} MiB free memory. Aborting.")
        
    return free_gpus


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self
