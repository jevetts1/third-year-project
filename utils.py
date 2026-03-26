import os
import subprocess

def setup_free_gpus(num_gpus=1, min_memory_threshold_mb=5000, max_usage_threshold=50):
    """
    Checks available GPUs and sets os.environ['CUDA_VISIBLE_DEVICES'] 
    to a list of GPUs meeting memory and usage thresholds.
    
    Args:
        num_gpus (int): Number of GPUs to allocate.
        min_memory_threshold_mb (float): Minimum required free memory in MB.
        max_usage_threshold (float): Maximum allowed GPU utilisation percentage (0-100).
        
    Returns:
        list: A list of the string indices of the enabled GPUs (e.g., ['0', '2']).
    """
    cmd = [
        'nvidia-smi', 
        '--query-gpu=index,memory.free,utilization.gpu', 
        '--format=csv,nounits,noheader'
    ]
    
    try:
        result = subprocess.check_output(cmd, encoding='utf-8')
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"[GPU Setup] nvidia-smi failed: {e}")
    
    valid_gpus = []
    lines = result.strip().split('\n')

    for line in lines:
        if not line.strip(): 
            continue
        
        parts = line.split(',')
        if len(parts) < 3:
            continue
            
        try:
            gpu_index = parts[0].strip()
            
            free_memory_mib = float(parts[1].strip())
            free_memory_mb = free_memory_mib * 1.048576
            
            util_str = parts[2].strip()
            gpu_usage = float(util_str)
        except ValueError:
            continue
        
        if free_memory_mb >= min_memory_threshold_mb and gpu_usage <= max_usage_threshold:
            valid_gpus.append({
                'index': gpu_index,
                'free_mb': free_memory_mb,
                'usage': gpu_usage
            })
    
    valid_gpus.sort(key=lambda x: (x['usage'], -x['free_mb']))
    
    selected_gpus = [gpu['index'] for gpu in valid_gpus[:num_gpus]]
    
    if len(selected_gpus) < num_gpus:
        raise MemoryError(
            f"[GPU Setup] Found only {len(selected_gpus)} valid GPUs, but {num_gpus} were requested. "
            f"Thresholds: >={min_memory_threshold_mb} MB free, <={max_usage_threshold}% usage."
        )
        
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(selected_gpus)
    print(f"[GPU Setup] Enabled GPUs: {selected_gpus}")
        
    return selected_gpus


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self