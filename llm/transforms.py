from dataset_generation.generate_dataset import STATS_DICT
from typing import Iterable, Tuple, Dict

def convert_obs_to_llm_format(obs_pair: Tuple[Dict, Dict], blstats_keys: Iterable = None):
    """Expecting obs as a dict with "stats_lists" and "msg_strs" keys."""

    template = (
        "Message: {}\n\n"
        "Statistics: {}"
    )

    stats_texts = ["|".join([f"{key}: {value}" for key, value in zip(blstats_keys or STATS_DICT, obs_stats)]) for obs_stats in obs_pair["stats_lists"]]
    
    return template.format(obs_pair["msg_strs"][0], stats_texts[0]), template.format(obs_pair["msg_strs"][1], stats_texts[1])