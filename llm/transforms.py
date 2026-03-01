from dataset_generation.generate_dataset import STATS_DICT
from typing import Iterable, Tuple, Dict

def convert_obs_to_llm_format(obs_pair: Tuple[Dict, Dict], blstats_keys: Iterable = None):
    """Expecting obs as a dict with "stats_lists" and "msg_strs" keys."""

    template = (
        "Message: {}\n\n"
        "Statistics: {}"
    )

    # Make sure that keys are in the default order (as in STATS_DICT) so they are formatted correctly for LLM
    if blstats_keys is not None:
        ordered_keys = [STATS_DICT[idx] for idx in [STATS_DICT.index(key) for key in blstats_keys]]
    else:
        ordered_keys = STATS_DICT

    stats_texts = [" | ".join([f"{key}: {value}" for key, value in zip(ordered_keys, obs_stats)]) for obs_stats in obs_pair["stats_lists"]]
    
    return template.format(obs_pair["msg_strs"][0], stats_texts[0]), template.format(obs_pair["msg_strs"][1], stats_texts[1])