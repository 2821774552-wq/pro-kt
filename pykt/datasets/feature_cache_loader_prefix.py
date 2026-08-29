import math
import os
from contextlib import contextmanager
from typing import Iterable, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data_loader import KTDataset as BaseKTDataset


@contextmanager
def torch_cpu_fallback():
    original_torch_load = torch.load

    def wrapped_torch_load(*args, **kwargs):
        try:
            return original_torch_load(*args, **kwargs)
        except RuntimeError as exc:
            if "Attempting to deserialize object on a CUDA device" not in str(exc):
                raise
            if len(args) > 0 and hasattr(args[0], "seek"):
                args[0].seek(0)
            kwargs = dict(kwargs)
            kwargs["map_location"] = torch.device("cpu")
            return original_torch_load(*args, **kwargs)

    torch.load = wrapped_torch_load
    try:
        yield
    finally:
        torch.load = original_torch_load


def folds_to_suffix(folds: Iterable[int]) -> str:
    folds = sorted(list(folds))
    return "_" + "_".join([str(fold) for fold in folds])


def feature_cache_path_prefix(sequence_path: str, folds: Iterable[int]) -> str:
    return sequence_path + folds_to_suffix(folds) + "_lite_feature_prefix_cache.pkl"


def ensure_feature_cache_prefix(sequence_path: str, input_type, folds, local_window: int = 10, max_seq_len: int = 200) -> str:
    target_path = feature_cache_path_prefix(sequence_path, folds)
    if os.path.exists(target_path):
        print(f"Prefix feature cache already exists: {target_path}")
        return target_path

    print(f"Building prefix feature cache: {target_path}")
    dataset = KTDataset(sequence_path, input_type, set(folds))
    cache = compute_feature_stats_from_dori_prefix(dataset.dori, local_window=local_window, max_seq_len=max_seq_len)
    pd.to_pickle(cache.cpu(), target_path)
    print(f"Saved prefix feature cache: {target_path}, shape={tuple(cache.shape)}")
    return target_path


def _build_full_sequences(dori: dict, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mask = dori["masks"][index].float()
    concepts = dori["cseqs"][index].long()
    responses = dori["rseqs"][index].float()

    q_data = torch.cat((concepts[:1], concepts[1:] * mask.long()), dim=0)
    target = torch.cat((responses[:1], responses[1:] * mask), dim=0)

    if "tseqs" in dori and isinstance(dori["tseqs"], torch.Tensor) and dori["tseqs"].dim() == 2 and dori["tseqs"].size(1) > 0:
        tseqs = dori["tseqs"][index].float()
        t_data = torch.cat((tseqs[:1], tseqs[1:] * mask), dim=0)
    else:
        t_data = torch.zeros_like(target)

    return q_data, target, t_data


def compute_feature_stats_from_dori_prefix(dori: dict, local_window: int = 10, max_seq_len: int = 200) -> torch.Tensor:
    num_samples = len(dori["rseqs"])
    seq_len = dori["rseqs"].shape[1]
    all_features = torch.zeros((num_samples, seq_len, 6), dtype=torch.float32)

    progress = torch.arange(seq_len, dtype=torch.float32) / float(max(1, max_seq_len))

    progress_bar = tqdm(range(num_samples), desc="prefix-feature-cache", unit="seq", leave=False)
    for idx in progress_bar:
        q_data, target, t_data = _build_full_sequences(dori, idx)
        q_data = q_data.cpu()
        target = target.cpu().float()
        t_data = t_data.cpu().float()

        cumsum = target.cumsum(dim=0)
        prev_correct = torch.cat([torch.zeros(1), cumsum[:-1]], dim=0)
        counts = torch.arange(seq_len, dtype=torch.float32)
        global_rate = prev_correct / counts.clamp(min=1.0)

        padded = torch.cat([torch.zeros(1), cumsum], dim=0)
        recent_rate = torch.zeros(seq_len, dtype=torch.float32)
        for pos in range(seq_len):
            start = max(0, pos - local_window)
            total = padded[pos] - padded[start]
            denom = float(max(1, pos - start))
            recent_rate[pos] = total / denom

        concept_mastery = torch.zeros(seq_len, dtype=torch.float32)
        repeat_count = torch.zeros(seq_len, dtype=torch.float32)
        concept_stats = {}
        for pos in range(seq_len):
            concept = int(q_data[pos].item())
            seen, correct = concept_stats.get(concept, (0, 0.0))
            if seen > 0:
                concept_mastery[pos] = correct / seen
            repeat_count[pos] = math.log1p(seen)
            concept_stats[concept] = (seen + 1, correct + float(target[pos].item()))

        prev_t = torch.cat([t_data[:1], t_data[:-1]], dim=0)
        time_gap = torch.log1p(torch.clamp(t_data - prev_t, min=0.0))

        all_features[idx] = torch.stack(
            [global_rate, recent_rate, concept_mastery, repeat_count, time_gap, progress],
            dim=-1,
        )

    return all_features


class KTDataset(BaseKTDataset):
    def __init__(self, *args, **kwargs):
        with torch_cpu_fallback():
            super().__init__(*args, **kwargs)


class KTDatasetFeatureCachePrefix(KTDataset):
    def __init__(self, file_path, input_type, folds, qtest=False, use_semantic_aug=False, semantic_seed=0):
        super().__init__(
            file_path=file_path,
            input_type=input_type,
            folds=folds,
            qtest=qtest,
            use_semantic_aug=use_semantic_aug,
            semantic_seed=semantic_seed,
        )
        self.cache_path = feature_cache_path_prefix(file_path, folds)
        if not os.path.exists(self.cache_path):
            raise FileNotFoundError(
                f"Missing prefix feature cache: {self.cache_path}. Run the prefix cache builder first."
            )
        self.feature_stats = pd.read_pickle(self.cache_path)
        if isinstance(self.feature_stats, list):
            self.feature_stats = torch.stack(self.feature_stats, dim=0)
        if len(self.feature_stats) != len(self.dori["rseqs"]):
            raise ValueError("Prefix feature cache size mismatch with dataset size.")

    def __getitem__(self, index):
        if not self.qtest:
            dcur = super().__getitem__(index)
            dcur["feature_stats"] = self.feature_stats[index]
            return dcur
        dcur, dqtest = super().__getitem__(index)
        dcur["feature_stats"] = self.feature_stats[index]
        return dcur, dqtest


def init_dataset4train_feature_cache_prefix(dataset_name, data_config, fold, batch_size, semantic_seed=0):
    data_config = data_config[dataset_name]
    all_folds = set(data_config["folds"])
    file_path = os.path.join(data_config["dpath"], data_config["train_valid_file"])

    curvalid = KTDatasetFeatureCachePrefix(file_path, data_config["input_type"], {fold})
    curtrain = KTDatasetFeatureCachePrefix(
        file_path,
        data_config["input_type"],
        all_folds - {fold},
        use_semantic_aug=True,
        semantic_seed=semantic_seed,
    )

    train_loader = DataLoader(curtrain, batch_size=batch_size)
    valid_loader = DataLoader(curvalid, batch_size=batch_size)
    return train_loader, valid_loader
