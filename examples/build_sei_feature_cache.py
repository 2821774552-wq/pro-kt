import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from pykt.datasets.feature_cache_loader_prefix import ensure_feature_cache_prefix


DEFAULT_DATASETS = [
    "algebra2005",
    "algebra_2008_2009",
    "bridge2algebra2006",
    "assist2009",
    "assist2015",
]


def resolve_path(cfg: dict, key: str) -> str:
    file_name = cfg.get(key)
    if not file_name:
        return ""
    sequence_path = os.path.join(cfg["dpath"], file_name)
    return str(Path(sequence_path).resolve())


def build_for_folds(cfg: dict, sequence_path: str, fold_sets, local_window: int, max_seq_len: int):
    for folds in fold_sets:
        ensure_feature_cache_prefix(
            sequence_path,
            cfg["input_type"],
            folds,
            local_window=local_window,
            max_seq_len=max_seq_len,
        )


def build_dataset(dataset_name: str, data_config: dict, build_test: bool, build_question: bool, local_window: int):
    cfg = dict(data_config[dataset_name])
    max_seq_len = int(cfg.get("maxlen", 200))
    all_folds = set(cfg["folds"])

    train_valid_path = resolve_path(cfg, "train_valid_file")
    if not Path(train_valid_path).exists():
        raise FileNotFoundError(f"Missing train_valid_file: {train_valid_path}")

    print(f"\n=== dataset={dataset_name} ===")
    print(f"train/valid cache source: {train_valid_path}")

    fold_sets = []
    for fold in sorted(all_folds):
        fold_sets.append({fold})
        fold_sets.append(all_folds - {fold})
    build_for_folds(cfg, train_valid_path, fold_sets, local_window, max_seq_len)

    if build_test:
        for key in ["test_file", "test_window_file"]:
            path = resolve_path(cfg, key)
            if path:
                if not Path(path).exists():
                    raise FileNotFoundError(f"Missing {key}: {path}")
                print(f"test cache source ({key}): {path}")
                build_for_folds(cfg, path, [{-1}], local_window, max_seq_len)

        if build_question:
            for key in ["test_question_file", "test_question_window_file"]:
                path = resolve_path(cfg, key)
                if path:
                    if not Path(path).exists():
                        raise FileNotFoundError(f"Missing {key}: {path}")
                    print(f"question cache source ({key}): {path}")
                    build_for_folds(cfg, path, [{-1}], local_window, max_seq_len)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="append", dest="datasets", help="Repeatable dataset selector.")
    parser.add_argument("--build_test", type=int, default=1, help="Whether to build test/test_window caches. Default: 1")
    parser.add_argument("--include_question", action="store_true", help="Also build question-level test caches if configured.")
    parser.add_argument("--local_window", type=int, default=10)
    args = parser.parse_args()

    config_path = Path(__file__).resolve().parent.parent / "configs" / "data_config.json"
    with open(config_path, "r", encoding="utf8") as fin:
        data_config = json.load(fin)

    datasets = args.datasets if args.datasets else DEFAULT_DATASETS
    for dataset_name in datasets:
        if dataset_name not in data_config:
            raise KeyError(f"Unknown dataset: {dataset_name}")
        build_dataset(
            dataset_name,
            data_config,
            build_test=bool(args.build_test),
            build_question=args.include_question,
            local_window=args.local_window,
        )

    print("\nStrict-prefix feature cache build finished.")


if __name__ == "__main__":
    main()
