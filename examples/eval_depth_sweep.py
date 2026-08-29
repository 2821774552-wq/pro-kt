"""Evaluate a trained recurrent model on the test set at multiple reasoning depths.

Loads each fold's checkpoint, overrides model.mean_recurrence, and reports
test AUC/ACC per depth. Mirrors the masking conventions of
examples/figures/eval_recurrent_step_sweep.py.
"""
import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import json
import argparse
from pathlib import Path

import torch
from sklearn import metrics

from pykt.datasets.init_dataset import init_test_datasets
from pykt.models.init_model import load_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(model, loader):
    ys, ts = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            y = model(batch)[:, 1:]
            sm = batch["smasks"].bool()
            t = batch["shft_rseqs"]
            ys.append(torch.masked_select(y, sm).cpu())
            ts.append(torch.masked_select(t, sm).cpu())
    y = torch.cat(ys).numpy()
    t = torch.cat(ts).numpy()
    return metrics.roc_auc_score(t, y), metrics.accuracy_score(t, (y >= 0.5).astype(int))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dirs", type=str, nargs="+", required=True,
                        help="checkpoint dirs (one per fold)")
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--out", type=str, default=None, help="output json path")
    args = parser.parse_args()

    all_rows = []
    for save_dir in args.save_dirs:
        cfg = json.load(open(Path(save_dir) / "config.json"))
        params, model_config = cfg["params"], cfg["model_config"]
        data_config = dict(cfg["data_config"])
        data_config["dataset_name"] = params["dataset_name"]
        model_name, emb_type, fold = params["model_name"], params["emb_type"], params["fold"]
        if not Path(data_config["dpath"]).is_absolute():
            data_config["dpath"] = str((Path(_REPO_ROOT) / "examples" / data_config["dpath"]).resolve())

        test_loader, _, _, _ = init_test_datasets(data_config, model_name, args.batch_size, args=params)
        # 训练时 seq_len 由 data_config.maxlen 注入但未存入 model_config, 重建模型前回填
        if "seq_len" not in model_config:
            model_config["seq_len"] = int(data_config.get("maxlen", 200))
        model = load_model(model_name, model_config, data_config, emb_type, save_dir).to(DEVICE)
        model.eval()

        max_steps = int(model.step_embeddings.num_embeddings)
        for steps in args.steps:
            assert steps <= max_steps, f"{save_dir}: steps {steps} > trained {max_steps}"
            model.mean_recurrence = steps
            auc, acc = evaluate(model, test_loader)
            row = {"fold": fold, "steps": steps, "auc": auc, "acc": acc,
                   "prc_mode": model_config.get("prc_mode", "legacy")}
            all_rows.append(row)
            print(f"fold={fold} mode={row['prc_mode']:9s} steps={steps} testauc={auc:.4f} testacc={acc:.4f}", flush=True)

    mode = all_rows[0]["prc_mode"] if all_rows else "model"
    out = args.out or str(Path(_REPO_ROOT) / "examples" / "logs" / f"depth_sweep_{mode}.json")
    json.dump(all_rows, open(out, "w"), indent=2)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
