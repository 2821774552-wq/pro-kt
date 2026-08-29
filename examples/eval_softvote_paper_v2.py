"""paper_v2 官方软投票评估: ProReasonKT (legacy) 及 PRC 系变体.

对每个 checkpoint, 在深度 1..D 上各推理一次, 概率平均 (soft voting) 后计算
test / window_test 的 AUC 与 ACC, 回写 manifest.json (eval_method=soft_vote_1toN)。

协议说明: 无任何可调参数、不使用验证集; 推理成本为单深度的 D 倍。
"""
import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import json
import argparse
import glob
from pathlib import Path

import numpy as np
import torch
from sklearn import metrics

from pykt.datasets.init_dataset import init_test_datasets
from pykt.models.init_model import load_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def softvote_metrics(model, loader, depths):
    probs = {d: [] for d in depths}
    ys = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            sm = batch["smasks"].bool()
            ys.append(batch["shft_rseqs"][sm].cpu())
            for d in depths:
                model.mean_recurrence = d
                probs[d].append(model(batch)[:, 1:][sm].cpu())
    y = torch.cat(ys).numpy()
    p = np.mean([torch.cat(probs[d]).numpy() for d in depths], axis=0)
    return (metrics.roc_auc_score(y, p), metrics.accuracy_score(y, (p >= 0.5).astype(int)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_dir", type=str, required=True,
                        help="如 saved_model/paper_v2/assist2009/proreasonkt/fold0")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    cfg_path = sorted(glob.glob(str(Path(args.task_dir) / "**" / "config.json"), recursive=True))[0]
    sd = str(Path(cfg_path).parent)
    cfg = json.load(open(cfg_path))
    params, mc, dc = cfg["params"], cfg["model_config"], dict(cfg["data_config"])
    dc["dataset_name"] = params["dataset_name"]
    if not Path(dc["dpath"]).is_absolute():
        dc["dpath"] = str((Path.cwd() / dc["dpath"]).resolve())
    mc.setdefault("seq_len", int(dc.get("maxlen", 200)))

    test_loader, window_loader, *_ = init_test_datasets(dc, params["model_name"], args.batch_size, args=params)
    model = load_model(params["model_name"], mc, dc, params["emb_type"], sd).to(DEVICE)
    model.eval()
    max_d = int(model.step_embeddings.num_embeddings) - 1
    depths = list(range(1, max_d + 1))

    test_auc, test_acc = softvote_metrics(model, test_loader, depths)
    window_auc, window_acc = softvote_metrics(model, window_loader, depths)

    mf_path = Path(args.task_dir) / "manifest.json"
    mf = json.load(open(mf_path)) if mf_path.exists() else {"dataset": params["dataset_name"], "fold": params["fold"]}
    mf.update({"test_auc": test_auc, "test_acc": test_acc,
               "window_test_auc": window_auc, "window_test_acc": window_acc,
               "eval_method": f"soft_vote_1to{max_d}", "depths": depths})
    json.dump(mf, open(mf_path, "w"), indent=2)
    print(f"{params['dataset_name']} fold{params['fold']}: soft_vote {depths[0]}-{depths[-1]} "
          f"test={test_auc:.4f}/{test_acc:.4f} window={window_auc:.4f}/{window_acc:.4f}")


if __name__ == "__main__":
    main()
