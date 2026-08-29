"""Generate questions_concepts.pt for DenoiseKT (paper_v2 port).

官方脚本托管在 Google Drive（本机不可达），此处按模型语义确定性重建：
  B[q, c] = 1  若 question q 覆盖 concept c（从全部 sequence csv 的 q/c 对提取）
  A = normalize_rows(binarize(B @ B.T))   # question-question 共概念图
  保存为 torch sparse COO tensor (num_q, num_q)

该构造记录于 paper_v2 的 port 说明中，属于 deterministic adaptation。
"""
import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import json
import numpy as np
import pandas as pd
import torch

FILES = ["train_valid_sequences.csv", "test_sequences.csv"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    args = parser.parse_args()

    dpath = _os.path.join(_REPO_ROOT, "data", args.dataset)
    keyid = json.load(open(_os.path.join(dpath, "keyid2idx.json")))
    num_q = len(keyid["questions"])
    num_c = len(keyid["concepts"])
    print(f"{args.dataset}: num_q={num_q}, num_c={num_c}")

    pairs = set()
    for fname in FILES:
        f = _os.path.join(dpath, fname)
        if not _os.path.exists(f):
            continue
        df = pd.read_csv(f, usecols=["questions", "concepts"])
        for qs_raw, cs_raw in zip(df["questions"].astype(str), df["concepts"].astype(str)):
            qs = qs_raw.split(",")
            cs = cs_raw.split(",")
            for t in range(min(len(qs), len(cs))):
                if qs[t] in ("-1", "", "nan") or cs[t] in ("-1", "", "nan"):
                    continue
                qid = int(qs[t])
                for c in cs[t].split("--"):
                    if c not in ("-1", "", "nan"):
                        pairs.add((qid, int(c)))
    print(f"q-c pairs: {len(pairs)}")

    q2c = {}
    for q, c in pairs:
        q2c.setdefault(q, []).append(c)

    # 稀疏构建 A = B B^T (二值化), 行归一化
    indices_i, indices_j, values = [], [], []
    qlist = sorted(q2c.keys())
    c2qs = {}
    for q in qlist:
        for c in q2c[q]:
            c2qs.setdefault(c, []).append(q)
    neighbors = {}
    for q in qlist:
        nb = set()
        for c in q2c[q]:
            nb.update(c2qs[c])
        if nb:
            deg = len(nb)
            for j in nb:
                neighbors.setdefault(q, []).append((j, 1.0 / deg))
    for q, edges in neighbors.items():
        for j, v in edges:
            indices_i.append(q)
            indices_j.append(j)
            values.append(v)
    idx = torch.tensor([indices_i, indices_j], dtype=torch.long)
    val = torch.tensor(values, dtype=torch.float32)
    A = torch.sparse_coo_tensor(idx, val, (num_q, num_q)).coalesce()
    out = _os.path.join(dpath, "questions_concepts.pt")
    torch.save(A, out)
    print(f"saved {out}: shape=({num_q},{num_q}), nnz={A._nnz()}, "
          f"avg_neighbors={A._nnz()/max(1,len(qlist)):.1f}")


if __name__ == "__main__":
    main()
