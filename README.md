# ProReasonKT

A Progressive Multi-Step Reasoning Framework for Knowledge Tracing.

## Install

```bash
conda create -n proreasonkt python=3.9
conda activate proreasonkt
pip install torch
pip install -e .
```

## Train

```bash
cd examples
python wandb_proreasonkt_train.py --dataset_name assist2009 --fold 0 --use_wandb 0
```

## Evaluate

```bash
# depth sweep
python eval_depth_sweep.py --save_dirs saved_model/<ckpt_dir>

# soft voting (official)
python eval_softvote_paper_v2.py --task_dir saved_model/<ckpt_dir>
```
