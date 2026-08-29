import math

import torch
from torch import nn

from .simplekt import simpleKT


class SimpleKT_SEI_Head(simpleKT):
    """SimpleKT baseline with repaired prefix features concatenated only at the prediction head."""

    def __init__(self, *args, local_window=10, feature_dropout=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_name = "simplekt_sei_head"
        self.local_window = local_window
        self.max_seq_len = int(self.model.position_emb.weight.size(1))
        self.d_model = self.model.d_model
        self.feature_proj = nn.Sequential(
            nn.Linear(6, self.d_model),
            nn.ReLU(),
            nn.Dropout(feature_dropout),
            nn.Linear(self.d_model, self.d_model),
        )
        self.out = nn.Sequential(
            nn.Linear(self.d_model + self.d_model + self.d_model, 512), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(256, 1)
        )

    def compute_statistics_features(self, q_data, target, dcur):
        if "feature_stats" in dcur:
            return dcur["feature_stats"].to(q_data.device).float()

        batch_size, seq_len = q_data.shape
        device = q_data.device
        target_f = target.float()

        cumsum = target_f.cumsum(dim=1)
        prev_correct = torch.cat([torch.zeros_like(target_f[:, :1]), cumsum[:, :-1]], dim=1)
        counts = torch.arange(seq_len, device=device, dtype=target_f.dtype).unsqueeze(0).expand(batch_size, -1)
        global_rate = prev_correct / counts.clamp(min=1.0)

        padded = torch.cat([torch.zeros(batch_size, 1, device=device, dtype=target_f.dtype), cumsum], dim=1)
        recent_correct = []
        for idx in range(seq_len):
            start = max(0, idx - self.local_window)
            total = padded[:, idx] - padded[:, start]
            denom = float(max(1, idx - start))
            recent_correct.append((total / denom).unsqueeze(1))
        recent_rate = torch.cat(recent_correct, dim=1)

        concept_mastery = torch.zeros_like(target_f)
        repeat_count = torch.zeros_like(target_f)
        for b in range(batch_size):
            concept_stats = {}
            for t in range(seq_len):
                concept = int(q_data[b, t].item())
                seen, correct = concept_stats.get(concept, (0, 0.0))
                if seen > 0:
                    concept_mastery[b, t] = correct / seen
                repeat_count[b, t] = math.log1p(seen)
                concept_stats[concept] = (seen + 1, correct + float(target_f[b, t].item()))

        if (
            "tseqs" in dcur and "shft_tseqs" in dcur
            and dcur["tseqs"].dim() == 2 and dcur["shft_tseqs"].dim() == 2
            and dcur["tseqs"].size(1) > 0
        ):
            full_t = torch.cat((dcur["tseqs"][:, 0:1], dcur["shft_tseqs"]), dim=1).float().to(device)
            if full_t.size(1) > 0:
                prev_t = torch.cat((full_t[:, :1], full_t[:, :-1]), dim=1)
                time_gap = torch.log1p(torch.clamp(full_t - prev_t, min=0.0))
            else:
                time_gap = torch.zeros_like(target_f)
        else:
            time_gap = torch.zeros_like(target_f)

        progress = (
            torch.arange(seq_len, device=device, dtype=target_f.dtype).unsqueeze(0).expand(batch_size, -1)
            / float(max(1, self.max_seq_len))
        )

        return torch.stack(
            [global_rate, recent_rate, concept_mastery, repeat_count, time_gap, progress],
            dim=-1,
        )

    def forward(self, dcur, qtest=False, train=False):
        q, c, r = dcur["qseqs"].long(), dcur["cseqs"].long(), dcur["rseqs"].long()
        qshft, cshft, rshft = dcur["shft_qseqs"].long(), dcur["shft_cseqs"].long(), dcur["shft_rseqs"].long()
        pid_data = torch.cat((q[:, 0:1], qshft), dim=1)
        q_data = torch.cat((c[:, 0:1], cshft), dim=1)
        target = torch.cat((r[:, 0:1], rshft), dim=1)

        if self.emb_type.startswith("qid"):
            q_embed_data, qa_embed_data = self.base_emb(q_data, target)
        else:
            raise ValueError(f"Unsupported emb_type for simplekt_sei_head: {self.emb_type}")

        if self.n_pid > 0 and self.emb_type.find("norasch") == -1:
            q_embed_diff_data = self.q_embed_diff(q_data)
            pid_embed_data = self.difficult_param(pid_data)
            q_embed_data = q_embed_data + pid_embed_data * q_embed_diff_data

            if self.emb_type.find("aktrasch") != -1:
                qa_embed_diff_data = self.qa_embed_diff(target)
                qa_embed_data = qa_embed_data + pid_embed_data * (qa_embed_diff_data + q_embed_diff_data)

        stat_features = self.compute_statistics_features(q_data, target, dcur)
        stat_embed = self.feature_proj(stat_features)

        d_output = self.model(q_embed_data, qa_embed_data)
        concat_q = torch.cat([d_output, q_embed_data, stat_embed], dim=-1)
        preds = torch.sigmoid(self.out(concat_q).squeeze(-1))

        if train:
            return preds, 0.0, 0.0
        if qtest:
            return preds, concat_q
        return preds
