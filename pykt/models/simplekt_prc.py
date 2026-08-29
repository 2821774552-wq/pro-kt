import math

import torch
from torch import nn

from .simplekt import Architecture, simpleKT


class SimpleKT_PRC(simpleKT):
    """SimpleKT with recurrent refinement only.

    Keeps the original SimpleKT input/query design and output head.
    Adds only iterative core-block refinement after the initial pre_block output.
    No step embeddings, no query fusion, no feature augmentation, no extra alignment loss.
    """

    def __init__(
        self,
        *args,
        mean_recurrence=3,
        sampling_scheme="uniform",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.model_name = "simplekt_prc"
        self.mean_recurrence = mean_recurrence
        self.sampling_scheme = sampling_scheme
        self.alpha = 0.0
        self.gamma = 0.0

        self.core_block = Architecture(
            n_question=self.n_question,
            n_blocks=len(self.model.blocks_2),
            n_heads=self.model.blocks_2[0].masked_attn_head.h if len(self.model.blocks_2) > 0 else 1,
            dropout=self.dropout,
            d_model=self.model.d_model,
            d_feature=self.model.d_model // self.model.blocks_2[0].masked_attn_head.h if len(self.model.blocks_2) > 0 else self.model.d_model,
            d_ff=self.model.blocks_2[0].linear1.out_features if len(self.model.blocks_2) > 0 else self.model.d_model,
            kq_same=self.kq_same,
            model_type="simplekt",
            seq_len=self.model.position_emb.weight.size(1),
            apply_pos_emb=False,
        )

    @torch.no_grad()
    def randomized_iteration_sampler(self):
        if self.training:
            if "uniform" in self.sampling_scheme:
                steps = torch.randint(low=1, high=max(2, 1 + self.mean_recurrence * 2), size=(1,))
            elif "poisson-lognormal" in self.sampling_scheme:
                sigma = 0.5
                mu = math.log(max(1, self.mean_recurrence)) - (sigma ** 2 / 2)
                rate = torch.zeros((1,)).log_normal_(mean=mu, std=sigma)
                steps = torch.poisson(torch.tensor([rate], dtype=torch.float)) + 1
                steps = torch.minimum(steps, torch.as_tensor(max(1, 3 * self.mean_recurrence)))
            elif "poisson-bounded" in self.sampling_scheme:
                steps = torch.minimum(
                    torch.poisson(torch.tensor([self.mean_recurrence], dtype=torch.float)),
                    torch.as_tensor(max(1, 2 * self.mean_recurrence)),
                )
            elif "non-recurrent" in self.sampling_scheme:
                steps = torch.as_tensor(1)
            else:
                steps = torch.as_tensor(max(1, self.mean_recurrence))
        else:
            steps = torch.as_tensor(max(1, self.mean_recurrence))
        return steps.squeeze().to(dtype=torch.long)

    def recurrent_forward(self, pre_output, q_embed_data, num_steps=None):
        if num_steps is None:
            num_steps = self.randomized_iteration_sampler()
        if isinstance(num_steps, torch.Tensor):
            num_steps = int(num_steps.item())
        num_steps = max(1, num_steps)

        states = pre_output
        for _ in range(num_steps - 1):
            states = self.core_block(states, pre_output)

        concat_q = torch.cat([states, q_embed_data], dim=-1)
        output = self.out(concat_q).squeeze(-1)
        preds = torch.sigmoid(output)
        return preds, concat_q

    def forward(self, dcur, qtest=False, train=False):
        q, c, r = dcur["qseqs"].long(), dcur["cseqs"].long(), dcur["rseqs"].long()
        qshft, cshft, rshft = dcur["shft_qseqs"].long(), dcur["shft_cseqs"].long(), dcur["shft_rseqs"].long()
        pid_data = torch.cat((q[:, 0:1], qshft), dim=1)
        q_data = torch.cat((c[:, 0:1], cshft), dim=1)
        target = torch.cat((r[:, 0:1], rshft), dim=1)

        if self.emb_type.startswith("qid"):
            q_embed_data, qa_embed_data = self.base_emb(q_data, target)
        else:
            raise ValueError(f"Unsupported emb_type for simplekt_prc: {self.emb_type}")

        if self.n_pid > 0 and self.emb_type.find("norasch") == -1:
            q_embed_diff_data = self.q_embed_diff(q_data)
            pid_embed_data = self.difficult_param(pid_data)
            q_embed_data = q_embed_data + pid_embed_data * q_embed_diff_data

            if self.emb_type.find("aktrasch") != -1:
                qa_embed_diff_data = self.qa_embed_diff(target)
                qa_embed_data = qa_embed_data + pid_embed_data * (qa_embed_diff_data + q_embed_diff_data)

        pre_output = self.model(q_embed_data, qa_embed_data)
        preds, concat_q = self.recurrent_forward(pre_output, q_embed_data)

        if train:
            return preds, 0.0, 0.0
        if qtest:
            return preds, concat_q
        return preds
