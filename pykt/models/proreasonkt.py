"""
ProReasonKT: A Progressive Multi-Step Reasoning Framework for Knowledge Tracing.

Two registered model names:

- ``proreasonkt_no_sei`` -> :class:`ProReasonKTNoSEI`
    The "+ PRC + HCQ" ablation variant of the paper: a parameter-shared
    recurrent reasoning core (PRC) over an initial contextual evidence base,
    entered through a history-conditioned query (HCQ).

- ``proreasonkt`` -> :class:`ProReasonKT`
    The full model. Extends the above with the Statistical Evidence Injector
    (SEI): six strict-prefix statistics (global accuracy, local-window
    accuracy, concept mastery, concept repetition, time interval, sequence
    progress) projected by a 2-layer MLP and injected on the exercise side,
    the interaction side, and the history (query) side.
"""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .simplekt import Architecture


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ProReasonKTNoSEI(nn.Module):
    def __init__(
        self,
        n_question,
        n_pid,
        d_model,
        n_blocks,
        dropout,
        d_ff=256,
        num_attn_heads=8,
        seq_len=200,
        kq_same=1,
        final_fc_dim=512,
        final_fc_dim2=256,
        separate_qa=False,
        emb_type="qid",
        emb_path="",
        mean_recurrence=3,
        sampling_scheme="uniform",
        state_init_method="zero",
        state_std=0.02,
        state_scale=1.0,
        adapter_type="linear",
        query_fusion="gate",
        prc_mode="legacy",
        update_rule="scalar",
        use_hcq=1,
        stacked_core=0,
        **kwargs,
    ):
        super().__init__()
        self.model_name = "proreasonkt_no_sei"
        print(f"model_name: {self.model_name}, emb_type: {emb_type}")

        self.n_question = n_question
        self.n_pid = n_pid
        self.dropout = dropout
        self.kq_same = kq_same
        self.separate_qa = separate_qa
        self.emb_type = emb_type
        self.d_model = d_model

        self.mean_recurrence = mean_recurrence
        self.sampling_scheme = sampling_scheme
        self.state_init_method = state_init_method
        self.state_std = state_std
        self.state_scale = state_scale
        self.adapter_type = adapter_type
        self.query_fusion = query_fusion
        self.prc_mode = prc_mode
        self.update_rule = update_rule
        self.use_hcq = bool(int(use_hcq))
        self.stacked_core = bool(int(stacked_core))

        # 机制分析插桩（默认惰性）: 捕获逐步注意力 / 干预指定 step 的检索 / query 冻结
        self._capture_attn = False
        self._captured_attn = []
        self._step_ban_mask = None
        self._query_freeze = False
        self._capture_states = False
        self._captured_states = []
        self._state_reset = False

        if update_rule == "vector_gate":
            # g_l = sigmoid(W_g[S_{l-1}; C_l]); S_l = LN(S_{l-1} + g_l * C_l)
            self.update_gate = nn.Linear(2 * d_model, d_model)
        
        # 添加 alpha 和 gamma 属性用于损失计算（即使为 0）
        self.alpha = 0.0
        self.gamma = 0.0

        embed_l = d_model

        if self.n_pid > 0:
            if emb_type.find("scalar") != -1:
                self.difficult_param = nn.Embedding(self.n_pid + 1, 1)
            else:
                self.difficult_param = nn.Embedding(self.n_pid + 1, embed_l)
            self.q_embed_diff = nn.Embedding(self.n_question + 1, embed_l)
            self.qa_embed_diff = nn.Embedding(2 * self.n_question + 1, embed_l)

        if emb_type.startswith("qid"):
            self.q_embed = nn.Embedding(self.n_question, embed_l)
            if self.separate_qa:
                self.qa_embed = nn.Embedding(2 * self.n_question + 1, embed_l)
            else:
                self.qa_embed = nn.Embedding(2, embed_l)

        # pre_block：带历史感知 query
        self.pre_block = Architecture(
            n_question=n_question,
            n_blocks=n_blocks,
            n_heads=num_attn_heads,
            dropout=dropout,
            d_model=d_model,
            d_feature=d_model / num_attn_heads,
            d_ff=d_ff,
            kq_same=self.kq_same,
            model_type="simplekt",
            seq_len=seq_len,
            apply_pos_emb=True,
        )

        # core_block：不带历史感知，简化版
        self.core_block = Architecture(
            n_question=n_question,
            n_blocks=n_blocks,
            n_heads=num_attn_heads,
            dropout=dropout,
            d_model=d_model,
            d_feature=d_model / num_attn_heads,
            d_ff=d_ff,
            kq_same=self.kq_same,
            model_type="simplekt",
            seq_len=seq_len,
            apply_pos_emb=False,
        )

        # 机制对照 (递归 vs 堆叠): 独立参数的多份 core block
        if self.stacked_core:
            self.core_stack = nn.ModuleList([
                Architecture(n_question=n_question, n_blocks=n_blocks, n_heads=num_attn_heads,
                             dropout=dropout, d_model=d_model, d_feature=d_model / num_attn_heads,
                             d_ff=d_ff, kq_same=self.kq_same, model_type="simplekt",
                             seq_len=seq_len, apply_pos_emb=False)
                for _ in range(max(1, int(mean_recurrence)))
            ])

        # 状态融合适配器
        if adapter_type == "concat":
            self.adapter = nn.Linear(2 * d_model, d_model)
        elif adapter_type == "add":
            self.adapter = None
        elif adapter_type == "linear":
            self.adapter = nn.Parameter(torch.tensor(0.0), requires_grad=True)
        else:
            raise ValueError(f"Unknown adapter type: {adapter_type}")

        self.state_norm = nn.LayerNorm(d_model)

        # 步位置编码（核心组件 3）
        self.max_steps = mean_recurrence * 2 + 1
        self.step_embeddings = nn.Embedding(self.max_steps, d_model)

        # 输出层
        self.out = nn.Sequential(
            nn.Linear(d_model + embed_l, final_fc_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(final_fc_dim, final_fc_dim2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(final_fc_dim2, 1),
        )

        # 历史感知 query 门控（核心组件 2）
        if query_fusion == "gate":
            self.query_gate = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, 1),
                nn.Sigmoid()
            )
        elif query_fusion == "add":
            self.query_proj = nn.Linear(d_model, d_model)

        self.reset()

    def reset(self):
        for p in self.parameters():
            if p.dim() > 0 and self.n_pid > 0 and p.size(0) == self.n_pid + 1:
                torch.nn.init.constant_(p, 0.0)

    def base_emb(self, q_data, target):
        q_embed_data = self.q_embed(q_data)
        if self.separate_qa:
            qa_data = q_data + self.n_question * target
            qa_embed_data = self.qa_embed(qa_data)
        else:
            qa_embed_data = self.qa_embed(target) + q_embed_data
        return q_embed_data, qa_embed_data

    @torch.no_grad()
    def randomized_iteration_sampler(self):
        """采样迭代步数（核心组件 1）"""
        if self.training:
            if "uniform" in self.sampling_scheme:
                t = torch.randint(low=1, high=max(2, 1 + self.mean_recurrence * 2), size=(1,))
            elif "poisson-lognormal" in self.sampling_scheme:
                sigma = 0.5
                mu = math.log(max(1, self.mean_recurrence)) - (sigma ** 2 / 2)
                rate = torch.zeros((1,)).log_normal_(mean=mu, std=sigma)
                t = torch.poisson(torch.tensor([rate], dtype=torch.float)) + 1
                t = torch.minimum(t, torch.as_tensor(max(1, 3 * self.mean_recurrence)))
            elif "poisson-bounded" in self.sampling_scheme:
                t = torch.minimum(
                    torch.poisson(torch.tensor([self.mean_recurrence], dtype=torch.float)),
                    torch.as_tensor(max(1, 2 * self.mean_recurrence)),
                )
            elif "non-recurrent" in self.sampling_scheme:
                t = torch.as_tensor(1)
            else:
                t = torch.as_tensor(max(1, self.mean_recurrence))
        else:
            t = torch.as_tensor(max(1, self.mean_recurrence))
        return t.squeeze().to(dtype=torch.long)

    def initialize_state(self, hidden_states):
        """初始化状态向量"""
        x = torch.zeros_like(hidden_states)
        if self.state_init_method == "normal":
            torch.nn.init.trunc_normal_(x, mean=0.0, std=self.state_std, a=-3 * self.state_std, b=3 * self.state_std)
        return self.state_scale * x

    def fuse_state(self, states, pre_output):
        """融合状态和 pre_output"""
        if self.adapter_type == "concat":
            states = self.adapter(torch.cat([states, pre_output], dim=-1))
        elif self.adapter_type == "add":
            states = (states + pre_output) / 2
        elif self.adapter_type == "linear":
            gate = torch.sigmoid(self.adapter)
            states = gate * states + (1 - gate) * pre_output
        return self.state_norm(states)

    def retrieve_from_memory(self, states, memory, ban_mask=None):
        """C_l = MHA(Q=S_{l-1}, K=V=memory)：reasoning state 主动检索历史证据"""
        x = states
        last_attn = None
        for block in self.core_block.blocks_2:
            x, last_attn = block(mask=0, query=x, key=memory, values=memory,
                                 apply_pos=True, ban_mask=ban_mask, return_attn=True)
        if self._capture_attn:
            self._captured_attn.append(last_attn)
        return x

    def recurrent_forward(self, pre_output, q_embed_data, num_steps=None, init_states=None, return_all_states=False, memory=None):
        """多步迭代推理（核心组件 1 + 3）

        prc_mode:
          - legacy:        Q=K=state, V=pre_output (原论文 PRC)
          - retrieval:     Q=state, K=V=pre_output, S_0=HCQ query
          - retrieval_qa:  Q=state, K=V=interaction memory (QA'), S_0=HCQ query
        update_rule (retrieval 系):
          - scalar:      原融合适配器 fuse_state
          - vector_gate: g_l=sigmoid(W_g[S;C]), S_l=LN(S + g_l*C)
        """
        if memory is None:
            memory = pre_output
        if init_states is None:
            states = self.initialize_state(pre_output)
        else:
            states = init_states

        if num_steps is None:
            num_steps = self.randomized_iteration_sampler()
        if isinstance(num_steps, torch.Tensor):
            num_steps = int(num_steps.item())
        num_steps = max(1, num_steps)

        all_step_states = []
        for step_idx in range(num_steps):
            # 机制实验C (state-reset counterfactual): 每步回到初始状态, 破坏跨步传递
            if self._state_reset and step_idx >= 1:
                states = self.initialize_state(pre_output)
            # 注入步位置信息（核心组件 3：步位置编码）
            step_emb = self.step_embeddings(
                torch.tensor(step_idx, device=pre_output.device)
            )

            if self.prc_mode in ("retrieval", "retrieval_qa"):
                # C_l = MHA(S_{l-1}, M, M); S_l = Update(S_{l-1}, C_l)
                # 机制干预: 仅在 step_idx==1 生效（屏蔽"第二跳新检索"的证据）
                ban = self._step_ban_mask if (step_idx == 1 and self._step_ban_mask is not None) else None
                # query-freeze 对照: step>=1 的检索 query 冻结为 S_0，state 仍照常更新
                q_step = init_states if (self._query_freeze and step_idx >= 1 and init_states is not None) else states
                content = self.retrieve_from_memory(q_step, memory, ban_mask=ban)
                cand = content + step_emb
                if self.update_rule == "vector_gate":
                    g = torch.sigmoid(self.update_gate(torch.cat([states, cand], dim=-1)))
                    states = self.state_norm(states + g * cand)
                else:
                    states = self.fuse_state(states, cand)
            else:
                # 融合状态和 pre_output
                states = self.fuse_state(states, pre_output + step_emb)
                ban = self._step_ban_mask if (step_idx == 1 and self._step_ban_mask is not None) else None
                if self.stacked_core:
                    # 机制对照: 每步用独立参数的块 (不共享), 深度超过块数时复用最后一块
                    blk = self.core_stack[min(step_idx, len(self.core_stack) - 1)]
                    if self._capture_attn or ban is not None:
                        states, attn = blk(states, pre_output, return_attn=True, ban_mask=ban)
                        if self._capture_attn:
                            self._captured_attn.append(attn)
                    else:
                        states = blk(states, pre_output)
                elif self._capture_attn or ban is not None:
                    states, attn = self.core_block(states, pre_output, return_attn=True, ban_mask=ban)
                    if self._capture_attn:
                        self._captured_attn.append(attn)
                else:
                    states = self.core_block(states, pre_output)
            all_step_states.append(states)

        if self._capture_states:
            self._captured_states = all_step_states
        d_output = states
        concat_q = torch.cat([d_output, q_embed_data], dim=-1)
        output = self.out(concat_q).squeeze(-1)
        preds = torch.sigmoid(output)

        if return_all_states:
            return preds, concat_q, all_step_states
        return preds, concat_q, None

    def _build_input_triplet(self, qseqs, cseqs, rseqs, shft_qseqs, shft_cseqs, shft_rseqs):
        """构建输入三元组"""
        pid_data = torch.cat((qseqs[:, 0:1], shft_qseqs), dim=1)
        q_data = torch.cat((cseqs[:, 0:1], shft_cseqs), dim=1)
        target = torch.cat((rseqs[:, 0:1], shft_rseqs), dim=1)
        return pid_data, q_data, target

    def _embed_inputs(self, pid_data, q_data, target):
        """嵌入输入"""
        if self.emb_type.startswith("qid"):
            q_embed_data, qa_embed_data = self.base_emb(q_data, target)
        else:
            raise ValueError(f"Unsupported emb_type for proreasonkt_no_sei: {self.emb_type}")

        if self.n_pid > 0 and self.emb_type.find("norasch") == -1:
            q_embed_diff_data = self.q_embed_diff(q_data)
            pid_embed_data = self.difficult_param(pid_data)
            q_embed_data = q_embed_data + pid_embed_data * q_embed_diff_data

            if self.emb_type.find("aktrasch") != -1:
                qa_embed_diff_data = self.qa_embed_diff(target)
                qa_embed_data = qa_embed_data + pid_embed_data * (qa_embed_diff_data + q_embed_diff_data)

        return q_embed_data, qa_embed_data

    def forward(self, dcur, qtest=False, train=False):
        """前向传播"""
        q, c, r = dcur["qseqs"].long(), dcur["cseqs"].long(), dcur["rseqs"].long()
        qshft, cshft, rshft = dcur["shft_qseqs"].long(), dcur["shft_cseqs"].long(), dcur["shft_rseqs"].long()

        pid_data, q_data, target = self._build_input_triplet(q, c, r, qshft, cshft, rshft)
        q_embed_data, qa_embed_data = self._embed_inputs(pid_data, q_data, target)

        # 核心组件 2：历史感知 query
        qa_embed_prev = torch.cat([
            torch.zeros_like(qa_embed_data[:, :1, :]),
            qa_embed_data[:, :-1, :]
        ], dim=1)

        if not self.use_hcq:
            query = q_embed_data  # A1 消融: Base exercise query, 不含历史条件信息
        elif self.query_fusion == "gate":
            gate = self.query_gate(torch.cat([q_embed_data, qa_embed_prev], dim=-1))
            query = gate * q_embed_data + (1 - gate) * qa_embed_prev
        elif self.query_fusion == "add":
            query = self.query_proj(q_embed_data + qa_embed_prev)
        else:
            query = q_embed_data

        # retrieval_qa: S_0=HCQ query, K=V=QA'（interaction-level memory），不经过 pre_block
        if self.prc_mode == "retrieval_qa":
            init_states, memory = query, qa_embed_data
            preds, concat_q, _ = self.recurrent_forward(query, q_embed_data, init_states=init_states, memory=memory)
        else:
            pre_output = self.pre_block(query, qa_embed_data)
            # retrieval 模式下 S_0 = HCQ query（历史条件查询），legacy 模式 S_0 = 0
            init_states = query if self.prc_mode == "retrieval" else None
            preds, concat_q, _ = self.recurrent_forward(pre_output, q_embed_data, init_states=init_states)

        if train:
            return preds, 0.0, 0.0  # 无对齐损失，无时序平滑

        if qtest:
            return preds, concat_q
        return preds


# ---------------------------------------------------------------------------
# SEI: Statistical Evidence Injector (full ProReasonKT)
# ---------------------------------------------------------------------------
import math

import torch
from torch import nn



class ProReasonKT(ProReasonKTNoSEI):
    """Lite with strict prefix-only statistical feature augmentation."""

    def __init__(self, *args, local_window=10, feature_dropout=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_name = "proreasonkt"
        self.local_window = local_window
        self.max_seq_len = int(self.pre_block.position_emb.weight.size(1))
        self.feature_proj = nn.Sequential(
            nn.Linear(6, self.d_model),
            nn.ReLU(),
            nn.Dropout(feature_dropout),
            nn.Linear(self.d_model, self.d_model),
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

        pid_data, q_data, target = self._build_input_triplet(q, c, r, qshft, cshft, rshft)
        q_embed_data, qa_embed_data = self._embed_inputs(pid_data, q_data, target)

        stat_features = self.compute_statistics_features(q_data, target, dcur)
        stat_embed = self.feature_proj(stat_features)
        q_embed_data = q_embed_data + stat_embed

        qa_embed_prev = torch.cat([
            torch.zeros_like(qa_embed_data[:, :1, :]),
            qa_embed_data[:, :-1, :],
        ], dim=1)
        stat_prev = torch.cat([
            torch.zeros_like(stat_embed[:, :1, :]),
            stat_embed[:, :-1, :],
        ], dim=1)
        history = qa_embed_prev + stat_prev

        if self.query_fusion == "gate":
            gate = self.query_gate(torch.cat([q_embed_data, history], dim=-1))
            query = gate * q_embed_data + (1 - gate) * history
        elif self.query_fusion == "add":
            query = self.query_proj(q_embed_data + history)
        else:
            query = q_embed_data

        # retrieval_qa: S_0=HCQ query, K=V=QA'+SEI（interaction-level memory），不经过 pre_block
        if self.prc_mode == "retrieval_qa":
            init_states, memory = query, qa_embed_data + stat_embed
            preds, concat_q, _ = self.recurrent_forward(query, q_embed_data, init_states=init_states, memory=memory)
        else:
            pre_output = self.pre_block(query, qa_embed_data + stat_embed)
            # retrieval 模式下 S_0 = HCQ query（历史条件查询），legacy 模式 S_0 = 0
            init_states = query if self.prc_mode == "retrieval" else None
            preds, concat_q, _ = self.recurrent_forward(pre_output, q_embed_data, init_states=init_states)

        if train:
            return preds, 0.0, 0.0

        if qtest:
            return preds, concat_q
        return preds
