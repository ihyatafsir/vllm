# SPDX-License-Identifier: Apache-2.0
"""
vllm_rootformer_v26/vllm_adapter_v26.py
=======================================
CUDA-Graph-Safe, Zero-Sync 3-Pillar `Rootformer v26` (`114.91M` params) Adapter for
`vLLM` V1 `Qwen4ExpForConditionalGeneration` / `Qwen4ExpModel`:
  - Pillar B1: 10 `Qwen4ExpQSAAttention` layers (`3, 7, 11, 15, 19, 23, 27, 31, 35, 39`)
               `qkv[:, :9216]` gated-Q/K/V injection + `o_proj` causal `r_stream` advance
  - Pillar B2: 30 `QwenGatedDeltaNetAttention` layers contextual root+syntax residual bridges
  - Pillar C:  32 `Qwen4ExpSparseMoeBlock` / `Qwen4ExpMegaMoeBlock` layers (`8..39`)
               4-Expert Top-2 SwiGLU Arabic-Session Root-Expert Bank (handles both
               `torch.Tensor` and `GatedSharedMoEOutput(routed, shared, shared_gate)`)

Guarantees:
  - `0` `.item()` GPU->CPU syncs and `0` dynamic tensor shapes inside `forward()` ->
    100% compatible with `CUDAGraphMode.FULL`, `CUDAGraphMode.PIECEWISE`, and eager!
  - `torch.where(ar_mask_bool, base + delta, base)` across all 3 pillars ->
    exact IEEE-754 `0.000000` bitwise identity on every non-Arabic token, even inside
    mixed `[English, Arabic]` continuous batches or captured CUDA graphs!
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

FULL_ATTN_LAYERS_QWEN4: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
GDN_LINEAR_LAYERS_QWEN4: Tuple[int, ...] = tuple(i for i in range(40) if i not in FULL_ATTN_LAYERS_QWEN4)
ARABIC_MOE_LAYERS_QWEN4: Tuple[int, ...] = tuple(range(8, 40))

NUM_NAZM_ROLES = 13
NUM_OP_CLASSES = 6
HARAKAT_FEAT_DIM = 8


class _RMSNorm(nn.Module):
    """Exact match to `rootformer_native.models.RMSNorm` (`eps=1e-6`, FP32 variance)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class _VllmCompositionalRootEncoder(nn.Module):
    """
    Exact weight- and math-identical CUDA-graph-safe mirror of `CompositionalRootEncoder27B`
    (`PHON_V8_DIM=22` + `TASRIF_FEAT_DIM=20`, `0` `.item()` calls, `persistent=False` buffers).
    """

    def __init__(
        self,
        phon_v8_table: torch.Tensor,
        tasrif_fn: Any,
        d_rad: int = 48,
        d_root: int = 128,
        d_root_key: int = 64,
    ):
        super().__init__()
        self.d_rad = int(d_rad)
        self.d_root = int(d_root)
        self.d_root_key = int(d_root_key)
        self._tasrif_fn = tasrif_fn
        phon_dim = int(phon_v8_table.size(1))  # 22
        tasrif_dim = 20

        self.register_buffer("phon_v8_table", phon_v8_table.float().clone(), persistent=False)
        self.rad_emb = nn.Embedding(30, self.d_rad, padding_idx=0)
        self.slot_emb = nn.Embedding(5, self.d_rad)
        in_dim = 5 * (self.d_rad + phon_dim) + tasrif_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, self.d_root),
            nn.SiLU(),
            _RMSNorm(self.d_root),
            nn.Linear(self.d_root, self.d_root),
            _RMSNorm(self.d_root),
        )
        self.to_key = nn.Linear(self.d_root, self.d_root_key, bias=False)

    def encode_2d(self, radicals_2d: torch.Tensor, arity_1d: torch.Tensor) -> torch.Tensor:
        r_f = radicals_2d.reshape(-1, 5).long().clamp(0, 29)
        a_f = arity_1d.reshape(-1).long()
        slot_idx = torch.arange(5, device=r_f.device).unsqueeze(0)
        active = (slot_idx < a_f.unsqueeze(1)) & (r_f > 0)
        re = self.rad_emb(r_f) + self.slot_emb(slot_idx)
        ph = self.phon_v8_table[r_f].to(re.dtype)
        feat_slots = torch.cat([re, ph], dim=-1) * active.to(re.dtype).unsqueeze(-1)
        tasrif = self._tasrif_fn(r_f, a_f, dtype=re.dtype)
        x = torch.cat([feat_slots.reshape(r_f.size(0), -1), tasrif], dim=-1)
        return self.mlp(x)


class VllmQwen4RootformerAdapterV3(nn.Module):
    """
    Native `vLLM` V1 40-layer `Rootformer v26` Adapter (`114,912,176` params = `229.85 MB` BF16).
    """

    def __init__(
        self,
        cfg: Dict[str, Any],
        phon_v8_table: torch.Tensor,
        wazn_struct_table: torch.Tensor,
        tasrif_fn: Any,
    ):
        super().__init__()
        self.d_model = int(cfg["d_model"])
        self.n_full_layers = int(cfg["n_full_layers"])
        self.n_gdn_layers = int(cfg["n_gdn_layers"])
        self.n_moe_layers = int(cfg["n_moe_layers"])
        self.n_heads = int(cfg["n_heads"])
        self.n_kv_heads = int(cfg["n_kv_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.d_sem = int(cfg["d_sem"])
        self.d_syn = int(cfg["d_syn"])
        self.d_rad = int(cfg["d_rad"])
        self.d_gov_op = int(cfg["d_gov_op"])
        self.d_gdn_mid = int(cfg["d_gdn_mid"])
        self.n_ar_experts = int(cfg["n_ar_experts"])
        self.ar_expert_top_k = int(cfg["ar_expert_top_k"])
        self.d_ar_expert_inter = int(cfg["d_ar_expert_inter"])

        self.half_q_dim = (self.n_heads // 2) * self.head_dim
        self.half_kv_dim = (self.n_kv_heads // 2) * self.head_dim
        self.main_qkv_dim = 2 * self.n_heads * self.head_dim + 2 * self.n_kv_heads * self.head_dim  # 9216

        wazn_struct_dim = int(wazn_struct_table.size(1))
        self.root_encoder = _VllmCompositionalRootEncoder(
            phon_v8_table=phon_v8_table,
            tasrif_fn=tasrif_fn,
            d_rad=self.d_rad,
            d_root=self.d_sem,
            d_root_key=64,
        )
        self.register_buffer("wazn_struct_table", wazn_struct_table.float().clone(), persistent=False)

        self.role_emb = nn.Embedding(NUM_NAZM_ROLES + 2, self.d_syn)
        self.gov_op_emb = nn.Embedding(NUM_OP_CLASSES + 2, self.d_gov_op)
        syn_in_dim = self.d_syn + self.d_gov_op + wazn_struct_dim + 2 + HARAKAT_FEAT_DIM + 2
        self.syn_in = nn.Sequential(
            nn.Linear(syn_in_dim, self.d_syn),
            nn.SiLU(),
            _RMSNorm(self.d_syn),
        )
        self.r_in_norm = _RMSNorm(self.d_sem)
        self.s_in_norm = _RMSNorm(self.d_syn)

        # Pillar B1 (10 QSA full-attention layers)
        self.rq_proj = nn.ModuleList([nn.Linear(self.d_sem, self.half_q_dim, bias=False) for _ in range(self.n_full_layers)])
        self.rk_proj = nn.ModuleList([nn.Linear(self.d_sem, self.half_kv_dim, bias=False) for _ in range(self.n_full_layers)])
        self.rv_proj = nn.ModuleList([nn.Linear(self.d_sem, self.half_kv_dim, bias=False) for _ in range(self.n_full_layers)])
        self.sq_proj = nn.ModuleList([nn.Linear(self.d_syn, self.half_q_dim, bias=False) for _ in range(self.n_full_layers)])
        self.sk_proj = nn.ModuleList([nn.Linear(self.d_syn, self.half_kv_dim, bias=False) for _ in range(self.n_full_layers)])
        self.sv_proj = nn.ModuleList([nn.Linear(self.d_syn, self.half_kv_dim, bias=False) for _ in range(self.n_full_layers)])

        self.r_upd_down = nn.ModuleList([nn.Linear(self.d_model, self.d_sem, bias=False) for _ in range(self.n_full_layers)])
        self.r_upd_norm = nn.ModuleList([_RMSNorm(self.d_sem) for _ in range(self.n_full_layers)])
        self.r_upd_up = nn.ModuleList([nn.Linear(self.d_sem, self.d_sem, bias=False) for _ in range(self.n_full_layers)])
        self.r_upd_gate = nn.Parameter(torch.full((self.n_full_layers, 1, 1, self.d_sem), 0.1))

        # Pillar B2 (30 GatedDeltaNet linear-attention layers)
        self.gdn_rs_proj = nn.ModuleList([nn.Linear(self.d_sem + self.d_syn, self.d_gdn_mid, bias=False) for _ in range(self.n_gdn_layers)])
        self.gdn_ctx_proj = nn.ModuleList([nn.Linear(self.d_model, self.d_gdn_mid, bias=False) for _ in range(self.n_gdn_layers)])
        self.gdn_mid_norm = nn.ModuleList([_RMSNorm(self.d_gdn_mid) for _ in range(self.n_gdn_layers)])
        self.gdn_up_proj = nn.ModuleList([nn.Linear(self.d_gdn_mid, self.d_model, bias=False) for _ in range(self.n_gdn_layers)])

        # Pillar C (32 4-Expert SwiGLU Arabic-Session MoE layers L8..39)
        self.ar_moe_router = nn.ModuleList(
            [nn.Linear(self.d_sem + self.d_syn + self.d_model, self.n_ar_experts, bias=False) for _ in range(self.n_moe_layers)]
        )
        self.ar_moe_gate_up = nn.ParameterList(
            [nn.Parameter(torch.empty(self.n_ar_experts, 2 * self.d_ar_expert_inter, self.d_model)) for _ in range(self.n_moe_layers)]
        )
        self.ar_moe_down = nn.ParameterList(
            [nn.Parameter(torch.zeros(self.n_ar_experts, self.d_model, self.d_ar_expert_inter)) for _ in range(self.n_moe_layers)]
        )

        # Fixed-address static GPU buffers populated by `RootformerQwen4ModelState.prepare_inputs`
        self.max_tokens_alloc: int = 0
        self.feat_rads: Optional[torch.Tensor] = None
        self.feat_arity: Optional[torch.Tensor] = None
        self.feat_wazn: Optional[torch.Tensor] = None
        self.feat_role: Optional[torch.Tensor] = None
        self.feat_lgo: Optional[torch.Tensor] = None
        self.feat_gov_dist: Optional[torch.Tensor] = None
        self.feat_harakat: Optional[torch.Tensor] = None
        self.feat_is_ar_word: Optional[torch.Tensor] = None
        self.feat_ar_sess: Optional[torch.Tensor] = None

        # Active forward-pass 2D stream views (rebound at start of Qwen4ExpModel.forward)
        self.enabled: bool = True
        self.eager_skip_batch: bool = False
        self._r_slots: Dict[int, torch.Tensor] = {}
        self._s_cur: Optional[torch.Tensor] = None
        self._ar_mask_bool: Optional[torch.Tensor] = None  # [T, 1] bool

    def allocate_static_feature_buffers(self, max_num_batched_tokens: int, device: torch.device) -> None:
        if self.max_tokens_alloc >= max_num_batched_tokens and self.feat_rads is not None:
            return
        M = int(max_num_batched_tokens)
        self.max_tokens_alloc = M
        self.feat_rads = torch.zeros((M, 5), dtype=torch.int32, device=device)
        self.feat_arity = torch.zeros((M,), dtype=torch.int32, device=device)
        self.feat_wazn = torch.full((M,), -1, dtype=torch.int32, device=device)
        self.feat_role = torch.zeros((M,), dtype=torch.int32, device=device)
        self.feat_lgo = torch.zeros((M,), dtype=torch.int32, device=device)
        self.feat_gov_dist = torch.zeros((M,), dtype=torch.int32, device=device)
        self.feat_harakat = torch.zeros((M, HARAKAT_FEAT_DIM), dtype=torch.float32, device=device)
        self.feat_is_ar_word = torch.zeros((M,), dtype=torch.bool, device=device)
        self.feat_ar_sess = torch.zeros((M,), dtype=torch.bool, device=device)

    def zero_static_feature_buffers(self, num_tokens: int) -> None:
        assert self.feat_rads is not None
        T = min(int(num_tokens), self.max_tokens_alloc)
        self.feat_rads[:T].zero_()
        self.feat_arity[:T].zero_()
        self.feat_wazn[:T].fill_(-1)
        self.feat_role[:T].zero_()
        self.feat_lgo[:T].zero_()
        self.feat_gov_dist[:T].zero_()
        self.feat_harakat[:T].zero_()
        self.feat_is_ar_word[:T].zero_()
        self.feat_ar_sess[:T].zero_()

    def should_skip_eager(self) -> bool:
        if not self.enabled:
            return True
        if self.eager_skip_batch and (not torch.cuda.is_current_stream_capturing()):
            return True
        return False

    def begin_model_forward(self, num_tokens: int) -> None:
        """
        Computes `(r0 [T, 128], s0 [T, 64], ar_mask_bool [T, 1])` directly from the
        fixed-address static feature buffers (`0` `.item()` syncs, 100% CUDA-graph safe!).
        """
        if self.should_skip_eager() or self.feat_rads is None:
            self._r_slots.clear()
            self._s_cur = None
            self._ar_mask_bool = None
            return

        T = int(num_tokens)
        rads = self.feat_rads[:T]
        arity = self.feat_arity[:T]
        wz_idx = self.feat_wazn[:T].long().clamp(0, self.wazn_struct_table.size(0) - 1)
        roles = self.feat_role[:T].long().clamp(0, NUM_NAZM_ROLES + 1)
        lgo = self.feat_lgo[:T].long().clamp(0, NUM_OP_CLASSES + 1)
        gd = self.feat_gov_dist[:T].to(torch.float32).clamp(min=0.0)
        har_raw = self.feat_harakat[:T]
        is_ar_word_b = self.feat_is_ar_word[:T]
        ar_sess_b = self.feat_ar_sess[:T]

        is_morph_b = arity > 0
        ar_mask_bool = ar_sess_b.unsqueeze(-1)  # [T, 1] bool
        is_ar_word_f = is_ar_word_b.unsqueeze(-1)
        is_downstream_f = (ar_sess_b & (~is_ar_word_b)).unsqueeze(-1)

        e_root = self.root_encoder.encode_2d(rads, arity)
        r0 = self.r_in_norm(e_root) * is_morph_b.unsqueeze(-1).to(e_root.dtype)

        role_e = self.role_emb(roles)
        wt_dt = role_e.dtype
        gov_op_e = self.gov_op_emb(lgo).to(wt_dt)
        wazn_f = self.wazn_struct_table[wz_idx].to(dtype=wt_dt)
        gov_f = torch.stack([torch.log1p(gd) / 4.0, (gd > 0).float()], dim=-1).to(wt_dt)
        har_f = har_raw.to(dtype=wt_dt)
        phase_f = torch.cat([is_ar_word_f.to(wt_dt), is_downstream_f.to(wt_dt)], dim=-1)

        syn_cat = torch.cat([role_e, gov_op_e, wazn_f, gov_f, har_f, phase_f], dim=-1)
        s0 = self.s_in_norm(self.syn_in(syn_cat)) * ar_mask_bool.to(wt_dt)

        self._r_slots = {0: r0}
        self._s_cur = s0
        self._ar_mask_bool = ar_mask_bool

    def end_model_forward(self) -> None:
        self._r_slots.clear()
        self._s_cur = None
        self._ar_mask_bool = None

    def _get_r(self, slot_idx: int) -> Optional[torch.Tensor]:
        if not self._r_slots:
            return None
        return self._r_slots.get(int(slot_idx), self._r_slots.get(0))

    def apply_qkv_delta_2d(self, slot_idx: int, qkv: torch.Tensor) -> torch.Tensor:
        """
        Pillar B1 Q/K/V residual injection into `Qwen4ExpQSAAttention`'s `[T, 9216 (+ index_qk)]`
        `qkv` tensor, leaving `projected_qk` untouched and preserving exact `0.0` IEEE-754 bits
        on every non-Arabic token via `torch.where`.
        """
        r = self._get_r(slot_idx)
        s = self._s_cur
        m_bool = self._ar_mask_bool
        if r is None or s is None or m_bool is None:
            return qkv

        T = qkv.shape[0]
        if r.shape[0] != T:
            return qkv

        w_dt = self.rq_proj[slot_idx].weight.dtype
        r_w = r.to(w_dt)
        s_w = s.to(w_dt)

        dq = torch.cat([self.rq_proj[slot_idx](r_w), self.sq_proj[slot_idx](s_w)], dim=-1)  # [T, 4096]
        dq_h = dq.view(T, self.n_heads, self.head_dim)
        dq_gated = torch.cat([dq_h, torch.zeros_like(dq_h)], dim=-1).reshape(T, 2 * self.n_heads * self.head_dim)

        dk = torch.cat([self.rk_proj[slot_idx](r_w), self.sk_proj[slot_idx](s_w)], dim=-1)  # [T, 512]
        dv = torch.cat([self.rv_proj[slot_idx](r_w), self.sv_proj[slot_idx](s_w)], dim=-1)  # [T, 512]
        dqkv_main = torch.cat([dq_gated, dk, dv], dim=-1).to(qkv.dtype)  # [T, 9216]

        if qkv.shape[-1] == self.main_qkv_dim:
            return torch.where(m_bool, qkv + dqkv_main, qkv)

        qkv_main = qkv[:, : self.main_qkv_dim]
        qkv_idx = qkv[:, self.main_qkv_dim :]
        qkv_main_new = torch.where(m_bool, qkv_main + dqkv_main, qkv_main)
        return torch.cat([qkv_main_new, qkv_idx], dim=-1)

    def advance_r_stream_2d(self, slot_idx: int, attn_out: torch.Tensor) -> None:
        r_in = self._get_r(slot_idx)
        m_bool = self._ar_mask_bool
        if r_in is None or m_bool is None or r_in.shape[0] != attn_out.shape[0]:
            return
        w_dt = self.r_upd_down[slot_idx].weight.dtype
        upd = self.r_upd_up[slot_idx](
            F.silu(self.r_upd_norm[slot_idx](self.r_upd_down[slot_idx](attn_out.to(w_dt))))
        )
        g = torch.tanh(self.r_upd_gate[slot_idx].to(w_dt)).reshape(1, -1)
        r_cand = r_in + g * upd
        self._r_slots[int(slot_idx) + 1] = torch.where(m_bool, r_cand, r_in)

    def apply_gdn_delta_2d(self, gdn_idx: int, full_slot_idx: int, attn_out: torch.Tensor) -> torch.Tensor:
        r = self._get_r(full_slot_idx)
        s = self._s_cur
        m_bool = self._ar_mask_bool
        if r is None or s is None or m_bool is None or r.shape[0] != attn_out.shape[0]:
            return attn_out
        w_dt = self.gdn_rs_proj[gdn_idx].weight.dtype
        rs_cat = torch.cat([r.to(w_dt), s.to(w_dt)], dim=-1)
        mid = self.gdn_rs_proj[gdn_idx](rs_cat) + self.gdn_ctx_proj[gdn_idx](attn_out.to(w_dt))
        mid = F.silu(self.gdn_mid_norm[gdn_idx](mid))
        delta = self.gdn_up_proj[gdn_idx](mid).to(attn_out.dtype)
        return torch.where(m_bool, attn_out + delta, attn_out)

    def apply_ar_moe_delta_2d(
        self,
        moe_idx: int,
        full_slot_idx: int,
        block_input: torch.Tensor,
        mlp_out: Any,
    ) -> Any:
        """
        CUDA-graph-safe sync-free 4-Expert Top-2 SwiGLU Arabic-Session MoE injection.
        Supports both `torch.Tensor` and `GatedSharedMoEOutput(routed, shared, shared_gate)`.
        """
        r = self._get_r(full_slot_idx)
        s = self._s_cur
        m_bool = self._ar_mask_bool
        if r is None or s is None or m_bool is None or r.shape[0] != block_input.shape[0]:
            return mlp_out

        router = self.ar_moe_router[moe_idx]
        w_dt = router.weight.dtype
        rout_in = torch.cat([r.to(w_dt), s.to(w_dt), block_input.to(w_dt)], dim=-1)
        logits = router(rout_in).float()
        probs = F.softmax(logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, k=self.ar_expert_top_k, dim=-1)
        top_w = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        gu_all = self.ar_moe_gate_up[moe_idx]
        dn_all = self.ar_moe_down[moe_idx]
        h_w = block_input.to(gu_all.dtype)
        T = h_w.shape[0]

        # Static-shape dense 4-expert GEMM (4 experts * 256 = 1024 cols -> ~4 us on Blackwell, 0 dynamic shapes!)
        gu = torch.einsum("nd,kod->nko", h_w, gu_all)  # [T, 4, 256]
        gate, up = gu.chunk(2, dim=-1)
        act = F.silu(gate) * up  # [T, 4, 128]
        w_full = torch.zeros((T, self.n_ar_experts), device=h_w.device, dtype=top_w.dtype)
        w_full.scatter_add_(1, top_idx, top_w)
        act_w = act * w_full.to(act.dtype).unsqueeze(-1)
        ar_out = torch.einsum("nki,kdi->nd", act_w, dn_all)

        if hasattr(mlp_out, "routed") and hasattr(mlp_out, "shared") and hasattr(mlp_out, "shared_gate"):
            routed = mlp_out.routed
            routed_new = torch.where(m_bool, routed + ar_out.to(routed.dtype), routed)
            return type(mlp_out)(routed_new, mlp_out.shared, mlp_out.shared_gate)

        return torch.where(m_bool, mlp_out + ar_out.to(mlp_out.dtype), mlp_out)


def resolve_v26_release_dir(repo_or_dir: Optional[str | Path] = None) -> Path:
    if repo_or_dir is None:
        repo_or_dir = "enver/rootformer-qwen4-35b-a3b"
    p = Path(repo_or_dir)
    if p.exists() and (p / "config.json").exists():
        return p
    from huggingface_hub import hf_hub_download, snapshot_download

    hf_hub_download(repo_id=str(repo_or_dir), filename="config.json")
    return Path(snapshot_download(repo_id=str(repo_or_dir)))


def load_vllm_adapter_v26(
    release_dir_or_repo: Optional[str | Path] = None,
    device: torch.device | str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    verify_sha256: bool = True,
) -> Tuple[VllmQwen4RootformerAdapterV3, Path, Dict[str, Any]]:
    """
    Loads `VllmQwen4RootformerAdapterV3` from a local `Rootformer v26` directory or
    `enver/rootformer-qwen4-35b-a3b` on Hugging Face Hub and verifies SHA-256 + keys.
    """
    import sys

    rel_dir = resolve_v26_release_dir(release_dir_or_repo)
    cfg = json.loads((rel_dir / "config.json").read_text(encoding="utf-8"))
    weights_path = rel_dir / cfg["weights_file"]

    if verify_sha256 and cfg.get("weights_sha256"):
        h = hashlib.sha256()
        with weights_path.open("rb") as f:
            while chunk := f.read(8 * 1024 * 1024):
                h.update(chunk)
        got = h.hexdigest()
        exp = str(cfg["weights_sha256"])
        if got != exp:
            raise RuntimeError(f"Rootformer v26 weights SHA-256 mismatch: expected {exp}, got {got}")

    code_dir = rel_dir / "code"
    if code_dir.exists():
        for sp in (str(code_dir), str(code_dir / "RootformerAnalyzer_pkg")):
            if sp not in sys.path:
                sys.path.insert(0, sp)

    from rootformer_native.phonology_v8 import (
        _get_tasrif_luts,
        build_articulatory_v8_table,
        build_wazn_structural_table,
        extract_tasrif_root_features,
    )
    from turn81_rootformer_17_13_27b.r1h_27b_adapter import _get_default_codec_v22

    codec = _get_default_codec_v22()
    phon_tbl = build_articulatory_v8_table()
    wazn_tbl = build_wazn_structural_table(codec.wazn_vocab, pad_to_size=max(1024, len(codec.wazn_vocab)))

    dev = torch.device(device)
    # Pre-warm Tasrif device LUTs outside CUDA-graph capture!
    _get_tasrif_luts(dev)

    adapter = VllmQwen4RootformerAdapterV3(
        cfg=cfg,
        phon_v8_table=phon_tbl,
        wazn_struct_table=wazn_tbl,
        tasrif_fn=extract_tasrif_root_features,
    ).to(device=dev, dtype=dtype)

    sd = load_file(str(weights_path), device="cpu")
    missing, unexpected = adapter.load_state_dict(sd, strict=False)
    bad_missing = [k for k in missing if "phon_v8_table" not in k and "wazn_struct_table" not in k]
    if bad_missing or unexpected:
        raise RuntimeError(f"VllmQwen4RootformerAdapterV3 load mismatch: missing={bad_missing}, unexpected={unexpected}")
    adapter.eval()
    for p in adapter.parameters():
        p.requires_grad_(False)
    return adapter, rel_dir, cfg
