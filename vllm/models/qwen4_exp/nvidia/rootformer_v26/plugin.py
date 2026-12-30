# SPDX-License-Identifier: Apache-2.0
"""
vllm_rootformer_v26/plugin.py
=============================
Native `vLLM` V1 Plugin & Model-Runner Integration for `Rootformer v26`
(`enver/rootformer-qwen4-35b-a3b` on `Qwen/Qwen4-35B-A3B`).

Registered via `[project.entry-points."vllm.general_plugins"]` so `vLLM` V1
automatically loads it in parent `LLM` / `vllm serve` AND every spawned
`EngineCore` / `WorkerProc` GPU worker subprocess!

Key implementation guarantees:
  1. Adapter references are stored in non-`nn.Module` 1-tuples (`_rf_v26_box = (adapter,)`)
     so `AutoWeightsLoader` sees 100% native `Qwen4ExpModel.named_parameters()` with zero
     unloaded-parameter errors.
  2. Adapter + 8 MB GPU word hash table are initialized in `Qwen4ExpModelState.__init__`
     right after base weights finish loading onto `device` and right before `vLLM`'s
     KV-cache memory profiler (`profile_run`) and CUDA-graph capture (`capture_model`).
  3. Supports 1-GPU 96 GB lossless BF16 serving via `engram_config={"cpu_offload": True}`
     (zero-copy UVA pinned host Layer-1 PLE prefetch) + `language_model_only=True`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from .gpu_aligner import DEFAULT_TABLE_NPZ, GpuCausalBPEAlignerV26
from .vllm_adapter_v26 import (
    ARABIC_MOE_LAYERS_QWEN4,
    FULL_ATTN_LAYERS_QWEN4,
    GDN_LINEAR_LAYERS_QWEN4,
    VllmQwen4RootformerAdapterV3,
    load_vllm_adapter_v26,
)

_PATCHED: bool = False
_RUNTIME_ENABLED_OVERRIDE: Optional[bool] = None
_ACTIVE_ADAPTERS: List[VllmQwen4RootformerAdapterV3] = []


def is_rootformer_v26_enabled() -> bool:
    if _RUNTIME_ENABLED_OVERRIDE is not None:
        return bool(_RUNTIME_ENABLED_OVERRIDE)
    env_en = os.environ.get("VLLM_ROOTFORMER_V26_ENABLE")
    if env_en is not None:
        return env_en.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(os.environ.get("VLLM_ROOTFORMER_V26_ADAPTER"))


def set_rootformer_v26_enabled(enabled: bool) -> None:
    """Toggles `Rootformer v26` adapter execution at runtime (`False` = 100% Stock Qwen4)."""
    global _RUNTIME_ENABLED_OVERRIDE
    _RUNTIME_ENABLED_OVERRIDE = bool(enabled)
    for ad in _ACTIVE_ADAPTERS:
        ad.enabled = bool(enabled)


def make_vllm_96gb_engine_kwargs(
    base_model: str = "Qwen/Qwen4-35B-A3B",
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.90,
) -> Dict[str, Any]:
    """Recommended lossless BF16 + UVA pinned-host PLE kwargs for 1x 96 GB GPUs."""
    return {
        "model": base_model,
        "dtype": "bfloat16",
        "language_model_only": True,
        "engram_config": {"cpu_offload": True},
        "max_model_len": int(max_model_len),
        "gpu_memory_utilization": float(gpu_memory_utilization),
    }


def _get_boxed_adapter(obj: Any) -> Optional[VllmQwen4RootformerAdapterV3]:
    box = getattr(obj, "_rf_v26_box", None)
    return box[0] if box else None


def _find_qwen4_tokenizer_json(vllm_config: Any) -> Path:
    model_path = Path(str(vllm_config.model_config.tokenizer or vllm_config.model_config.model))
    if model_path.exists():
        for cand in (
            model_path / "tokenizer-compat" / "tokenizer.json",
            model_path / "tokenizer.json",
        ):
            if cand.exists():
                return cand
    from huggingface_hub import hf_hub_download

    repo_id = str(vllm_config.model_config.tokenizer or vllm_config.model_config.model)
    try:
        return Path(hf_hub_download(repo_id=repo_id, filename="tokenizer-compat/tokenizer.json"))
    except Exception:
        return Path(hf_hub_download(repo_id=repo_id, filename="tokenizer.json"))


def _locate_qwen4_inner_model(top_model: nn.Module) -> Optional[nn.Module]:
    if top_model.__class__.__name__ == "Qwen4ExpModel":
        return top_model
    if hasattr(top_model, "model") and top_model.model.__class__.__name__ == "Qwen4ExpModel":
        return top_model.model
    if hasattr(top_model, "language_model") and hasattr(top_model.language_model, "model"):
        if top_model.language_model.model.__class__.__name__ == "Qwen4ExpModel":
            return top_model.language_model.model
    return None


def _attach_adapter_post_load(
    qwen4_model: nn.Module,
    vllm_config: Any,
    device: torch.device,
) -> Optional[VllmQwen4RootformerAdapterV3]:
    """Attaches `VllmQwen4RootformerAdapterV3` via non-Module tuple boxes after weights load."""
    existing = _get_boxed_adapter(qwen4_model)
    if existing is not None:
        return existing
    if not is_rootformer_v26_enabled() and not os.environ.get("VLLM_ROOTFORMER_V26_PRELOAD"):
        qwen4_model._rf_v26_box = None
        return None

    repo_or_dir = os.environ.get("VLLM_ROOTFORMER_V26_ADAPTER", "enver/rootformer-qwen4-35b-a3b")
    dtype = vllm_config.model_config.dtype
    if not isinstance(dtype, torch.dtype):
        dtype = torch.bfloat16

    adapter, rel_dir, _cfg = load_vllm_adapter_v26(
        release_dir_or_repo=repo_or_dir,
        device=device,
        dtype=dtype,
    )
    max_batched = int(vllm_config.scheduler_config.max_num_batched_tokens) + 512
    adapter.allocate_static_feature_buffers(max_batched, device=device)
    adapter.enabled = is_rootformer_v26_enabled()

    box = (adapter,)
    qwen4_model._rf_v26_box = box
    qwen4_model._rf_v26_rel_dir = rel_dir
    _ACTIVE_ADAPTERS.append(adapter)

    full_map = {l_idx: slot_i for slot_i, l_idx in enumerate(FULL_ATTN_LAYERS_QWEN4)}
    gdn_map = {l_idx: gdn_i for gdn_i, l_idx in enumerate(GDN_LINEAR_LAYERS_QWEN4)}
    moe_map = {l_idx: moe_i for moe_i, l_idx in enumerate(ARABIC_MOE_LAYERS_QWEN4)}
    sorted_full = sorted(FULL_ATTN_LAYERS_QWEN4)

    for layer in qwen4_model.layers:
        l_idx = getattr(layer, "layer_idx", -1)
        if l_idx < 0:
            continue
        layer._rf_v26_box = box
        if l_idx in full_map:
            slot_i = full_map[l_idx]
            layer._rf_v26_qsa_slot = slot_i
            if hasattr(layer, "self_attn"):
                layer.self_attn._rf_v26_box = box
                layer.self_attn._rf_v26_slot = slot_i
        if l_idx in gdn_map:
            layer._rf_v26_gdn_idx = gdn_map[l_idx]
            layer._rf_v26_gdn_full_slot = sum(1 for f in sorted_full if f < l_idx)
        if l_idx in moe_map:
            layer._rf_v26_moe_idx = moe_map[l_idx]
            layer._rf_v26_moe_full_slot = sum(1 for f in sorted_full if f <= l_idx)

    return adapter


def register() -> None:
    """Patches `vllm.models.qwen4_exp.nvidia` classes cleanly and idempotently."""
    global _PATCHED
    if _PATCHED:
        return

    try:
        from vllm.models.qwen4_exp.nvidia import model as q4_model_mod
        from vllm.models.qwen4_exp.nvidia import model_state as q4_state_mod
        from vllm.models.qwen4_exp.nvidia import qsa as q4_qsa_mod
    except ImportError:
        return

    _PATCHED = True

    # 1. Patch `Qwen4ExpQSAAttention.forward` (Pillar B1: Q/K/V injection + r_stream advance)
    orig_qsa_forward = q4_qsa_mod.Qwen4ExpQSAAttention.forward

    def rf_qsa_forward(self: Any, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        adapter = _get_boxed_adapter(self)
        if adapter is None or adapter.should_skip_eager() or adapter._ar_mask_bool is None:
            return orig_qsa_forward(self, positions, hidden_states)

        slot_idx: int = int(self._rf_v26_slot)
        qkv, _ = self.qkv_proj(hidden_states)
        qkv = adapter.apply_qkv_delta_2d(slot_idx, qkv)
        if self.fuse_indexer_projection:
            qkv, projected_qk = qkv.split(
                [2 * self.q_size + 2 * self.kv_size, self.index_qk_size], dim=-1
            )
        else:
            projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
        if not self.use_fused_qsa_prepare:
            q, k, v, gate = self._project_qkv_gate(qkv, positions)
            assert gate is not None
            query = q.view(num_tokens, self.num_heads, self.head_dim)
            key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
            value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        else:
            query = key = value = gate = None
        attn_output = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
        self._run_qsa(
            projected_qk,
            positions,
            query,
            key,
            value,
            attn_output,
            gate,
            qkv,
        )
        flat_output = attn_output.view(num_tokens, -1)
        output, _ = self.o_proj(flat_output)
        adapter.advance_r_stream_2d(slot_idx, output)
        return output

    q4_qsa_mod.Qwen4ExpQSAAttention.forward = rf_qsa_forward

    # 2. Patch `Qwen4ExpDecoderLayer.forward` (Pillar B2 GDN + Pillar C 4-Expert Arabic MoE)
    orig_layer_forward = q4_model_mod.Qwen4ExpDecoderLayer.forward

    def rf_decoder_layer_forward(
        self: Any,
        hidden_states: torch.Tensor,
        prev_block_output: Any,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        return_aux_hidden_state: bool = False,
    ) -> Any:
        adapter = _get_boxed_adapter(self)
        if adapter is None or adapter.should_skip_eager() or adapter._ar_mask_bool is None:
            return orig_layer_forward(
                self,
                hidden_states,
                prev_block_output,
                prev_injection,
                positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                return_aux_hidden_state=return_aux_hidden_state,
            )

        if prev_block_output is None:
            assert prev_injection is None
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            if prev_block_output is not None:
                hidden_states = attn_hc.combine(hidden_states, prev_block_output, prev_injection)
                prev_block_output = prev_injection = None
            if input_ids is None or query_start_loc is None or ngram_context is None:
                raise RuntimeError("PLE inputs were not prepared")
            hidden_states = self.ple(hidden_states, input_ids, query_start_loc, ngram_context)

        if prev_block_output is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        captured_aux = block_input if return_aux_hidden_state else None
        if self.use_hc_sequence_parallel:
            block_input = q4_model_mod.sp_all_gather(block_input)[: positions.shape[-1]]

        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states=block_input)
            gdn_idx = getattr(self, "_rf_v26_gdn_idx", None)
            if gdn_idx is not None:
                attn_out = adapter.apply_gdn_delta_2d(
                    int(gdn_idx), int(self._rf_v26_gdn_full_slot), attn_out
                )
        elif self.layer_type == "indexed_attention":
            attn_out = self.self_attn(hidden_states=block_input, positions=positions)
        else:
            raise ValueError("Invalid layer_type")

        mlp_hc = self.mlp_hyper_connection
        if self.use_hc_sequence_parallel:
            attn_out = q4_model_mod.sp_reduce_scatter(attn_out)
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
        if self.use_sequence_parallel:
            mlp_out = self.mlp(block_input, already_sequence_parallel=True)
        else:
            if self.use_hc_sequence_parallel:
                block_input = q4_model_mod.sp_all_gather(block_input)[: positions.shape[-1]]
            mlp_out = self.mlp(block_input)
            moe_idx = getattr(self, "_rf_v26_moe_idx", None)
            if moe_idx is not None:
                mlp_out = adapter.apply_ar_moe_delta_2d(
                    int(moe_idx), int(self._rf_v26_moe_full_slot), block_input, mlp_out
                )
            if self.use_hc_sequence_parallel:
                assert isinstance(self.mlp, q4_model_mod.Qwen4ExpSparseMoeBlock)
                reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
                mlp_out = (
                    q4_model_mod.sp_reduce_scatter(mlp_out)
                    if reduce_output
                    else q4_model_mod.sp_shard(mlp_out)
                )
        if captured_aux is not None:
            return hidden_states, mlp_out, injection, captured_aux
        return hidden_states, mlp_out, injection

    q4_model_mod.Qwen4ExpDecoderLayer.forward = rf_decoder_layer_forward

    # 3. Patch `Qwen4ExpModel.forward`
    orig_model_forward = q4_model_mod.Qwen4ExpModel.forward

    def rf_model_forward(
        self: Any,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: Any = None,
    ) -> Any:
        adapter = _get_boxed_adapter(self)
        if adapter is None or adapter.should_skip_eager():
            return orig_model_forward(
                self,
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                deepstack_input_embeds=deepstack_input_embeds,
            )

        num_tokens = int(positions.shape[-1])
        adapter.begin_model_forward(num_tokens)
        try:
            return orig_model_forward(
                self,
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                deepstack_input_embeds=deepstack_input_embeds,
            )
        finally:
            adapter.end_model_forward()

    q4_model_mod.Qwen4ExpModel.forward = rf_model_forward

    # 4. Patch `Qwen4ExpModelState` (post-weight-load init + CUDA-graph-safe `prepare_inputs`)
    orig_state_init = q4_state_mod.Qwen4ExpModelState.__init__
    orig_state_prepare = q4_state_mod.Qwen4ExpModelState.prepare_inputs
    orig_state_dummy = q4_state_mod.Qwen4ExpModelState.prepare_dummy_inputs

    def rf_state_init(
        self: Any,
        vllm_config: Any,
        model: nn.Module,
        encoder_cache: Any,
        device: torch.device,
    ) -> None:
        orig_state_init(self, vllm_config, model, encoder_cache, device)
        inner = _locate_qwen4_inner_model(model)
        adapter = (
            _attach_adapter_post_load(inner, vllm_config, device)
            if inner is not None
            else None
        )
        self._rf_v26_box = (adapter,) if adapter is not None else None
        self._rf_v26_aligner: Optional[GpuCausalBPEAlignerV26] = None
        if adapter is not None and inner is not None:
            tok_json = _find_qwen4_tokenizer_json(vllm_config)
            rel_dir: Optional[Path] = getattr(inner, "_rf_v26_rel_dir", None)
            code_dir = (rel_dir / "code") if (rel_dir is not None and (rel_dir / "code").exists()) else None
            self._rf_v26_aligner = GpuCausalBPEAlignerV26(
                tokenizer_json=tok_json,
                device=device,
                max_num_reqs=int(self.max_num_reqs),
                release_code_dir=code_dir,
                table_npz_path=DEFAULT_TABLE_NPZ,
            )

    def rf_state_prepare_inputs(self: Any, input_batch: Any, req_states: Any) -> dict[str, Any]:
        model_inputs = orig_state_prepare(self, input_batch, req_states)
        adapter = _get_boxed_adapter(self)
        aligner: Optional[GpuCausalBPEAlignerV26] = getattr(self, "_rf_v26_aligner", None)
        if adapter is None or aligner is None or not adapter.enabled:
            if adapter is not None:
                adapter.eager_skip_batch = True
                if adapter.feat_rads is not None:
                    adapter.zero_static_feature_buffers(max(1, int(input_batch.num_tokens_after_padding)))
            return model_inputs

        num_reqs = int(input_batch.num_reqs)
        num_actual = int(input_batch.num_tokens)
        num_padded = int(input_batch.num_tokens_after_padding)
        adapter.eager_skip_batch = False

        if num_reqs == 0 or num_padded == 0:
            adapter.zero_static_feature_buffers(max(1, num_padded))
            adapter.eager_skip_batch = True
            return model_inputs

        # Prefill step: sync any out-of-lexicon prompt Arabic skeletons on CPU (< 0.05 ms)
        if getattr(input_batch, "has_prefill", False):
            uva_buf = getattr(req_states.all_token_ids, "_uva_buf", None)
            uva_np = getattr(uva_buf, "np", None) if uva_buf is not None else None
            prefill_lists: List[List[int]] = []
            if uva_np is not None:
                for b_i in range(num_reqs):
                    if not input_batch.is_prefilling_np[b_i]:
                        continue
                    r_slot = int(input_batch.idx_mapping_np[b_i])
                    p_len = int(input_batch.prefill_len_np[b_i])
                    prefill_lists.append(uva_np[r_slot, :p_len].tolist())
            elif num_actual > 0:
                prefill_lists.append(input_batch.input_ids[:num_actual].detach().cpu().tolist())
            if prefill_lists:
                aligner.sync_novel_tokens_from_cpu_ids(prefill_lists)

        assert adapter.feat_rads is not None
        if num_padded > adapter.max_tokens_alloc and (not torch.cuda.is_current_stream_capturing()):
            adapter.allocate_static_feature_buffers(max(num_padded + 256, adapter.max_tokens_alloc * 2), adapter.feat_rads.device)
        aligner.forward_into_buffers(
            num_reqs=num_reqs,
            num_actual_tokens=num_actual,
            num_padded_tokens=num_padded,
            input_ids=input_batch.input_ids,
            query_start_loc=input_batch.query_start_loc,
            req_slot_indices=input_batch.idx_mapping,
            num_computed_tokens=req_states.num_computed_tokens.gpu,
            all_token_ids=req_states.all_token_ids.gpu,
            out_rads=adapter.feat_rads,
            out_arity=adapter.feat_arity,
            out_wazn=adapter.feat_wazn,
            out_role=adapter.feat_role,
            out_lgo=adapter.feat_lgo,
            out_gov_dist=adapter.feat_gov_dist,
            out_harakat=adapter.feat_harakat,
            out_is_ar_word=adapter.feat_is_ar_word,
            out_ar_sess=adapter.feat_ar_sess,
        )
        return model_inputs

    def rf_state_prepare_dummy_inputs(self: Any, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = orig_state_dummy(self, num_reqs, num_tokens)
        adapter = _get_boxed_adapter(self)
        if adapter is not None and adapter.feat_rads is not None:
            adapter.eager_skip_batch = False
            adapter.zero_static_feature_buffers(int(num_tokens))
        return model_inputs

    q4_state_mod.Qwen4ExpModelState.__init__ = rf_state_init
    q4_state_mod.Qwen4ExpModelState.prepare_inputs = rf_state_prepare_inputs
    q4_state_mod.Qwen4ExpModelState.prepare_dummy_inputs = rf_state_prepare_dummy_inputs
