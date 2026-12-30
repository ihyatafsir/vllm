# SPDX-License-Identifier: Apache-2.0
"""
vllm_rootformer_v26
===================
Native vLLM V1 3-Pillar Integration + Custom CUDA Causal Morphological/Naẓm Aligner
for `Rootformer v26` (`enver/rootformer-qwen4-35b-a3b` on `Qwen/Qwen4-35B-A3B`).
"""

from .plugin import (
    is_rootformer_v26_enabled,
    register,
    set_rootformer_v26_enabled,
)

__version__ = "0.26.0"
__all__ = [
    "__version__",
    "is_rootformer_v26_enabled",
    "register",
    "set_rootformer_v26_enabled",
]
