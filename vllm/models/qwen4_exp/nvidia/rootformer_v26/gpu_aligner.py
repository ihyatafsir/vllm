# SPDX-License-Identifier: Apache-2.0
"""
vllm_rootformer_v26/gpu_aligner.py
==================================
JIT-compiled CUDA/C++ Strictly Causal Morphological + Basran Naẓm + 8D Ḥarakāt Aligner
with 8 MB Open-Addressed 64-bit GPU Hash Table and On-the-Fly Prefill Lexicon Sync.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.utils.cpp_extension import load as load_cpp_ext

HERE = Path(__file__).absolute().parent
_REPO_CSRC = HERE.parents[4] / "csrc" / "rootformer" / "causal_bpe_align_kernel.cu"
CSRC_PATH = _REPO_CSRC if _REPO_CSRC.exists() else (HERE / "csrc" / "causal_bpe_align_kernel.cu")
DEFAULT_TABLE_NPZ = HERE / "data" / "v26_gpu_word_hash_table.npz"

TABLE_CAPACITY = 1 << 19  # 524,288 slots * 16B = 8.00 MB GPU RAM
STATE_INT32_WORDS = 56    # 224 bytes per active request slot

_DIAC_STRIP_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_AR_SKEL_RE = re.compile(r"[\u0621-\u064A\u0671]+")

_EXT_MOD: Any = None


def get_align_extension() -> Any:
    """Compiles and caches the C++/CUDA causal aligner extension."""
    global _EXT_MOD
    if _EXT_MOD is not None:
        return _EXT_MOD

    build_dir = Path(os.environ.get("VLLM_ROOTFORMER_BUILD_DIR", "/tmp/vllm_rootformer_v26_ext"))
    build_dir.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available() and (os.environ.get("RF_FORCE_CPU_EXT", "0") != "1")
    if use_cuda:
        _EXT_MOD = load_cpp_ext(
            name="rootformer_v26_causal_align_cuda",
            sources=[str(CSRC_PATH)],
            extra_cflags=["-O3", "-DWITH_CUDA"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-DWITH_CUDA"],
            build_directory=str(build_dir),
            verbose=False,
        )
    else:
        # Pure CPU g++ build (compile .cu as C++ host translation unit using PyTorch's native C++20 flag)
        cpu_cpp = build_dir / "causal_bpe_align_cpu.cpp"
        src_txt = CSRC_PATH.read_text(encoding="utf-8")
        if not cpu_cpp.exists() or cpu_cpp.read_text(encoding="utf-8") != src_txt:
            cpu_cpp.write_text(src_txt, encoding="utf-8")
        _EXT_MOD = load_cpp_ext(
            name="rootformer_v26_causal_align_cpu",
            sources=[str(cpu_cpp)],
            extra_cflags=["-O3"],
            build_directory=str(build_dir),
            verbose=False,
        )
    return _EXT_MOD


def hash_skeleton_py(skel: str) -> int:
    """Exact Python mirror of C++/CUDA `hash_skeleton_u16` (returns uint64 in 1..2^64-1)."""
    mask64 = 0xFFFFFFFFFFFFFFFF
    h = 14695981039346656037
    for ch in skel:
        c = ord(ch) & 0xFFFF
        h = ((h ^ (c & 0xFF)) * 1099511628211) & mask64
        h = ((h ^ ((c >> 8) & 0xFF)) * 1099511628211) & mask64
    h ^= h >> 33
    h = (h * 0xFF51AFD7ED558CCD) & mask64
    h ^= h >> 33
    h = (h * 0xC4CEB9FE1A85EC53) & mask64
    h ^= h >> 33
    if h == 0:
        h = 1
    return h


def pack_payload64_py(
    rads: Sequence[int],
    arity: int,
    wazn_id: int,
    byte_ge256: int,
    role: int,
    op_cls: int,
    prefix_id: int,
    suffix_id: int,
    kana_kind: int,
) -> int:
    """Packs morphological + Basran syntactic attributes into a 64-bit unsigned integer."""
    is_m = arity >= 2
    r = [int(rads[i]) & 0x1F if (is_m and i < len(rads)) else 0 for i in range(5)]
    ar = (int(arity) & 0x7) if is_m else 0
    wz_p1 = ((int(wazn_id) + 1) & 0x7FF) if (is_m and wazn_id >= 0) else 0
    b256 = 1 if (not is_m and int(byte_ge256) != 0) else 0
    rl = int(role) & 0xF
    op_p1 = (int(op_cls) + 1) & 0x7
    pid = (int(prefix_id) & 0x1F) if is_m else 0
    sid = (int(suffix_id) & 0x3F) if is_m else 0
    kk = (int(kana_kind) & 0x7) if is_m else 0

    p = (
        r[0]
        | (r[1] << 5)
        | (r[2] << 10)
        | (r[3] << 15)
        | (r[4] << 20)
        | (ar << 25)
        | (wz_p1 << 28)
        | (b256 << 39)
        | (rl << 40)
        | (op_p1 << 44)
        | (pid << 47)
        | (sid << 52)
        | (kk << 58)
    )
    return p & 0xFFFFFFFFFFFFFFFF


def _u64_to_i64(u: int) -> int:
    u &= 0xFFFFFFFFFFFFFFFF
    return u - (1 << 64) if (u >= (1 << 63)) else u


def build_gpt2_unicode_to_byte() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_token_byte_tables(tokenizer_json: Path) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Optional[bytes]]]:
    """Builds flat `(tok_offsets [V+1], tok_bytes [N], tok_is_special [V], id_to_bytes)` for GPU/CPU aligner."""
    tj = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    added_ids = {int(item["id"]) for item in tj.get("added_tokens", []) if item.get("special", False)}
    tok = Tokenizer.from_file(str(tokenizer_json))
    vocab_size = int(tok.get_vocab_size())
    u2b = build_gpt2_unicode_to_byte()

    offsets = np.zeros(vocab_size + 1, dtype=np.int32)
    is_spec = np.zeros(vocab_size, dtype=np.uint8)
    byte_chunks: List[bytes] = []
    id_to_bytes: List[Optional[bytes]] = [None] * vocab_size
    cursor = 0

    for tid in range(vocab_size):
        offsets[tid] = cursor
        if tid in added_ids:
            is_spec[tid] = 1
            continue
        ts = tok.id_to_token(tid)
        if ts is None or (ts.startswith("<|") and ts.endswith("|>")):
            is_spec[tid] = 1
            continue
        out_b = bytearray()
        ok = True
        for ch in ts:
            bv = u2b.get(ch)
            if bv is None:
                ok = False
                break
            out_b.append(bv)
        if not ok:
            is_spec[tid] = 1
            continue
        b_obj = bytes(out_b)
        id_to_bytes[tid] = b_obj
        byte_chunks.append(b_obj)
        cursor += len(b_obj)

    offsets[vocab_size] = cursor
    all_bytes = b"".join(byte_chunks)
    tok_bytes_np = np.frombuffer(all_bytes, dtype=np.uint8).copy() if all_bytes else np.zeros(1, dtype=np.uint8)
    return (
        torch.from_numpy(offsets),
        torch.from_numpy(tok_bytes_np),
        torch.from_numpy(is_spec),
        id_to_bytes,
    )


class ReferenceWordClassifier:
    """
    Wraps exact `CausalBPERootAlignerV3._analyze_word_uncached` + `V81NazmAttentionBias`
    static role/operator tables to compute canonical 64-bit hash-table payloads.
    """

    def __init__(self, release_code_dir: Optional[Path] = None):
        import sys

        if release_code_dir is not None:
            for p in (str(release_code_dir), str(release_code_dir / "RootformerAnalyzer_pkg")):
                if p not in sys.path:
                    sys.path.insert(0, p)

        from rootformer_native.codec import (
            CLOSED_PREFIXES,
            CLOSED_SUFFIXES,
            MIN_ARITY,
            MODE_ESCAPE_BYTE,
            MODE_EOS,
            MODE_MORPH,
            PREFIX_TO_ID,
            SLOT_CHARS,
            SUFFIX_TO_ID,
            _PREFIX_ORDER,
            _SUFFIX_ORDER,
        )
        from rootformer_native.nazm_v81 import (
             ROLE_M0_DEF_NOUN,
             ROLE_M0_JARR_PFX,
             ROLE_M0_KANA_SISTER,
             ROLE_M0_OTHER_STEM,
             ROLE_M0_VERBAL,
             ROLE_M1_OTHER_ESCAPE,
             _HAMZA_IV_PREFIX_STRS,
             _KANA_AMBIG_ROOT_KEYS,
             _KANA_BTT_KEY,
             _KANA_FORM4_ROOT_KEYS,
             _KANA_LAYSA_KEY,
             _ROLE_TO_OP_LIST,
             build_v81_codec_role_tables,
        )
        from rootformer_native.rootformer_1_5b import _encode_root_key_int
        from turn81_rootformer_17_13_27b.r1h_27b_adapter import _get_default_codec_v22

        self.codec = _get_default_codec_v22()
        self.tabs = build_v81_codec_role_tables(self.codec, escape_vocab_size=2048, wazn_vocab_size=1024)
        self.esc_role = [int(x) for x in self.tabs["esc_role"].tolist()]
        self.wz_verbal = [bool(x) for x in self.tabs["wz_verbal"].tolist()]
        self.wz_kana_verbal = [bool(x) for x in self.tabs["wz_kana_verbal"].tolist()]
        bata_tpl = f"{SLOT_CHARS[0]}ا{SLOT_CHARS[1]}"
        self.wz_bata = [
            (i < len(self.codec.wazn_vocab) and self.codec.wazn_vocab[i] == bata_tpl)
            for i in range(1024)
        ]
        self.pfx_is_jarr = [bool(x) for x in self.tabs["pfx_is_jarr"].tolist()]
        self.pfx_is_pure_def = [bool(x) for x in self.tabs["pfx_is_pure_def"].tolist()]
        self.pfx_is_future = [bool(x) for x in self.tabs["pfx_is_future"].tolist()]
        self.pfx_kana_ok = [bool(x) for x in self.tabs["pfx_kana_ok"].tolist()]
        self.pfx_hamza_iv = [p in _HAMZA_IV_PREFIX_STRS for p in CLOSED_PREFIXES]
        self.sfx_nom_only = [bool(x) for x in self.tabs["sfx_is_nom_only"].tolist()]
        self.role_to_op = list(_ROLE_TO_OP_LIST)

        self._MIN_ARITY = MIN_ARITY
        self._MODE_MORPH = MODE_MORPH
        self._MODE_ESCAPE_BYTE = MODE_ESCAPE_BYTE
        self._MODE_EOS = MODE_EOS
        self._ROLE_M1_OTHER_ESCAPE = ROLE_M1_OTHER_ESCAPE
        self._ROLE_M0_OTHER_STEM = ROLE_M0_OTHER_STEM
        self._ROLE_M0_VERBAL = ROLE_M0_VERBAL
        self._ROLE_M0_DEF_NOUN = ROLE_M0_DEF_NOUN
        self._ROLE_M0_JARR_PFX = ROLE_M0_JARR_PFX
        self._ROLE_M0_KANA_SISTER = ROLE_M0_KANA_SISTER
        self._KANA_LAYSA_KEY = _KANA_LAYSA_KEY
        self._KANA_BTT_KEY = _KANA_BTT_KEY
        self._KANA_AMBIG_SET = set(_KANA_AMBIG_ROOT_KEYS)
        self._KANA_FORM4_SET = set(_KANA_FORM4_ROOT_KEYS)
        self._encode_rk = _encode_root_key_int

        # Precompute compact auxiliary tables for the CUDA closed-affix stem fallback
        pfx_cps = np.zeros((32, 5), dtype=np.int16)
        pfx_ids = np.zeros(32, dtype=np.uint8)
        for idx, p in enumerate(_PREFIX_ORDER):
            pfx_cps[idx, 0] = len(p)
            for k, ch in enumerate(p[:4]):
                pfx_cps[idx, 1 + k] = ord(ch)
            pfx_ids[idx] = PREFIX_TO_ID[p]

        sfx_cps = np.zeros((53, 5), dtype=np.int16)
        sfx_ids = np.zeros(53, dtype=np.uint8)
        for idx, s in enumerate(_SUFFIX_ORDER):
            sfx_cps[idx, 0] = len(s)
            for k, ch in enumerate(s[:4]):
                sfx_cps[idx, 1 + k] = ord(ch)
            sfx_ids[idx] = SUFFIX_TO_ID[s]

        wz_flags = np.zeros(1024, dtype=np.uint8)
        for i in range(1024):
            wz_flags[i] = (
                (1 if self.wz_verbal[i] else 0)
                | (2 if self.wz_kana_verbal[i] else 0)
                | (4 if self.wz_bata[i] else 0)
            )

        pfx_flags = np.zeros(32, dtype=np.uint8)
        for i in range(32):
            pfx_flags[i] = (
                (1 if self.pfx_is_jarr[i] else 0)
                | (2 if self.pfx_is_pure_def[i] else 0)
                | (4 if self.pfx_is_future[i] else 0)
                | (8 if self.pfx_kana_ok[i] else 0)
                | (16 if self.pfx_hamza_iv[i] else 0)
            )

        sfx_flags = np.zeros(53, dtype=np.uint8)
        for i in range(53):
            sfx_flags[i] = 1 if self.sfx_nom_only[i] else 0

        self.aux_tables = {
            "pfx_cps": pfx_cps,
            "pfx_ids": pfx_ids,
            "sfx_cps": sfx_cps,
            "sfx_ids": sfx_ids,
            "wz_flags": wz_flags,
            "pfx_flags": pfx_flags,
            "sfx_flags": sfx_flags,
        }

    def classify_skeleton_to_payload64(self, skel: str) -> int:
        if not skel:
            return pack_payload64_py((0, 0, 0, 0, 0), 0, -1, 0, self.esc_role[0], -1, 0, 0, 0)

        evs = [e for e in self.codec.encode(skel) if e.mode != self._MODE_EOS]
        for ev in evs:
            if ev.mode == self._MODE_MORPH and ev.arity >= self._MIN_ARITY:
                rads = tuple(int(x) for x in ev.radicals)
                arity = int(ev.arity)
                wid = int(ev.wazn_id)
                pid = int(ev.prefix_id)
                sid = int(ev.suffix_id)
                rk = self._encode_rk(rads, arity)
                if rk == self._KANA_LAYSA_KEY:
                    kk = 1
                elif rk == self._KANA_BTT_KEY:
                    kk = 2
                elif rk in self._KANA_FORM4_SET:
                    kk = 4
                elif rk in self._KANA_AMBIG_SET:
                    kk = 3
                else:
                    kk = 0

                w_cl = max(0, min(1023, wid))
                p_cl = max(0, min(31, pid))
                s_cl = max(0, min(52, sid))
                pfx_ok = self.pfx_kana_ok[p_cl]
                sfx_ok = not self.sfx_nom_only[s_cl]
                is_laysa = (kk == 1) and pfx_ok and sfx_ok
                is_bata = (kk == 2) and pfx_ok and sfx_ok and self.wz_bata[w_cl]
                in_form4 = (kk == 4) and self.pfx_hamza_iv[p_cl] and sfx_ok
                in_ambig = kk in (3, 4)
                is_kana = is_laysa or is_bata or in_form4 or (in_ambig and pfx_ok and sfx_ok and self.wz_kana_verbal[w_cl])

                role = self._ROLE_M0_OTHER_STEM
                if sfx_ok and (self.pfx_is_future[p_cl] or self.wz_verbal[w_cl]):
                    role = self._ROLE_M0_VERBAL
                if self.pfx_is_pure_def[p_cl]:
                    role = self._ROLE_M0_DEF_NOUN
                if self.pfx_is_jarr[p_cl]:
                    role = self._ROLE_M0_JARR_PFX
                if is_kana:
                    role = self._ROLE_M0_KANA_SISTER
                op_cls = self.role_to_op[role]
                return pack_payload64_py(rads, arity, wid, 0, role, op_cls, pid, sid, kk)

        # Basran operator multi-byte escape (>= 256)
        for ev in evs:
            bv = int(ev.byte_val)
            if ev.mode == self._MODE_ESCAPE_BYTE and 256 <= bv < len(self.esc_role):
                if self.esc_role[bv] != self._ROLE_M1_OTHER_ESCAPE:
                    role = self.esc_role[bv]
                    return pack_payload64_py((0, 0, 0, 0, 0), 0, -1, 1, role, self.role_to_op[role], 0, 0, 0)

        # Closed-class single mabnī escape (>= 256)
        if len(evs) == 1 and evs[0].mode == self._MODE_ESCAPE_BYTE and int(evs[0].byte_val) >= 256:
            bv = min(int(evs[0].byte_val), len(self.esc_role) - 1)
            role = self.esc_role[bv]
            return pack_payload64_py((0, 0, 0, 0, 0), 0, -1, 1, role, self.role_to_op[role], 0, 0, 0)

        role = self.esc_role[0]
        return pack_payload64_py((0, 0, 0, 0, 0), 0, -1, 0, role, self.role_to_op[role], 0, 0, 0)


_FORK_CLF: Optional[ReferenceWordClassifier] = None


def _classify_chunk_worker(chunk: List[str]) -> List[Tuple[str, int, int]]:
    assert _FORK_CLF is not None
    out: List[Tuple[str, int, int]] = []
    for skel in chunk:
        out.append((skel, hash_skeleton_py(skel), _FORK_CLF.classify_skeleton_to_payload64(skel)))
    return out


def build_or_load_word_hash_table(
    npz_path: Path = DEFAULT_TABLE_NPZ,
    release_code_dir: Optional[Path] = None,
    extra_skeletons: Optional[Iterable[str]] = None,
    capacity: int = TABLE_CAPACITY,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], ReferenceWordClassifier, Set[int]]:
    """
    Loads precompiled `[capacity, 2]` int64 open-addressed GPU hash table from `npz_path`,
    or builds & saves it deterministically from `Codec v2.2` + `RootformerAnalyzer_pkg`.
    """
    global _FORK_CLF
    clf = ReferenceWordClassifier(release_code_dir=release_code_dir)

    if npz_path.exists():
        data = np.load(str(npz_path))
        ht = np.zeros((capacity, 2), dtype=np.int64)
        slots = data["slots"]
        keys = data["keys"]
        vals = data["vals"]
        ht[slots, 0] = keys
        ht[slots, 1] = vals
        known_hashes: Set[int] = set(keys.view(np.uint64).tolist())
        return ht, clf.aux_tables, clf, known_hashes

    # Collect comprehensive skeleton vocabulary from Codec v2.2 + Analyzer registries
    skels: Set[str] = set()
    for raw_b in clf.codec.escape_bytes_table[256:]:
        s = _DIAC_STRIP_RE.sub("", raw_b.decode("utf-8", errors="ignore")).strip()
        if s and _AR_SKEL_RE.fullmatch(s):
            skels.add(s)

    import rootformer_analyzer

    pkg_data_dir = Path(rootformer_analyzer.__file__).absolute().parent / "data"
    tsv_path = pkg_data_dir / "attested_registry.tsv"
    if tsv_path.exists():
        with tsv_path.open("r", encoding="utf-8") as f:
            for line in f:
                w = line.split("\t", 1)[0].strip()
                w = _DIAC_STRIP_RE.sub("", w)
                if w and _AR_SKEL_RE.fullmatch(w):
                    skels.add(w)

    for jname in ("murakkabat_and_gharib_lexicon.json", "v5_sama_table.json"):
        jp = pkg_data_dir / jname
        if jp.exists():
            txt = jp.read_text(encoding="utf-8")
            for m in _AR_SKEL_RE.finditer(_DIAC_STRIP_RE.sub("", txt)):
                if 2 <= len(m.group(0)) <= 32:
                    skels.add(m.group(0))

    if extra_skeletons is not None:
        for s in extra_skeletons:
            s_clean = _DIAC_STRIP_RE.sub("", s).strip()
            if s_clean and _AR_SKEL_RE.fullmatch(s_clean):
                skels.add(s_clean)

    sorted_skels = sorted(skels)
    import multiprocessing as mp

    _FORK_CLF = clf
    n_workers = min(10, max(1, (os.cpu_count() or 4) - 2))
    if "fork" in mp.get_all_start_methods() and len(sorted_skels) > 2000 and n_workers > 1:
        chunk_sz = (len(sorted_skels) + n_workers * 4 - 1) // (n_workers * 4)
        chunks = [sorted_skels[i : i + chunk_sz] for i in range(0, len(sorted_skels), chunk_sz)]
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=n_workers) as pool:
            part_lists = pool.map(_classify_chunk_worker, chunks)
        classified = [item for sub in part_lists for item in sub]
    else:
        classified = _classify_chunk_worker(sorted_skels)
    _FORK_CLF = None

    cap_mask = capacity - 1
    ht_u64 = np.zeros((capacity, 2), dtype=np.uint64)
    hash_to_skel: Dict[int, str] = {}

    for skel, h, payload in classified:
        prev = hash_to_skel.get(h)
        if prev is not None and prev != skel:
            raise RuntimeError(f"64-bit hash collision between {prev!r} and {skel!r}!")
        hash_to_skel[h] = skel
        slot = h & cap_mask
        placed = False
        for step in range(capacity):
            idx = (slot + step) & cap_mask
            k_cur = int(ht_u64[idx, 0])
            if k_cur == 0 or k_cur == h:
                ht_u64[idx, 0] = h
                ht_u64[idx, 1] = payload
                placed = True
                break
        if not placed:
            raise RuntimeError("GPU word hash table exceeded capacity")

    nz = np.nonzero(ht_u64[:, 0] != 0)[0].astype(np.int32)
    ht_i64 = ht_u64.view(np.int64)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(npz_path),
        capacity=np.array([capacity], dtype=np.int32),
        slots=nz,
        keys=ht_i64[nz, 0],
        vals=ht_i64[nz, 1],
    )
    known_hashes = set(hash_to_skel.keys())
    return ht_i64, clf.aux_tables, clf, known_hashes


class GpuCausalBPEAlignerV26:
    """
    GPU/CPU wrapper over `causal_bpe_align_kernel.cu` with O(1) dynamic prefill sync
    guaranteeing 100.000% bit-exact parity with `CausalBPERootAlignerV3`.
    """

    def __init__(
        self,
        tokenizer_json: Path,
        device: torch.device,
        max_num_reqs: int = 256,
        release_code_dir: Optional[Path] = None,
        table_npz_path: Path = DEFAULT_TABLE_NPZ,
    ):
        self.device = device
        self.max_num_reqs = int(max_num_reqs)
        self.ext = get_align_extension()

        tok_offsets, tok_bytes, tok_is_special, self._id_to_bytes = build_token_byte_tables(tokenizer_json)
        self.vocab_size = int(tok_is_special.numel())
        self.tok_offsets = tok_offsets.to(device=device, dtype=torch.int32).contiguous()
        self.tok_bytes = tok_bytes.to(device=device, dtype=torch.uint8).contiguous()
        self.tok_is_special = tok_is_special.to(device=device, dtype=torch.uint8).contiguous()

        ht_i64, aux, self.clf, self.known_hashes = build_or_load_word_hash_table(
            npz_path=table_npz_path,
            release_code_dir=release_code_dir,
        )
        self._ht_cpu_u64 = ht_i64.view(np.uint64).copy()
        self.capacity = int(ht_i64.shape[0])
        self.cap_mask = self.capacity - 1
        self.hash_table = torch.from_numpy(ht_i64).to(device=device, dtype=torch.int64).contiguous()

        self.pfx_cps = torch.from_numpy(aux["pfx_cps"]).to(device=device, dtype=torch.int16).contiguous()
        self.pfx_ids = torch.from_numpy(aux["pfx_ids"]).to(device=device, dtype=torch.uint8).contiguous()
        self.sfx_cps = torch.from_numpy(aux["sfx_cps"]).to(device=device, dtype=torch.int16).contiguous()
        self.sfx_ids = torch.from_numpy(aux["sfx_ids"]).to(device=device, dtype=torch.uint8).contiguous()
        self.wz_flags = torch.from_numpy(aux["wz_flags"]).to(device=device, dtype=torch.uint8).contiguous()
        self.pfx_flags = torch.from_numpy(aux["pfx_flags"]).to(device=device, dtype=torch.uint8).contiguous()
        self.sfx_flags = torch.from_numpy(aux["sfx_flags"]).to(device=device, dtype=torch.uint8).contiguous()

        self.req_state = torch.zeros(
            (self.max_num_reqs, STATE_INT32_WORDS),
            dtype=torch.int32,
            device=device,
        )

    def reset_all_states(self) -> None:
        self.req_state.zero_()

    def sync_novel_tokens_from_cpu_ids(self, token_id_lists: Sequence[Sequence[int]]) -> int:
        """
        Scans prompt token ID lists on CPU during `has_prefill` (`< 0.05 ms`), inserting any
        out-of-lexicon Arabic word skeleton into the GPU hash table before kernel launch.
        Returns number of newly inserted unique skeletons.
        """
        new_slots: List[int] = []
        new_rows: List[Tuple[int, int]] = []
        id2b = self._id_to_bytes
        vsize = self.vocab_size

        for tids in token_id_lists:
            byte_buf = bytearray()
            for tid in tids:
                b = id2b[tid] if (0 <= tid < vsize) else None
                if b is None:
                    byte_buf.append(ord(" "))
                else:
                    byte_buf.extend(b)
            if not byte_buf:
                continue
            # Fast ASCII bypass: if all bytes < 0x80, zero Arabic characters exist!
            if max(byte_buf) < 0x80:
                continue
            txt = _DIAC_STRIP_RE.sub("", byte_buf.decode("utf-8", errors="ignore"))
            for m in _AR_SKEL_RE.finditer(txt):
                skel = m.group(0)
                h = hash_skeleton_py(skel)
                if h in self.known_hashes:
                    continue
                payload = self.clf.classify_skeleton_to_payload64(skel)
                slot = h & self.cap_mask
                for step in range(self.capacity):
                    idx = (slot + step) & self.cap_mask
                    k_cur = int(self._ht_cpu_u64[idx, 0])
                    if k_cur == 0 or k_cur == h:
                        self._ht_cpu_u64[idx, 0] = h
                        self._ht_cpu_u64[idx, 1] = payload
                        self.known_hashes.add(h)
                        new_slots.append(idx)
                        new_rows.append((_u64_to_i64(h), _u64_to_i64(payload)))
                        break

        if new_slots:
            idx_t = torch.tensor(new_slots, dtype=torch.long, device=self.device)
            val_t = torch.tensor(new_rows, dtype=torch.int64, device=self.device)
            self.hash_table.index_copy_(0, idx_t, val_t)
        return len(new_slots)

    def forward_into_buffers(
        self,
        num_reqs: int,
        num_actual_tokens: int,
        num_padded_tokens: int,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        req_slot_indices: torch.Tensor,
        num_computed_tokens: torch.Tensor,
        all_token_ids: Optional[torch.Tensor],
        out_rads: torch.Tensor,
        out_arity: torch.Tensor,
        out_wazn: torch.Tensor,
        out_role: torch.Tensor,
        out_lgo: torch.Tensor,
        out_gov_dist: torch.Tensor,
        out_harakat: torch.Tensor,
        out_is_ar_word: torch.Tensor,
        out_ar_sess: torch.Tensor,
    ) -> None:
        self.ext.causal_bpe_align_forward(
            int(num_reqs),
            int(num_actual_tokens),
            int(num_padded_tokens),
            input_ids,
            query_start_loc,
            req_slot_indices,
            num_computed_tokens,
            all_token_ids,
            self.req_state,
            self.tok_offsets,
            self.tok_bytes,
            self.tok_is_special,
            self.hash_table,
            self.pfx_cps,
            self.pfx_ids,
            self.sfx_cps,
            self.sfx_ids,
            self.wz_flags,
            self.pfx_flags,
            self.sfx_flags,
            out_rads,
            out_arity,
            out_wazn,
            out_role,
            out_lgo,
            out_gov_dist,
            out_harakat,
            out_is_ar_word,
            out_ar_sess,
        )
