// SPDX-License-Identifier: Apache-2.0
// csrc/causal_bpe_align_kernel.cu
// ============================================================================
// Strictly Causal BPE -> Codec v2.2 Arabic Root + Ibn Jinni 8D Harakat/Dabt
// + Basran Nazm/Awamil + Arabic-Session-Mask Aligner (CUDA + C++ Host Parity).
//
// Key properties:
//   1. Zero future-token lookahead; bit-exact with Python CausalBPERootAlignerV3
//      + V81NazmAttentionBias.classify_shifted_inputs across prefill, T=1 decode,
//      chunked prefill, prefix-cache fast-forward, and preemption rollback.
//   2. One CUDA thread per active request in `prepare_inputs` (outside CUDA
//      graph replay), writing directly into fixed-address `[max_tokens, ...]`
//      GPU buffers consumed by the captured full/piecewise CUDA graph.
//   3. Zero host-device synchronization during decode.
// ============================================================================

#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cstdint>
#include <cstring>

#ifdef WITH_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#define RF_HD __host__ __device__
#else
#define RF_HD
#endif

namespace rootformer_v26 {

static constexpr int MAX_PENDING_AR_CPS = 96;
static constexpr int STATE_INT32_WORDS = 8 + (MAX_PENDING_AR_CPS / 2); // 56 int32 = 224B/req

// Role constants matching rootformer_native/nazm_v81.py
static constexpr int ROLE_BOS_PAD = 0;
static constexpr int ROLE_M0_KANA_SISTER = 1;
static constexpr int ROLE_M0_JARR_PFX = 2;
static constexpr int ROLE_M0_VERBAL = 3;
static constexpr int ROLE_M0_DEF_NOUN = 4;
static constexpr int ROLE_M0_OTHER_STEM = 5;
static constexpr int ROLE_M1_CLAUSE_PUNCT = 11;

RF_HD inline int role_to_op_cls(int role) {
    switch (role) {
        case 1: return 0; // M0_KANA_SISTER
        case 2: return 1; // M0_JARR_PFX
        case 6: return 2; // M1_HARF_JARR
        case 7: return 3; // M1_INNA_SISTER
        case 8: return 4; // M1_JAZM_NEG_QASR
        case 9: return 5; // M1_SHART_REL_FRAME
        default: return -1;
    }
}

RF_HD inline bool is_ar_char(uint32_t cp) {
    return (cp >= 0x0621U && cp <= 0x064AU) ||
           (cp == 0x0670U) || (cp == 0x0671U) || (cp == 0x0640U) ||
           (cp >= 0x064BU && cp <= 0x065FU);
}

RF_HD inline bool is_diac_strip(uint32_t cp) {
    return (cp >= 0x064BU && cp <= 0x065FU) || (cp == 0x0670U) || (cp == 0x0640U);
}

RF_HD inline bool is_base_ar_letter(uint32_t cp) {
    return (cp >= 0x0621U && cp <= 0x064AU) || (cp == 0x0671U);
}

RF_HD inline int punct_byte_for_cp(uint32_t cp) {
    switch (cp) {
        case '.': return '.';
        case ',': return ',';
        case ';': return ';';
        case ':': return ':';
        case '?': return '?';
        case '!': return '!';
        case '|': return '|';
        case '\n': return '\n';
        case '\r': return '\r';
        case 0x060CU: return ','; // ،
        case 0x061BU: return ';'; // ؛
        case 0x061FU: return '?'; // ؟
        default: return 0;
    }
}

// 64-bit FNV-1a + Murmur3 fmix64 over stripped UTF-16 Arabic skeleton codepoints
RF_HD inline uint64_t hash_skeleton_u16(const uint16_t* skel, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; ++i) {
        uint64_t c = static_cast<uint64_t>(skel[i]);
        h ^= (c & 0xFFULL);
        h *= 1099511628211ULL;
        h ^= ((c >> 8) & 0xFFULL);
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    if (h == 0ULL) h = 1ULL;
    return h;
}

struct WordAnalysis {
    int rads[5];
    int arity;      // 0 if Mode-1 escape, 2..5 if Mode-0 morph
    int wazn_id;    // -1 if Mode-1 escape, 0..W-1 if Mode-0 morph
    int byte_ge256; // 1 if Mode-1 multi-byte closed escape >= 256, else 0
    int role;       // 0..12
    int op_cls;     // -1..5
    int prefix_id;  // 0..31
    int suffix_id;  // 0..52
    int kana_kind;  // 0=none, 1=laysa, 2=bata, 3=ambig7, 4=ambig7+form4(صبح/مسي/ضحو)
};

RF_HD inline void unpack_payload64(uint64_t p, WordAnalysis& out) {
    out.rads[0] = static_cast<int>(p & 0x1FULL);
    out.rads[1] = static_cast<int>((p >> 5) & 0x1FULL);
    out.rads[2] = static_cast<int>((p >> 10) & 0x1FULL);
    out.rads[3] = static_cast<int>((p >> 15) & 0x1FULL);
    out.rads[4] = static_cast<int>((p >> 20) & 0x1FULL);
    out.arity = static_cast<int>((p >> 25) & 0x7ULL);
    int wz_p1 = static_cast<int>((p >> 28) & 0x7FFULL);
    out.wazn_id = wz_p1 - 1;
    out.byte_ge256 = static_cast<int>((p >> 39) & 0x1ULL);
    out.role = static_cast<int>((p >> 40) & 0xFULL);
    int op_p1 = static_cast<int>((p >> 44) & 0x7ULL);
    out.op_cls = op_p1 - 1;
    out.prefix_id = static_cast<int>((p >> 47) & 0x1FULL);
    out.suffix_id = static_cast<int>((p >> 52) & 0x3FULL);
    out.kana_kind = static_cast<int>((p >> 58) & 0x7ULL);
}

RF_HD inline bool probe_hash_table(
    const int64_t* __restrict__ hash_table, // [cap, 2]
    uint64_t cap_mask,
    uint64_t key_h,
    uint64_t& payload_out
) {
    uint64_t slot = key_h & cap_mask;
    for (uint64_t step = 0; step <= cap_mask; ++step) {
        uint64_t idx = (slot + step) & cap_mask;
        uint64_t k = static_cast<uint64_t>(hash_table[idx * 2]);
        if (k == 0ULL) {
            return false;
        }
        if (k == key_h) {
            payload_out = static_cast<uint64_t>(hash_table[idx * 2 + 1]);
            return true;
        }
    }
    return false;
}

// Strict UTF-8 validator/decoder matching Python `_utf8_split_complete`:
// Tries `back = 0, 1, 2, 3` for strict valid UTF-8 prefix; on failure, decodes with ignore.
RF_HD inline bool utf8_decode_strict_check(
    const uint8_t* buf,
    int len,
    uint32_t* out_cps,
    int& out_ncps
) {
    int i = 0;
    int nc = 0;
    while (i < len) {
        uint8_t b0 = buf[i];
        if (b0 < 0x80U) {
            out_cps[nc++] = b0;
            i += 1;
        } else if ((b0 & 0xE0U) == 0xC0U) {
            if (i + 1 >= len) return false;
            uint8_t b1 = buf[i + 1];
            if ((b1 & 0xC0U) != 0x80U) return false;
            uint32_t cp = ((b0 & 0x1FU) << 6) | (b1 & 0x3FU);
            if (cp < 0x80U) return false; // overlong
            out_cps[nc++] = cp;
            i += 2;
        } else if ((b0 & 0xF0U) == 0xE0U) {
            if (i + 2 >= len) return false;
            uint8_t b1 = buf[i + 1];
            uint8_t b2 = buf[i + 2];
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) return false;
            uint32_t cp = ((b0 & 0x0FU) << 12) | ((b1 & 0x3FU) << 6) | (b2 & 0x3FU);
            if (cp < 0x800U || (cp >= 0xD800U && cp <= 0xDFFFU)) return false;
            out_cps[nc++] = cp;
            i += 3;
        } else if ((b0 & 0xF8U) == 0xF0U) {
            if (i + 3 >= len) return false;
            uint8_t b1 = buf[i + 1];
            uint8_t b2 = buf[i + 2];
            uint8_t b3 = buf[i + 3];
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) return false;
            uint32_t cp = ((b0 & 0x07U) << 18) | ((b1 & 0x3FU) << 12) | ((b2 & 0x3FU) << 6) | (b3 & 0x3FU);
            if (cp < 0x10000U || cp > 0x10FFFFU) return false;
            out_cps[nc++] = cp;
            i += 4;
        } else {
            return false;
        }
    }
    out_ncps = nc;
    return true;
}

RF_HD inline void utf8_split_complete(
    const uint8_t* buf,
    int len,
    uint32_t* out_cps,
    int& out_ncps,
    uint8_t* rem_out,
    int& rem_len_out
) {
    if (len <= 0) {
        out_ncps = 0;
        rem_len_out = 0;
        return;
    }
    int max_back = (len < 4) ? len : 4;
    for (int back = 0; back < max_back; ++back) {
        int end = len - back;
        if (utf8_decode_strict_check(buf, end, out_cps, out_ncps)) {
            rem_len_out = back;
            for (int r = 0; r < back; ++r) {
                rem_out[r] = buf[end + r];
            }
            return;
        }
    }
    // Fallback: decode with errors="ignore" and clear remainder
    int i = 0;
    int nc = 0;
    while (i < len) {
        uint32_t tmp_cp[2];
        int tmp_n = 0;
        if (utf8_decode_strict_check(buf + i, 1, tmp_cp, tmp_n)) {
            out_cps[nc++] = tmp_cp[0];
            i += 1;
        } else if (i + 2 <= len && utf8_decode_strict_check(buf + i, 2, tmp_cp, tmp_n)) {
            out_cps[nc++] = tmp_cp[0];
            i += 2;
        } else if (i + 3 <= len && utf8_decode_strict_check(buf + i, 3, tmp_cp, tmp_n)) {
            out_cps[nc++] = tmp_cp[0];
            i += 3;
        } else if (i + 4 <= len && utf8_decode_strict_check(buf + i, 4, tmp_cp, tmp_n)) {
            out_cps[nc++] = tmp_cp[0];
            i += 4;
        } else {
            i += 1;
        }
    }
    out_ncps = nc;
    rem_len_out = 0;
}

RF_HD inline void extract_harakat_and_skeleton(
    const uint16_t* raw_word,
    int raw_len,
    float* har_out,        // [8]
    uint16_t* skel_out,    // [MAX_PENDING_AR_CPS]
    int& skel_len_out
) {
    for (int k = 0; k < 8; ++k) har_out[k] = 0.0f;
    int s_len = 0;
    float has_f = 0.0f, has_d = 0.0f, has_k = 0.0f;
    float has_sh = 0.0f, has_sk = 0.0f, has_tn = 0.0f;

    for (int i = 0; i < raw_len; ++i) {
        uint32_t cp = raw_word[i];
        if (!is_diac_strip(cp)) {
            skel_out[s_len++] = static_cast<uint16_t>(cp);
        } else {
            if (cp == 0x064EU) has_f = 1.0f;
            else if (cp == 0x064FU) has_d = 1.0f;
            else if (cp == 0x0650U) has_k = 1.0f;
            else if (cp == 0x0651U) has_sh = 1.0f;
            else if (cp == 0x0652U) has_sk = 1.0f;
            else if (cp == 0x064BU || cp == 0x064CU || cp == 0x064DU) has_tn = 1.0f;
        }
    }
    skel_len_out = s_len;
    if ((has_f + has_d + has_k + has_sh + has_sk + has_tn) == 0.0f) {
        return;
    }

    int start_chk = 0;
    if (s_len >= 4 && skel_out[0] == 0x0627U && skel_out[1] == 0x0644U) {
        int seen_base = 0;
        int cut = 0;
        for (int idx = 0; idx < raw_len; ++idx) {
            if (is_base_ar_letter(raw_word[idx])) {
                seen_base += 1;
                if (seen_base == 2) {
                    cut = idx + 1;
                    while (cut < raw_len && is_diac_strip(raw_word[cut])) {
                        cut += 1;
                    }
                    break;
                }
            }
        }
        if (cut > 0) start_chk = cut;
    }

    float lead_damma = 0.0f;
    bool found_first_base = false;
    for (int i = start_chk; i < raw_len; ++i) {
        uint32_t cp = raw_word[i];
        if (is_base_ar_letter(cp)) {
            if (found_first_base) break;
            found_first_base = true;
        } else if (found_first_base) {
            if (cp == 0x064FU) {
                lead_damma = 1.0f;
                break;
            }
            if (cp == 0x064EU || cp == 0x0650U || cp == 0x0652U) {
                break;
            }
        }
    }

    float final_v = 0.0f;
    for (int i = raw_len - 1; i >= 0; --i) {
        uint32_t cp = raw_word[i];
        if (cp == 0x064EU || cp == 0x064BU) { final_v = 1.0f; break; }
        if (cp == 0x0650U || cp == 0x064DU) { final_v = -1.0f; break; }
        if (cp == 0x064FU || cp == 0x064CU) { final_v = 0.5f; break; }
        if (cp == 0x0652U) { final_v = 0.0f; break; }
    }

    har_out[0] = has_f;
    har_out[1] = has_d;
    har_out[2] = has_k;
    har_out[3] = has_sh;
    har_out[4] = has_sk;
    har_out[5] = has_tn;
    har_out[6] = lead_damma;
    har_out[7] = final_v;
}

// Recomputes exact Mode-0 Basran role & op_cls when closed affixes (pid, sid) are peeled in-kernel
RF_HD inline void classify_m0_role_from_tables(
    int wid,
    int pid,
    int sid,
    int kana_kind,
    const uint8_t* __restrict__ wz_flags,  // [W] bit0=verbal, bit1=kana_verbal, bit2=bata
    const uint8_t* __restrict__ pfx_flags, // [32] bit0=jarr, bit1=pure_def, bit2=future, bit3=kana_ok, bit4=hamza_iv
    const uint8_t* __restrict__ sfx_flags, // [53] bit0=nom_only
    int& role_out,
    int& op_cls_out
) {
    uint8_t wf = (wid >= 0 && wid < 1024) ? wz_flags[wid] : 0;
    uint8_t pf = (pid >= 0 && pid < 32) ? pfx_flags[pid] : 0;
    uint8_t sf = (sid >= 0 && sid < 53) ? sfx_flags[sid] : 0;

    bool wz_verbal = (wf & 1U) != 0;
    bool wz_kana_verbal = (wf & 2U) != 0;
    bool wz_bata = (wf & 4U) != 0;

    bool pfx_jarr = (pf & 1U) != 0;
    bool pfx_pure_def = (pf & 2U) != 0;
    bool pfx_future = (pf & 4U) != 0;
    bool pfx_kana_ok = (pf & 8U) != 0;
    bool pfx_hamza_iv = (pf & 16U) != 0;
    bool sfx_nom_only = (sf & 1U) != 0;
    bool sfx_ok = !sfx_nom_only;

    bool is_laysa = (kana_kind == 1) && pfx_kana_ok && sfx_ok;
    bool is_bata = (kana_kind == 2) && pfx_kana_ok && sfx_ok && wz_bata;
    bool in_ambig = (kana_kind == 3 || kana_kind == 4);
    bool in_form4 = (kana_kind == 4) && pfx_hamza_iv && sfx_ok;
    bool is_kana = is_laysa || is_bata || in_form4 || (in_ambig && pfx_kana_ok && sfx_ok && wz_kana_verbal);

    int role = ROLE_M0_OTHER_STEM;
    if (sfx_ok && (pfx_future || wz_verbal)) role = ROLE_M0_VERBAL;
    if (pfx_pure_def) role = ROLE_M0_DEF_NOUN;
    if (pfx_jarr) role = ROLE_M0_JARR_PFX;
    if (is_kana) role = ROLE_M0_KANA_SISTER;

    role_out = role;
    op_cls_out = role_to_op_cls(role);
}

RF_HD inline void analyze_skeleton_gpu(
    const uint16_t* skel,
    int skel_len,
    const int64_t* __restrict__ hash_table,
    uint64_t cap_mask,
    const uint16_t* __restrict__ pfx_cps, // [32, 5] (len in [0], cps in [1..4], ordered by _PREFIX_ORDER)
    const uint8_t* __restrict__ pfx_ids,  // [32]
    const uint16_t* __restrict__ sfx_cps, // [53, 5] (len in [0], cps in [1..4], ordered by _SUFFIX_ORDER)
    const uint8_t* __restrict__ sfx_ids,  // [53]
    const uint8_t* __restrict__ wz_flags,
    const uint8_t* __restrict__ pfx_flags,
    const uint8_t* __restrict__ sfx_flags,
    WordAnalysis& out
) {
    for (int i = 0; i < 5; ++i) out.rads[i] = 0;
    out.arity = 0;
    out.wazn_id = -1;
    out.byte_ge256 = 0;
    out.role = 12; // ROLE_M1_OTHER_ESCAPE when valid_sh=True & byte_val=0 -> wait: esc_role_table[0] == 12!
    out.op_cls = -1;
    out.prefix_id = 0;
    out.suffix_id = 0;
    out.kana_kind = 0;

    if (skel_len <= 0) return;

    uint64_t h = hash_skeleton_u16(skel, skel_len);
    uint64_t payload = 0ULL;
    if (probe_hash_table(hash_table, cap_mask, h, payload)) {
        unpack_payload64(payload, out);
        return;
    }

    // Closed-affix stem fallback (32 prefixes x 53 suffixes in _PREFIX_ORDER / _SUFFIX_ORDER)
    int best_tlen = 999999, best_wid = 999999, best_pid = 999999, best_sid = 999999;
    bool found = false;
    WordAnalysis best_wa = out;

    for (int pi = 0; pi < 32; ++pi) {
        int plen = static_cast<int>(pfx_cps[pi * 5]);
        if (skel_len - plen < 2) continue;
        bool pmatch = true;
        for (int k = 0; k < plen; ++k) {
            if (skel[k] != pfx_cps[pi * 5 + 1 + k]) { pmatch = false; break; }
        }
        if (!pmatch) continue;
        int pid = static_cast<int>(pfx_ids[pi]);
        int rem_len = skel_len - plen;
        const uint16_t* rem_ptr = skel + plen;

        for (int si = 0; si < 53; ++si) {
            int slen = static_cast<int>(sfx_cps[si * 5]);
            int stem_len = rem_len - slen;
            if (stem_len < 2) continue;
            bool smatch = true;
            for (int k = 0; k < slen; ++k) {
                if (rem_ptr[stem_len + k] != sfx_cps[si * 5 + 1 + k]) { smatch = false; break; }
            }
            if (!smatch) continue;

            uint64_t sh = hash_skeleton_u16(rem_ptr, stem_len);
            uint64_t spayload = 0ULL;
            if (!probe_hash_table(hash_table, cap_mask, sh, spayload)) continue;
            WordAnalysis swa;
            unpack_payload64(spayload, swa);
            if (swa.arity < 2 || swa.prefix_id != 0 || swa.suffix_id != 0) continue;

            int sid = static_cast<int>(sfx_ids[si]);
            int tlen = stem_len;
            bool better = (!found) ||
                          (tlen < best_tlen) ||
                          (tlen == best_tlen && swa.wazn_id < best_wid) ||
                          (tlen == best_tlen && swa.wazn_id == best_wid && pid < best_pid) ||
                          (tlen == best_tlen && swa.wazn_id == best_wid && pid == best_pid && sid < best_sid);
            if (better) {
                found = true;
                best_tlen = tlen;
                best_wid = swa.wazn_id;
                best_pid = pid;
                best_sid = sid;
                best_wa = swa;
                best_wa.prefix_id = pid;
                best_wa.suffix_id = sid;
                classify_m0_role_from_tables(
                    swa.wazn_id, pid, sid, swa.kana_kind,
                    wz_flags, pfx_flags, sfx_flags,
                    best_wa.role, best_wa.op_cls
                );
            }
            break; // Codec v2.2 deterministic longest valid suffix break per prefix
        }
    }
    if (found) {
        out = best_wa;
    }
}

struct ReqLocalState {
    uint8_t rem_bytes[4];
    int rem_len;
    uint16_t pending_ar[MAX_PENDING_AR_CPS];
    int pending_ar_len;
    int pending_punct;
    int seen_ar;
    int last_gov_pos;
    int last_gov_op;
};

RF_HD inline void reset_local_state(ReqLocalState& s) {
    s.rem_len = 0;
    s.pending_ar_len = 0;
    s.pending_punct = 0;
    s.seen_ar = 0;
    s.last_gov_pos = -1;
    s.last_gov_op = -1;
}

RF_HD inline void load_local_state(const int32_t* src, ReqLocalState& s, int& expected_pos) {
    expected_pos = src[0];
    s.rem_len = src[1];
    uint32_t packed = static_cast<uint32_t>(src[2]);
    s.rem_bytes[0] = static_cast<uint8_t>(packed & 0xFFU);
    s.rem_bytes[1] = static_cast<uint8_t>((packed >> 8) & 0xFFU);
    s.rem_bytes[2] = static_cast<uint8_t>((packed >> 16) & 0xFFU);
    s.pending_punct = src[3];
    s.seen_ar = src[4];
    s.last_gov_pos = src[5];
    s.last_gov_op = src[6];
    s.pending_ar_len = src[7];
    if (s.pending_ar_len < 0) s.pending_ar_len = 0;
    if (s.pending_ar_len > MAX_PENDING_AR_CPS) s.pending_ar_len = MAX_PENDING_AR_CPS;
    const uint16_t* u16_ptr = reinterpret_cast<const uint16_t*>(src + 8);
    for (int i = 0; i < s.pending_ar_len; ++i) {
        s.pending_ar[i] = u16_ptr[i];
    }
}

RF_HD inline void save_local_state(int32_t* dst, const ReqLocalState& s, int expected_pos) {
    dst[0] = expected_pos;
    dst[1] = s.rem_len;
    uint32_t packed = 0U;
    for (int i = 0; i < s.rem_len && i < 3; ++i) {
        packed |= (static_cast<uint32_t>(s.rem_bytes[i]) << (8 * i));
    }
    dst[2] = static_cast<int32_t>(packed);
    dst[3] = s.pending_punct;
    dst[4] = s.seen_ar;
    dst[5] = s.last_gov_pos;
    dst[6] = s.last_gov_op;
    dst[7] = s.pending_ar_len;
    uint16_t* u16_ptr = reinterpret_cast<uint16_t*>(dst + 8);
    for (int i = 0; i < s.pending_ar_len; ++i) {
        u16_ptr[i] = s.pending_ar[i];
    }
}

// Processes a single token `tid` at causal request offset `abs_t`.
// If `emit_outputs == true`, writes into flat row `out_row`.
RF_HD inline void step_single_token(
    int32_t tid,
    int32_t abs_t,
    ReqLocalState& st,
    int vocab_size,
    const int32_t* __restrict__ tok_offsets,
    const uint8_t* __restrict__ tok_bytes,
    const uint8_t* __restrict__ tok_is_special,
    const int64_t* __restrict__ hash_table,
    uint64_t cap_mask,
    const uint16_t* __restrict__ pfx_cps,
    const uint8_t* __restrict__ pfx_ids,
    const uint16_t* __restrict__ sfx_cps,
    const uint8_t* __restrict__ sfx_ids,
    const uint8_t* __restrict__ wz_flags,
    const uint8_t* __restrict__ pfx_flags,
    const uint8_t* __restrict__ sfx_flags,
    bool emit_outputs,
    int out_row,
    int32_t* __restrict__ out_rads,       // [T_pad, 5]
    int32_t* __restrict__ out_arity,      // [T_pad]
    int32_t* __restrict__ out_wazn,       // [T_pad]
    int32_t* __restrict__ out_role,       // [T_pad]
    int32_t* __restrict__ out_lgo,        // [T_pad]
    int32_t* __restrict__ out_gov_dist,   // [T_pad]
    float* __restrict__ out_harakat,      // [T_pad, 8]
    bool* __restrict__ out_is_ar_word,    // [T_pad]
    bool* __restrict__ out_ar_sess        // [T_pad]
) {
    bool is_spec = (tid < 0 || tid >= vocab_size) || (tok_is_special[tid] != 0);

    WordAnalysis wa;
    for (int i = 0; i < 5; ++i) wa.rads[i] = 0;
    wa.arity = 0;
    wa.wazn_id = -1;
    wa.byte_ge256 = 0;
    wa.role = ROLE_BOS_PAD;
    wa.op_cls = -1;

    float har[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    bool tok_ar = false;
    bool sess_ar = (st.seen_ar != 0);

    if (is_spec) {
        if (st.pending_ar_len > 0) {
            uint16_t skel[MAX_PENDING_AR_CPS];
            int skel_len = 0;
            extract_harakat_and_skeleton(st.pending_ar, st.pending_ar_len, har, skel, skel_len);
            analyze_skeleton_gpu(
                skel, skel_len, hash_table, cap_mask,
                pfx_cps, pfx_ids, sfx_cps, sfx_ids, wz_flags, pfx_flags, sfx_flags, wa
            );
            st.rem_len = 0;
            st.pending_ar_len = 0;
            st.pending_punct = 0;
            st.seen_ar = 1;
            tok_ar = true;
            sess_ar = true;
        } else {
            st.rem_len = 0;
            st.pending_ar_len = 0;
            st.pending_punct = 0;
            wa.role = ROLE_M1_CLAUSE_PUNCT;
            wa.op_cls = -1;
            tok_ar = false;
            sess_ar = (st.seen_ar != 0);
        }
    } else {
        int b_start = tok_offsets[tid];
        int b_end = tok_offsets[tid + 1];
        int raw_len = b_end - b_start;

        uint8_t combined[136];
        int comb_len = 0;
        for (int i = 0; i < st.rem_len; ++i) combined[comb_len++] = st.rem_bytes[i];
        for (int i = 0; i < raw_len && comb_len < 132; ++i) {
            combined[comb_len++] = tok_bytes[b_start + i];
        }

        uint32_t cps[136];
        int ncps = 0;
        uint8_t next_rem[4];
        int next_rem_len = 0;
        utf8_split_complete(combined, comb_len, cps, ncps, next_rem, next_rem_len);

        bool has_completed = false;
        uint16_t completed_buf[MAX_PENDING_AR_CPS];
        int completed_len = 0;
        int seen_punct = 0;
        bool tok_has_ar = false;

        for (int i = 0; i < ncps; ++i) {
            uint32_t cp = cps[i];
            if (is_ar_char(cp)) {
                if (st.pending_ar_len < MAX_PENDING_AR_CPS) {
                    st.pending_ar[st.pending_ar_len++] = static_cast<uint16_t>(cp);
                }
                tok_has_ar = true;
            } else {
                int pb = punct_byte_for_cp(cp);
                if (pb != 0) seen_punct = pb;
                if (st.pending_ar_len > 0) {
                    has_completed = true;
                    completed_len = st.pending_ar_len;
                    for (int k = 0; k < completed_len; ++k) {
                        completed_buf[k] = st.pending_ar[k];
                    }
                    st.pending_ar_len = 0;
                }
            }
        }

        int next_seen_ar = (st.seen_ar != 0 || tok_has_ar || has_completed) ? 1 : 0;
        st.rem_len = next_rem_len;
        for (int i = 0; i < next_rem_len; ++i) st.rem_bytes[i] = next_rem[i];
        st.seen_ar = next_seen_ar;
        sess_ar = (next_seen_ar != 0);

        if (has_completed) {
            uint16_t skel[MAX_PENDING_AR_CPS];
            int skel_len = 0;
            extract_harakat_and_skeleton(completed_buf, completed_len, har, skel, skel_len);
            analyze_skeleton_gpu(
                skel, skel_len, hash_table, cap_mask,
                pfx_cps, pfx_ids, sfx_cps, sfx_ids, wz_flags, pfx_flags, sfx_flags, wa
            );
            st.pending_punct = seen_punct;
            tok_ar = true;
        } else {
            int punct_out = (seen_punct != 0) ? seen_punct : st.pending_punct;
            st.pending_punct = 0;
            tok_ar = tok_has_ar;
            if (punct_out != 0) {
                wa.role = ROLE_M1_CLAUSE_PUNCT;
                wa.op_cls = -1;
            } else {
                wa.role = ROLE_BOS_PAD;
                wa.op_cls = -1;
            }
        }
    }

    // Update strictly causal Basran last-governor tracker (`_compute_last_gov_causal`)
    bool is_punct = (wa.role == ROLE_M1_CLAUSE_PUNCT);
    if (is_punct) {
        st.last_gov_pos = -1;
        st.last_gov_op = -1;
    } else if (wa.op_cls >= 0) {
        st.last_gov_pos = abs_t;
        st.last_gov_op = wa.op_cls;
    }

    if (!emit_outputs) return;

    bool is_morph = (wa.arity >= 2);
    for (int k = 0; k < 5; ++k) {
        out_rads[out_row * 5 + k] = is_morph ? wa.rads[k] : 0;
    }
    out_arity[out_row] = is_morph ? wa.arity : 0;
    out_wazn[out_row] = is_morph ? wa.wazn_id : -1;
    out_role[out_row] = wa.role;
    int lgo = st.last_gov_op + 1;
    if (lgo < 0) lgo = 0;
    if (lgo > 7) lgo = 7;
    out_lgo[out_row] = lgo;
    int gdist = (st.last_gov_pos >= 0 && abs_t >= st.last_gov_pos) ? (abs_t - st.last_gov_pos) : 0;
    out_gov_dist[out_row] = gdist;
    for (int k = 0; k < 8; ++k) {
        out_harakat[out_row * 8 + k] = har[k];
    }
    bool is_ar_w = is_morph || (wa.byte_ge256 != 0) || tok_ar;
    out_is_ar_word[out_row] = is_ar_w;
    out_ar_sess[out_row] = sess_ar;
}

// Helper to read int32 or int64 tensor pointers without copy
struct FlexIntPtr {
    const int32_t* i32;
    const int64_t* i64;
    RF_HD inline int32_t operator[](int64_t idx) const {
        return (i32 != nullptr) ? i32[idx] : static_cast<int32_t>(i64[idx]);
    }
    RF_HD inline bool valid() const { return (i32 != nullptr) || (i64 != nullptr); }
};

inline FlexIntPtr make_flex_int_ptr(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(
        t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kInt64,
        name, " must be int32 or int64, got ", t.scalar_type()
    );
    if (t.scalar_type() == torch::kInt32) {
        return FlexIntPtr{t.data_ptr<int32_t>(), nullptr};
    }
    return FlexIntPtr{nullptr, t.data_ptr<int64_t>()};
}

RF_HD inline void process_request_row(
    int req_batch_idx,
    int num_reqs,
    FlexIntPtr input_ids,
    FlexIntPtr query_start_loc,
    FlexIntPtr req_slot_indices,
    FlexIntPtr num_computed_tokens,
    FlexIntPtr all_token_ids,
    int64_t all_token_ids_stride,
    int max_req_slots,
    int max_out_tokens,
    int32_t* __restrict__ req_state,
    int vocab_size,
    const int32_t* __restrict__ tok_offsets,
    const uint8_t* __restrict__ tok_bytes,
    const uint8_t* __restrict__ tok_is_special,
    const int64_t* __restrict__ hash_table,
    uint64_t cap_mask,
    const uint16_t* __restrict__ pfx_cps,
    const uint8_t* __restrict__ pfx_ids,
    const uint16_t* __restrict__ sfx_cps,
    const uint8_t* __restrict__ sfx_ids,
    const uint8_t* __restrict__ wz_flags,
    const uint8_t* __restrict__ pfx_flags,
    const uint8_t* __restrict__ sfx_flags,
    int32_t* __restrict__ out_rads,
    int32_t* __restrict__ out_arity,
    int32_t* __restrict__ out_wazn,
    int32_t* __restrict__ out_role,
    int32_t* __restrict__ out_lgo,
    int32_t* __restrict__ out_gov_dist,
    float* __restrict__ out_harakat,
    bool* __restrict__ out_is_ar_word,
    bool* __restrict__ out_ar_sess
) {
    if (req_batch_idx >= num_reqs) return;

    int q_start = query_start_loc[req_batch_idx];
    int q_end = query_start_loc[req_batch_idx + 1];
    if (q_start < 0) q_start = 0;
    if (q_end > max_out_tokens) q_end = max_out_tokens;
    if (q_end <= q_start) return;
    int req_slot = req_slot_indices[req_batch_idx];
    if (req_slot < 0 || req_slot >= max_req_slots) req_slot = 0;
    int cur_computed = num_computed_tokens[req_slot];
    if (cur_computed < 0) cur_computed = 0;

    int32_t* st_ptr = req_state + static_cast<int64_t>(req_slot) * STATE_INT32_WORDS;
    ReqLocalState local_st;
    int expected_pos = 0;

    if (cur_computed == 0) {
        reset_local_state(local_st);
        expected_pos = 0;
    } else {
        load_local_state(st_ptr, local_st, expected_pos);
        if (expected_pos != cur_computed && all_token_ids.valid()) {
            // Prefix-cache hit or preemption rollback: replay 0 .. cur_computed - 1
            reset_local_state(local_st);
            int64_t base_off = static_cast<int64_t>(req_slot) * all_token_ids_stride;
            for (int p = 0; p < cur_computed; ++p) {
                step_single_token(
                    all_token_ids[base_off + p], p, local_st, vocab_size,
                    tok_offsets, tok_bytes, tok_is_special,
                    hash_table, cap_mask,
                    pfx_cps, pfx_ids, sfx_cps, sfx_ids,
                    wz_flags, pfx_flags, sfx_flags,
                    false, 0,
                    out_rads, out_arity, out_wazn, out_role, out_lgo,
                    out_gov_dist, out_harakat, out_is_ar_word, out_ar_sess
                );
            }
            expected_pos = cur_computed;
        }
    }

    int q_len = q_end - q_start;
    for (int t = 0; t < q_len; ++t) {
        int out_row = q_start + t;
        int32_t tid = input_ids[out_row];
        step_single_token(
            tid, cur_computed + t, local_st, vocab_size,
            tok_offsets, tok_bytes, tok_is_special,
            hash_table, cap_mask,
            pfx_cps, pfx_ids, sfx_cps, sfx_ids,
            wz_flags, pfx_flags, sfx_flags,
            true, out_row,
            out_rads, out_arity, out_wazn, out_role, out_lgo,
            out_gov_dist, out_harakat, out_is_ar_word, out_ar_sess
        );
    }

    save_local_state(st_ptr, local_st, cur_computed + q_len);
}

#ifdef WITH_CUDA
__global__ void zero_pad_tail_kernel(
    int num_actual_tokens,
    int num_padded_tokens,
    int32_t* __restrict__ out_rads,
    int32_t* __restrict__ out_arity,
    int32_t* __restrict__ out_wazn,
    int32_t* __restrict__ out_role,
    int32_t* __restrict__ out_lgo,
    int32_t* __restrict__ out_gov_dist,
    float* __restrict__ out_harakat,
    bool* __restrict__ out_is_ar_word,
    bool* __restrict__ out_ar_sess
) {
    int row = num_actual_tokens + blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_padded_tokens) return;
    for (int k = 0; k < 5; ++k) out_rads[row * 5 + k] = 0;
    out_arity[row] = 0;
    out_wazn[row] = -1;
    out_role[row] = 0;
    out_lgo[row] = 0;
    out_gov_dist[row] = 0;
    for (int k = 0; k < 8; ++k) out_harakat[row * 8 + k] = 0.0f;
    out_is_ar_word[row] = false;
    out_ar_sess[row] = false;
}

__global__ void causal_bpe_align_cuda_kernel(
    int num_reqs,
    FlexIntPtr input_ids,
    FlexIntPtr query_start_loc,
    FlexIntPtr req_slot_indices,
    FlexIntPtr num_computed_tokens,
    FlexIntPtr all_token_ids,
    int64_t all_token_ids_stride,
    int max_req_slots,
    int max_out_tokens,
    int32_t* __restrict__ req_state,
    int vocab_size,
    const int32_t* __restrict__ tok_offsets,
    const uint8_t* __restrict__ tok_bytes,
    const uint8_t* __restrict__ tok_is_special,
    const int64_t* __restrict__ hash_table,
    uint64_t cap_mask,
    const uint16_t* __restrict__ pfx_cps,
    const uint8_t* __restrict__ pfx_ids,
    const uint16_t* __restrict__ sfx_cps,
    const uint8_t* __restrict__ sfx_ids,
    const uint8_t* __restrict__ wz_flags,
    const uint8_t* __restrict__ pfx_flags,
    const uint8_t* __restrict__ sfx_flags,
    int32_t* __restrict__ out_rads,
    int32_t* __restrict__ out_arity,
    int32_t* __restrict__ out_wazn,
    int32_t* __restrict__ out_role,
    int32_t* __restrict__ out_lgo,
    int32_t* __restrict__ out_gov_dist,
    float* __restrict__ out_harakat,
    bool* __restrict__ out_is_ar_word,
    bool* __restrict__ out_ar_sess
) {
    int req_batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    process_request_row(
        req_batch_idx, num_reqs, input_ids, query_start_loc, req_slot_indices,
        num_computed_tokens, all_token_ids, all_token_ids_stride,
        max_req_slots, max_out_tokens, req_state,
        vocab_size, tok_offsets, tok_bytes, tok_is_special, hash_table, cap_mask,
        pfx_cps, pfx_ids, sfx_cps, sfx_ids, wz_flags, pfx_flags, sfx_flags,
        out_rads, out_arity, out_wazn, out_role, out_lgo, out_gov_dist,
        out_harakat, out_is_ar_word, out_ar_sess
    );
}
#endif

void causal_bpe_align_forward(
    int64_t num_reqs,
    int64_t num_actual_tokens,
    int64_t num_padded_tokens,
    torch::Tensor input_ids,
    torch::Tensor query_start_loc,
    torch::Tensor req_slot_indices,
    torch::Tensor num_computed_tokens,
    c10::optional<torch::Tensor> all_token_ids_opt,
    torch::Tensor req_state,
    torch::Tensor tok_offsets,
    torch::Tensor tok_bytes,
    torch::Tensor tok_is_special,
    torch::Tensor hash_table,
    torch::Tensor pfx_cps,
    torch::Tensor pfx_ids,
    torch::Tensor sfx_cps,
    torch::Tensor sfx_ids,
    torch::Tensor wz_flags,
    torch::Tensor pfx_flags,
    torch::Tensor sfx_flags,
    torch::Tensor out_rads,
    torch::Tensor out_arity,
    torch::Tensor out_wazn,
    torch::Tensor out_role,
    torch::Tensor out_lgo,
    torch::Tensor out_gov_dist,
    torch::Tensor out_harakat,
    torch::Tensor out_is_ar_word,
    torch::Tensor out_ar_sess
) {
    TORCH_CHECK(hash_table.dim() == 2 && hash_table.size(1) == 2, "hash_table must be [cap, 2] int64");
    uint64_t cap = static_cast<uint64_t>(hash_table.size(0));
    TORCH_CHECK((cap & (cap - 1ULL)) == 0ULL, "hash_table capacity must be power of 2");
    uint64_t cap_mask = cap - 1ULL;
    int vocab_size = static_cast<int>(tok_is_special.size(0));

    FlexIntPtr ids_ptr = make_flex_int_ptr(input_ids, "input_ids");
    FlexIntPtr qsl_ptr = make_flex_int_ptr(query_start_loc, "query_start_loc");
    FlexIntPtr slots_ptr = make_flex_int_ptr(req_slot_indices, "req_slot_indices");
    FlexIntPtr ncomp_ptr = make_flex_int_ptr(num_computed_tokens, "num_computed_tokens");
    FlexIntPtr all_tok_ptr{nullptr, nullptr};
    int64_t all_tok_stride = 0;
    if (all_token_ids_opt.has_value() && all_token_ids_opt.value().defined()) {
        all_tok_ptr = make_flex_int_ptr(all_token_ids_opt.value(), "all_token_ids");
        all_tok_stride = all_token_ids_opt.value().stride(0);
    }

    int max_req_slots = static_cast<int>(req_state.size(0));
    int max_out_tokens = static_cast<int>(out_arity.size(0));

    if (input_ids.is_cuda()) {
#ifdef WITH_CUDA
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        if (num_reqs > 0) {
            int threads = 64;
            int blocks = (static_cast<int>(num_reqs) + threads - 1) / threads;
            causal_bpe_align_cuda_kernel<<<blocks, threads, 0, stream>>>(
                static_cast<int>(num_reqs),
                ids_ptr,
                qsl_ptr,
                slots_ptr,
                ncomp_ptr,
                all_tok_ptr,
                all_tok_stride,
                max_req_slots,
                max_out_tokens,
                req_state.data_ptr<int32_t>(),
                vocab_size,
                tok_offsets.data_ptr<int32_t>(),
                tok_bytes.data_ptr<uint8_t>(),
                tok_is_special.data_ptr<uint8_t>(),
                hash_table.data_ptr<int64_t>(),
                cap_mask,
                reinterpret_cast<const uint16_t*>(pfx_cps.data_ptr<int16_t>()),
                pfx_ids.data_ptr<uint8_t>(),
                reinterpret_cast<const uint16_t*>(sfx_cps.data_ptr<int16_t>()),
                sfx_ids.data_ptr<uint8_t>(),
                wz_flags.data_ptr<uint8_t>(),
                pfx_flags.data_ptr<uint8_t>(),
                sfx_flags.data_ptr<uint8_t>(),
                out_rads.data_ptr<int32_t>(),
                out_arity.data_ptr<int32_t>(),
                out_wazn.data_ptr<int32_t>(),
                out_role.data_ptr<int32_t>(),
                out_lgo.data_ptr<int32_t>(),
                out_gov_dist.data_ptr<int32_t>(),
                out_harakat.data_ptr<float>(),
                out_is_ar_word.data_ptr<bool>(),
                out_ar_sess.data_ptr<bool>()
            );
        }
        if (num_padded_tokens > num_actual_tokens) {
            int clamped_pad = static_cast<int>(num_padded_tokens);
            if (clamped_pad > max_out_tokens) clamped_pad = max_out_tokens;
            int act_clamped = static_cast<int>(num_actual_tokens);
            if (act_clamped < clamped_pad) {
                int tail = clamped_pad - act_clamped;
                int threads = 128;
                int blocks = (tail + threads - 1) / threads;
                zero_pad_tail_kernel<<<blocks, threads, 0, stream>>>(
                    act_clamped,
                    clamped_pad,
                    out_rads.data_ptr<int32_t>(),
                    out_arity.data_ptr<int32_t>(),
                    out_wazn.data_ptr<int32_t>(),
                    out_role.data_ptr<int32_t>(),
                    out_lgo.data_ptr<int32_t>(),
                    out_gov_dist.data_ptr<int32_t>(),
                    out_harakat.data_ptr<float>(),
                    out_is_ar_word.data_ptr<bool>(),
                    out_ar_sess.data_ptr<bool>()
                );
            }
        }
#else
        TORCH_CHECK(false, "Extension was compiled without WITH_CUDA");
#endif
    } else {
        for (int r = 0; r < static_cast<int>(num_reqs); ++r) {
            process_request_row(
                r, static_cast<int>(num_reqs),
                ids_ptr,
                qsl_ptr,
                slots_ptr,
                ncomp_ptr,
                all_tok_ptr,
                all_tok_stride,
                max_req_slots,
                max_out_tokens,
                req_state.data_ptr<int32_t>(),
                vocab_size,
                tok_offsets.data_ptr<int32_t>(),
                tok_bytes.data_ptr<uint8_t>(),
                tok_is_special.data_ptr<uint8_t>(),
                hash_table.data_ptr<int64_t>(),
                cap_mask,
                reinterpret_cast<const uint16_t*>(pfx_cps.data_ptr<int16_t>()),
                pfx_ids.data_ptr<uint8_t>(),
                reinterpret_cast<const uint16_t*>(sfx_cps.data_ptr<int16_t>()),
                sfx_ids.data_ptr<uint8_t>(),
                wz_flags.data_ptr<uint8_t>(),
                pfx_flags.data_ptr<uint8_t>(),
                sfx_flags.data_ptr<uint8_t>(),
                out_rads.data_ptr<int32_t>(),
                out_arity.data_ptr<int32_t>(),
                out_wazn.data_ptr<int32_t>(),
                out_role.data_ptr<int32_t>(),
                out_lgo.data_ptr<int32_t>(),
                out_gov_dist.data_ptr<int32_t>(),
                out_harakat.data_ptr<float>(),
                out_is_ar_word.data_ptr<bool>(),
                out_ar_sess.data_ptr<bool>()
            );
        }
        for (int row = static_cast<int>(num_actual_tokens); row < static_cast<int>(num_padded_tokens); ++row) {
            for (int k = 0; k < 5; ++k) out_rads.data_ptr<int32_t>()[row * 5 + k] = 0;
            out_arity.data_ptr<int32_t>()[row] = 0;
            out_wazn.data_ptr<int32_t>()[row] = -1;
            out_role.data_ptr<int32_t>()[row] = 0;
            out_lgo.data_ptr<int32_t>()[row] = 0;
            out_gov_dist.data_ptr<int32_t>()[row] = 0;
            for (int k = 0; k < 8; ++k) out_harakat.data_ptr<float>()[row * 8 + k] = 0.0f;
            out_is_ar_word.data_ptr<bool>()[row] = false;
            out_ar_sess.data_ptr<bool>()[row] = false;
        }
    }
}

} // namespace rootformer_v26

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "causal_bpe_align_forward",
        &rootformer_v26::causal_bpe_align_forward,
        "Rootformer v26 strictly causal BPE -> Khalilian Root + Harakat + Nazm aligner (CUDA/CPU)"
    );
}
