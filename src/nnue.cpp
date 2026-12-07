/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "nnue.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_WIN32) || defined(_WIN64)
#include <malloc.h>
#endif

#if defined(TULPAR_EMBED_NNUE)
#ifndef TULPAR_EVALFILE
#define TULPAR_EVALFILE tulpar_gen3_best.nnue
#endif
#define TULPAR_STR_INNER(x) #x
#define TULPAR_STR(x) TULPAR_STR_INNER(x)
// 16-byte pad before a 48-byte TULP3 header aligns FT weights (data + 48) on 64 bytes for zero-copy AVX2 loads.
#if defined(_WIN32) || defined(_WIN64)
__asm__(
    ".section .rdata,\"dr\"\n"
    ".balign 64\n"
    ".byte 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0\n"
    ".globl gTulparEmbeddedNNUEData\n"
    "gTulparEmbeddedNNUEData:\n"
    ".incbin \"" TULPAR_STR(TULPAR_EVALFILE) "\"\n"
    ".globl gTulparEmbeddedNNUEEnd\n"
    "gTulparEmbeddedNNUEEnd:\n"
    ".byte 0\n"
    ".text\n"
);
#elif defined(__APPLE__)
__asm__(
    ".const_data\n"
    ".balign 64\n"
    ".byte 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0\n"
    ".globl _gTulparEmbeddedNNUEData\n"
    "_gTulparEmbeddedNNUEData:\n"
    ".incbin \"" TULPAR_STR(TULPAR_EVALFILE) "\"\n"
    ".globl _gTulparEmbeddedNNUEEnd\n"
    "_gTulparEmbeddedNNUEEnd:\n"
    ".byte 0\n"
    ".text\n"
);
#else
__asm__(
    ".section .rodata\n"
    ".balign 64\n"
    ".byte 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0\n"
    ".globl gTulparEmbeddedNNUEData\n"
    "gTulparEmbeddedNNUEData:\n"
    ".incbin \"" TULPAR_STR(TULPAR_EVALFILE) "\"\n"
    ".globl gTulparEmbeddedNNUEEnd\n"
    "gTulparEmbeddedNNUEEnd:\n"
    ".byte 0\n"
    ".section .note.GNU-stack,\"\",@progbits\n"
    ".text\n"
);
#endif
extern "C" {
    extern const uint8_t gTulparEmbeddedNNUEData[];
    extern const uint8_t gTulparEmbeddedNNUEEnd[];
}
#endif

NNUEWeights *ACTIVE_NNUE = nullptr;
std::atomic<int> NNUE_BLEND_PCT{100};
static std::atomic<uint64_t> NNUE_LOAD_GEN{1};

static constexpr int KING_BUCKET_16[8][4] = {
    {  0,  1,  2,  3 },
    {  4,  5,  6,  7 },
    {  8,  8,  9,  9 },
    { 10, 10, 11, 11 },
    { 12, 12, 13, 13 },
    { 12, 12, 13, 13 },
    { 14, 14, 15, 15 },
    { 14, 14, 15, 15 },
};

alignas(16) static uint16_t G3_NNZ_LUT[256][8];
static bool G3_NNZ_LUT_READY = false;

static void init_g3_nnz_lut() {
    if (G3_NNZ_LUT_READY) return;
    for (int m = 0; m < 256; ++m) {
        int k = 0;
        for (int bit = 0; bit < 8; ++bit) {
            if (m & (1 << bit)) G3_NNZ_LUT[m][k++] = static_cast<uint16_t>(bit);
        }
        while (k < 8) G3_NNZ_LUT[m][k++] = 0;
    }
    G3_NNZ_LUT_READY = true;
}

static inline void *alloc_aligned32(size_t bytes) {
    if (bytes == 0) return nullptr;
    size_t sz = (bytes + 31U) & ~size_t(31U);
    void *ptr = nullptr;
#if defined(_WIN32) || defined(_WIN64)
    ptr = _aligned_malloc(sz, 32);
#else
    if (posix_memalign(&ptr, 32, sz) != 0) ptr = nullptr;
#endif
    if (ptr) std::memset(ptr, 0, sz);
    return ptr;
}

static inline void free_aligned32(const void *ptr) {
    if (!ptr) return;
#if defined(_WIN32) || defined(_WIN64)
    _aligned_free(const_cast<void *>(ptr));
#else
    std::free(const_cast<void *>(ptr));
#endif
}

void NNUEWeights::free_all() {
    if (owns_l1_w) free_aligned32(l1_w);
    l1_w = nullptr;
    owns_l1_w = false;

    if (owns_psqt) free_aligned32(psqt);
    psqt = nullptr;
    owns_psqt = false;

    free_aligned32(g3_l2_w);      g3_l2_w = nullptr;
    free_aligned32(g3_l2_w_avx2); g3_l2_w_avx2 = nullptr;
    free_aligned32(g3_l2_b);      g3_l2_b = nullptr;
    free_aligned32(g3_l3_w);      g3_l3_w = nullptr;
    free_aligned32(g3_l3_b);      g3_l3_b = nullptr;
    free_aligned32(g3_out_w);     g3_out_w = nullptr;
    free_aligned32(g3_out_b);     g3_out_b = nullptr;
    free_aligned32(g3_wdl_w);     g3_wdl_w = nullptr;
    free_aligned32(g3_wdl_b);     g3_wdl_b = nullptr;
    loaded = false;
    flags = 0;
}

static inline int nnue_king_bucket_for(const NNUEWeights *nw, int c, int ksq, int &out_flip) {
    int rksq = (c == WHITE) ? ksq : (ksq ^ 56);
    int f = rksq & 7;
    out_flip = (f >= 4) ? 7 : 0;
    int mf = f ^ out_flip;
    int mr = rksq >> 3;
    if (nw) {
        if (nw->king_buckets == 32) return (mr << 2) | mf;
        if (nw->king_buckets == 16) return KING_BUCKET_16[mr][mf];
    }
    return ((mr >> 1) * 2) + (mf >> 1);
}

static inline int nnue_feat_idx(int c, int kb, int flip, int pc_color, int pc_type, int sq) {
    int rel_c = (pc_color == c) ? 0 : 1;
    int rsq = ((c == WHITE) ? sq : (sq ^ 56)) ^ flip;
    return kb * 768 + (rel_c * 6 + pc_type) * 64 + rsq;
}

void nnue_refresh_perspective(const NNUEWeights *nw, int16_t *dst, int32_t *pdst, const Board &b, int c) {
    int ksq = b.pieces[c][KING] ? __builtin_ctzll(b.pieces[c][KING]) : 0;
    int flip = 0;
    int kb = nnue_king_bucket_for(nw, c, ksq, flip);
    int l1 = nw->l1_size;

    int active_idx[32];
    int n_act = 0;
    for (int pc = 0; pc < 2; ++pc) {
        for (int pt = 0; pt < 6; ++pt) {
            U64 bb = b.pieces[pc][pt];
            while (bb) {
                int sq = pop_lsb(bb);
                active_idx[n_act++] = nnue_feat_idx(c, kb, flip, pc, pt, sq);
            }
        }
    }

    if (nw->psqt) {
#if defined(__AVX2__)
        __m256i pacc = _mm256_setzero_si256();
        for (int k = 0; k < n_act; ++k) {
            pacc = _mm256_add_epi32(pacc, _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->psqt + static_cast<size_t>(active_idx[k]) * NNUE_OUT_BUCKETS)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i *>(pdst), pacc);
#else
        for (int ob = 0; ob < NNUE_OUT_BUCKETS; ++ob) pdst[ob] = 0;
        for (int k = 0; k < n_act; ++k) {
            const int32_t *pr = nw->psqt + static_cast<size_t>(active_idx[k]) * NNUE_OUT_BUCKETS;
            for (int ob = 0; ob < NNUE_OUT_BUCKETS; ++ob) pdst[ob] += pr[ob];
        }
#endif
    } else {
        std::memset(pdst, 0, NNUE_OUT_BUCKETS * sizeof(int32_t));
    }

#if defined(__AVX2__)
    for (int base = 0; base < l1; base += 128) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->l1_b + base +   0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->l1_b + base +  16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->l1_b + base +  32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->l1_b + base +  48));
        __m256i v4 = _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->l1_b + base +  64));
        __m256i v5 = _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->l1_b + base +  80));
        __m256i v6 = _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->l1_b + base +  96));
        __m256i v7 = _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->l1_b + base + 112));
        for (int k = 0; k < n_act; ++k) {
            const int16_t *row = nw->l1_w + static_cast<size_t>(active_idx[k]) * l1 + base;
            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +   0)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  48)));
            v4 = _mm256_add_epi16(v4, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  64)));
            v5 = _mm256_add_epi16(v5, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  80)));
            v6 = _mm256_add_epi16(v6, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  96)));
            v7 = _mm256_add_epi16(v7, _mm256_load_si256(reinterpret_cast<const __m256i *>(row + 112)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst + base +   0), v0);
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst + base +  16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst + base +  32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst + base +  48), v3);
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst + base +  64), v4);
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst + base +  80), v5);
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst + base +  96), v6);
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst + base + 112), v7);
    }
#else
    for (int i = 0; i < l1; ++i) dst[i] = nw->l1_b[i];
    for (int k = 0; k < n_act; ++k) {
        const int16_t *row = nw->l1_w + static_cast<size_t>(active_idx[k]) * l1;
        for (int i = 0; i < l1; ++i) dst[i] = static_cast<int16_t>(dst[i] + row[i]);
    }
#endif
}

static inline void nnue_apply_delta(
    const NNUEWeights *nw, int16_t *dst, const int16_t *src,
    int32_t *pdst, const int32_t *psrc,
    const int *rem, int n_rem, const int *add, int n_add
) {
    int l1 = nw->l1_size;
    if (n_rem == 0 && n_add == 0) {
        if (dst != src) std::memcpy(dst, src, static_cast<size_t>(l1) * sizeof(int16_t));
        if (pdst != psrc) std::memcpy(pdst, psrc, NNUE_OUT_BUCKETS * sizeof(int32_t));
        return;
    }

    if (nw->psqt) {
#if defined(__AVX2__)
        __m256i pv = _mm256_load_si256(reinterpret_cast<const __m256i *>(psrc));
        for (int r = 0; r < n_rem; ++r) pv = _mm256_sub_epi32(pv, _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->psqt + static_cast<size_t>(rem[r]) * NNUE_OUT_BUCKETS)));
        for (int a = 0; a < n_add; ++a) pv = _mm256_add_epi32(pv, _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->psqt + static_cast<size_t>(add[a]) * NNUE_OUT_BUCKETS)));
        _mm256_store_si256(reinterpret_cast<__m256i *>(pdst), pv);
#else
        for (int ob = 0; ob < NNUE_OUT_BUCKETS; ++ob) {
            int32_t pv = psrc[ob];
            for (int r = 0; r < n_rem; ++r) pv -= nw->psqt[static_cast<size_t>(rem[r]) * NNUE_OUT_BUCKETS + ob];
            for (int a = 0; a < n_add; ++a) pv += nw->psqt[static_cast<size_t>(add[a]) * NNUE_OUT_BUCKETS + ob];
            pdst[ob] = pv;
        }
#endif
    } else {
        std::memset(pdst, 0, NNUE_OUT_BUCKETS * sizeof(int32_t));
    }

#if defined(__AVX2__)
    if (n_rem == 1 && n_add == 1) {
        const int16_t *r0 = nw->l1_w + static_cast<size_t>(rem[0]) * l1;
        const int16_t *a0 = nw->l1_w + static_cast<size_t>(add[0]) * l1;
        for (int i = 0; i < l1; i += 128) {
            __m256i v0 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i +   0)), _mm256_load_si256(reinterpret_cast<const __m256i *>(r0 + i +   0))), _mm256_load_si256(reinterpret_cast<const __m256i *>(a0 + i +   0)));
            __m256i v1 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i +  16)), _mm256_load_si256(reinterpret_cast<const __m256i *>(r0 + i +  16))), _mm256_load_si256(reinterpret_cast<const __m256i *>(a0 + i +  16)));
            __m256i v2 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i +  32)), _mm256_load_si256(reinterpret_cast<const __m256i *>(r0 + i +  32))), _mm256_load_si256(reinterpret_cast<const __m256i *>(a0 + i +  32)));
            __m256i v3 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i +  48)), _mm256_load_si256(reinterpret_cast<const __m256i *>(r0 + i +  48))), _mm256_load_si256(reinterpret_cast<const __m256i *>(a0 + i +  48)));
            __m256i v4 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i +  64)), _mm256_load_si256(reinterpret_cast<const __m256i *>(r0 + i +  64))), _mm256_load_si256(reinterpret_cast<const __m256i *>(a0 + i +  64)));
            __m256i v5 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i +  80)), _mm256_load_si256(reinterpret_cast<const __m256i *>(r0 + i +  80))), _mm256_load_si256(reinterpret_cast<const __m256i *>(a0 + i +  80)));
            __m256i v6 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i +  96)), _mm256_load_si256(reinterpret_cast<const __m256i *>(r0 + i +  96))), _mm256_load_si256(reinterpret_cast<const __m256i *>(a0 + i +  96)));
            __m256i v7 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i + 112)), _mm256_load_si256(reinterpret_cast<const __m256i *>(r0 + i + 112))), _mm256_load_si256(reinterpret_cast<const __m256i *>(a0 + i + 112)));
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i +   0), v0);
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i +  16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i +  32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i +  48), v3);
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i +  64), v4);
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i +  80), v5);
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i +  96), v6);
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i + 112), v7);
        }
        return;
    }
    if (n_rem == 2 && n_add == 1) {
        const int16_t *r0 = nw->l1_w + static_cast<size_t>(rem[0]) * l1;
        const int16_t *r1 = nw->l1_w + static_cast<size_t>(rem[1]) * l1;
        const int16_t *a0 = nw->l1_w + static_cast<size_t>(add[0]) * l1;
        for (int i = 0; i < l1; i += 64) {
            __m256i v0 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i +  0)), _mm256_load_si256(reinterpret_cast<const __m256i *>(r0 + i +  0))), _mm256_load_si256(reinterpret_cast<const __m256i *>(r1 + i +  0))), _mm256_load_si256(reinterpret_cast<const __m256i *>(a0 + i +  0)));
            __m256i v1 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i + 16)), _mm256_load_si256(reinterpret_cast<const __m256i *>(r0 + i + 16))), _mm256_load_si256(reinterpret_cast<const __m256i *>(r1 + i + 16))), _mm256_load_si256(reinterpret_cast<const __m256i *>(a0 + i + 16)));
            __m256i v2 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i + 32)), _mm256_load_si256(reinterpret_cast<const __m256i *>(r0 + i + 32))), _mm256_load_si256(reinterpret_cast<const __m256i *>(r1 + i + 32))), _mm256_load_si256(reinterpret_cast<const __m256i *>(a0 + i + 32)));
            __m256i v3 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i + 48)), _mm256_load_si256(reinterpret_cast<const __m256i *>(r0 + i + 48))), _mm256_load_si256(reinterpret_cast<const __m256i *>(r1 + i + 48))), _mm256_load_si256(reinterpret_cast<const __m256i *>(a0 + i + 48)));
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i +  0), v0);
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i + 48), v3);
        }
        return;
    }
    for (int i = 0; i < l1; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i *>(src + i));
        for (int r = 0; r < n_rem; ++r) v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->l1_w + static_cast<size_t>(rem[r]) * l1 + i)));
        for (int a = 0; a < n_add; ++a) v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->l1_w + static_cast<size_t>(add[a]) * l1 + i)));
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i), v);
    }
#else
    for (int i = 0; i < l1; ++i) {
        int32_t v = src[i];
        for (int r = 0; r < n_rem; ++r) v -= nw->l1_w[static_cast<size_t>(rem[r]) * l1 + i];
        for (int a = 0; a < n_add; ++a) v += nw->l1_w[static_cast<size_t>(add[a]) * l1 + i];
        dst[i] = static_cast<int16_t>(v);
    }
#endif
}

__attribute__((noinline)) void nnue_refresh_perspective_finny(
    FinnyEntry finny[2][NNUE_MAX_KING_BUCKETS][2],
    const NNUEWeights *nw, int16_t *dst, int32_t *pdst, const Board &b, int c
) {
    int ksq = b.pieces[c][KING] ? __builtin_ctzll(b.pieces[c][KING]) : 0;
    int flip = 0;
    int kb = nnue_king_bucket_for(nw, c, ksq, flip);
    int fl_idx = (flip != 0) ? 1 : 0;
    int l1 = nw->l1_size;

    FinnyEntry &fe = finny[c][kb][fl_idx];
    if (fe.owner_nnue != nw || fe.owner_gen != nw->load_gen) {
        std::memcpy(fe.v, nw->l1_b, static_cast<size_t>(l1) * sizeof(int16_t));
        std::memset(fe.psqt, 0, NNUE_OUT_BUCKETS * sizeof(int32_t));
        std::memset(fe.pieces, 0, sizeof(fe.pieces));
        fe.owner_nnue = nw;
        fe.owner_gen = nw->load_gen;
    }

    int rem[32], add[32];
    int n_rem = 0, n_add = 0;
    for (int pc = 0; pc < 2; ++pc) {
        for (int pt = 0; pt < 6; ++pt) {
            U64 prev_bb = fe.pieces[pc][pt];
            U64 cur_bb  = b.pieces[pc][pt];
            U64 diff = prev_bb ^ cur_bb;
            if (!diff) continue;
            U64 to_rem = prev_bb & diff;
            U64 to_add = cur_bb  & diff;
            while (to_rem) rem[n_rem++] = nnue_feat_idx(c, kb, flip, pc, pt, pop_lsb(to_rem));
            while (to_add) add[n_add++] = nnue_feat_idx(c, kb, flip, pc, pt, pop_lsb(to_add));
            fe.pieces[pc][pt] = cur_bb;
        }
    }

    if (n_rem > 0 || n_add > 0) {
#if defined(__AVX2__)
        if ((l1 & 127) == 0) {
            if (nw->psqt) {
                __m256i pv = _mm256_load_si256(reinterpret_cast<const __m256i *>(fe.psqt));
                for (int r = 0; r < n_rem; ++r) pv = _mm256_sub_epi32(pv, _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->psqt + static_cast<size_t>(rem[r]) * NNUE_OUT_BUCKETS)));
                for (int a = 0; a < n_add; ++a) pv = _mm256_add_epi32(pv, _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->psqt + static_cast<size_t>(add[a]) * NNUE_OUT_BUCKETS)));
                _mm256_store_si256(reinterpret_cast<__m256i *>(fe.psqt), pv);
                _mm256_store_si256(reinterpret_cast<__m256i *>(pdst), pv);
            } else {
                std::memset(fe.psqt, 0, NNUE_OUT_BUCKETS * sizeof(int32_t));
                std::memset(pdst, 0, NNUE_OUT_BUCKETS * sizeof(int32_t));
            }
            for (int base = 0; base < l1; base += 128) {
                __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(fe.v + base +   0));
                __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(fe.v + base +  16));
                __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(fe.v + base +  32));
                __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(fe.v + base +  48));
                __m256i v4 = _mm256_load_si256(reinterpret_cast<const __m256i *>(fe.v + base +  64));
                __m256i v5 = _mm256_load_si256(reinterpret_cast<const __m256i *>(fe.v + base +  80));
                __m256i v6 = _mm256_load_si256(reinterpret_cast<const __m256i *>(fe.v + base +  96));
                __m256i v7 = _mm256_load_si256(reinterpret_cast<const __m256i *>(fe.v + base + 112));
                for (int r = 0; r < n_rem; ++r) {
                    const int16_t *row = nw->l1_w + static_cast<size_t>(rem[r]) * l1 + base;
                    v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +   0)));
                    v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  16)));
                    v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  32)));
                    v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  48)));
                    v4 = _mm256_sub_epi16(v4, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  64)));
                    v5 = _mm256_sub_epi16(v5, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  80)));
                    v6 = _mm256_sub_epi16(v6, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  96)));
                    v7 = _mm256_sub_epi16(v7, _mm256_load_si256(reinterpret_cast<const __m256i *>(row + 112)));
                }
                for (int a = 0; a < n_add; ++a) {
                    const int16_t *row = nw->l1_w + static_cast<size_t>(add[a]) * l1 + base;
                    v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +   0)));
                    v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  16)));
                    v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  32)));
                    v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  48)));
                    v4 = _mm256_add_epi16(v4, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  64)));
                    v5 = _mm256_add_epi16(v5, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  80)));
                    v6 = _mm256_add_epi16(v6, _mm256_load_si256(reinterpret_cast<const __m256i *>(row +  96)));
                    v7 = _mm256_add_epi16(v7, _mm256_load_si256(reinterpret_cast<const __m256i *>(row + 112)));
                }
                _mm256_store_si256(reinterpret_cast<__m256i *>(fe.v + base +   0), v0);
                _mm256_store_si256(reinterpret_cast<__m256i *>(fe.v + base +  16), v1);
                _mm256_store_si256(reinterpret_cast<__m256i *>(fe.v + base +  32), v2);
                _mm256_store_si256(reinterpret_cast<__m256i *>(fe.v + base +  48), v3);
                _mm256_store_si256(reinterpret_cast<__m256i *>(fe.v + base +  64), v4);
                _mm256_store_si256(reinterpret_cast<__m256i *>(fe.v + base +  80), v5);
                _mm256_store_si256(reinterpret_cast<__m256i *>(fe.v + base +  96), v6);
                _mm256_store_si256(reinterpret_cast<__m256i *>(fe.v + base + 112), v7);
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst  + base +   0), v0);
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst  + base +  16), v1);
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst  + base +  32), v2);
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst  + base +  48), v3);
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst  + base +  64), v4);
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst  + base +  80), v5);
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst  + base +  96), v6);
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst  + base + 112), v7);
            }
            return;
        }
#endif
        nnue_apply_delta(nw, fe.v, fe.v, fe.psqt, fe.psqt, rem, n_rem, add, n_add);
    }
    std::memcpy(dst, fe.v, static_cast<size_t>(l1) * sizeof(int16_t));
    std::memcpy(pdst, fe.psqt, NNUE_OUT_BUCKETS * sizeof(int32_t));
}

void nnue_update_move(
    FinnyEntry finny[2][NNUE_MAX_KING_BUCKETS][2],
    const NNUEWeights *nw, NNUEAcc &dst, const NNUEAcc &src,
    const Board &before, const Board &after, Move m
) {
    if (!nw || !nw->loaded) return;
    int side = before.side;
    int opp = side ^ 1;
    int from = move_from(m);
    int to = move_to(m);
    int flags = move_flags(m);
    int p = before.piece_on[from];

    for (int c = 0; c < 2; ++c) {
        if (side == c && p == KING) {
            int f0 = 0, f1 = 0;
            int kb0 = nnue_king_bucket_for(nw, c, from, f0);
            int kb1 = nnue_king_bucket_for(nw, c, to, f1);
            if (kb0 != kb1 || f0 != f1) {
                if (finny) {
                    nnue_refresh_perspective_finny(finny, nw, dst.v[c], dst.psqt[c], after, c);
                } else {
                    nnue_refresh_perspective(nw, dst.v[c], dst.psqt[c], after, c);
                }
                continue;
            }
        }
        int ksq = before.pieces[c][KING] ? __builtin_ctzll(before.pieces[c][KING]) : 0;
        int flip = 0;
        int kb = nnue_king_bucket_for(nw, c, ksq, flip);

        int rem[4], add[4];
        int n_rem = 0, n_add = 0;
        rem[n_rem++] = nnue_feat_idx(c, kb, flip, side, p, from);
        int dst_p = (flags & 8) ? move_promo_piece(m) : p;
        add[n_add++] = nnue_feat_idx(c, kb, flip, side, dst_p, to);

        if (flags & 4) {
            if (flags == 5) {
                int ep_cap_sq = (side == WHITE) ? (to - 8) : (to + 8);
                rem[n_rem++] = nnue_feat_idx(c, kb, flip, opp, PAWN, ep_cap_sq);
            } else {
                rem[n_rem++] = nnue_feat_idx(c, kb, flip, opp, before.piece_on[to], to);
            }
        }
        if (flags == 2) {
            int rf = (side == WHITE) ? 7 : 63;
            int rt = (side == WHITE) ? 5 : 61;
            rem[n_rem++] = nnue_feat_idx(c, kb, flip, side, ROOK, rf);
            add[n_add++] = nnue_feat_idx(c, kb, flip, side, ROOK, rt);
        } else if (flags == 3) {
            int rf = (side == WHITE) ? 0 : 56;
            int rt = (side == WHITE) ? 3 : 59;
            rem[n_rem++] = nnue_feat_idx(c, kb, flip, side, ROOK, rf);
            add[n_add++] = nnue_feat_idx(c, kb, flip, side, ROOK, rt);
        }
        nnue_apply_delta(nw, dst.v[c], src.v[c], dst.psqt[c], src.psqt[c], rem, n_rem, add, n_add);
    }
}

int nnue_eval_gen3_scalar(
    const NNUEWeights *nw, const NNUEAcc &acc, const Board &b,
    bool need_wdl, bool need_vol,
    double &out_pw, double &out_pd, double &out_pl, int &out_vol, bool &out_has_wdl
) {
    out_pw = 0.0; out_pd = 1.0; out_pl = 0.0;
    out_vol = 50;
    out_has_wdl = false;

    int stm = b.side;
    int opp = stm ^ 1;
    int ob = std::min(NNUE_OUT_BUCKETS - 1, std::max(0, (bit_count(b.all_occ) - 2) / 4));
    int l1 = nw->l1_size;
    int half = l1 >> 1;
    int n_chunks = l1 >> 2;
    int qa = nw->qa;

    uint8_t u_buf[NNUE_MAX_L1];
    for (int p = 0; p < 2; ++p) {
        const int16_t *src = p ? acc.v[opp] : acc.v[stm];
        uint8_t *dst = u_buf + p * half;
        for (int j = 0; j < half; ++j) {
            int32_t a = std::max(0, std::min(qa, static_cast<int>(src[j])));
            int32_t bv = std::max(0, std::min(qa, static_cast<int>(src[half + j])));
            dst[j] = static_cast<uint8_t>((a * bv) >> 9);
        }
    }

    const int l2 = nw->g3_l2_size;
    const int8_t *w2_base = nw->g3_l2_w + static_cast<size_t>(ob) * n_chunks * (l2 * 4);
    const int32_t *b2 = nw->g3_l2_b + static_cast<size_t>(ob) * l2;
    int32_t l2_acc[NNUE_G3_MAX_L2];
    for (int o = 0; o < l2; ++o) l2_acc[o] = b2[o];
    for (int c = 0; c < n_chunks; ++c) {
        uint8_t u0 = u_buf[c * 4 + 0], u1 = u_buf[c * 4 + 1], u2 = u_buf[c * 4 + 2], u3 = u_buf[c * 4 + 3];
        if ((u0 | u1 | u2 | u3) == 0) continue;
        const int8_t *wc = w2_base + static_cast<size_t>(c) * (l2 * 4);
        for (int o = 0; o < l2; ++o) {
            const int8_t *wo = wc + o * 4;
            l2_acc[o] += static_cast<int32_t>(u0) * wo[0] + static_cast<int32_t>(u1) * wo[1] + static_cast<int32_t>(u2) * wo[2] + static_cast<int32_t>(u3) * wo[3];
        }
    }
    uint8_t h2[NNUE_G3_MAX_L2];
    for (int o = 0; o < l2; ++o) {
        int32_t v = (l2_acc[o] + 32) >> 6;
        h2[o] = static_cast<uint8_t>(std::max(0, std::min(127, v)));
    }

    const int k_chunks = l2 >> 2;
    const int8_t *w3_base = nw->g3_l3_w + static_cast<size_t>(ob) * k_chunks * (NNUE_G3_L3 * 4);
    const int32_t *b3 = nw->g3_l3_b + static_cast<size_t>(ob) * NNUE_G3_L3;
    int32_t l3_acc[NNUE_G3_L3];
    for (int o = 0; o < NNUE_G3_L3; ++o) l3_acc[o] = b3[o];
    for (int k = 0; k < k_chunks; ++k) {
        uint8_t x0 = h2[k * 4 + 0], x1 = h2[k * 4 + 1], x2 = h2[k * 4 + 2], x3 = h2[k * 4 + 3];
        if ((x0 | x1 | x2 | x3) == 0) continue;
        const int8_t *wk = w3_base + static_cast<size_t>(k) * (NNUE_G3_L3 * 4);
        for (int o = 0; o < NNUE_G3_L3; ++o) {
            const int8_t *wo = wk + o * 4;
            l3_acc[o] += static_cast<int32_t>(x0) * wo[0] + static_cast<int32_t>(x1) * wo[1] + static_cast<int32_t>(x2) * wo[2] + static_cast<int32_t>(x3) * wo[3];
        }
    }
    uint8_t h3[NNUE_G3_L3];
    for (int o = 0; o < NNUE_G3_L3; ++o) {
        int32_t v = (l3_acc[o] + 32) >> 6;
        h3[o] = static_cast<uint8_t>(std::max(0, std::min(127, v)));
    }

    const int8_t *ow = nw->g3_out_w + static_cast<size_t>(ob) * NNUE_G3_L3;
    int32_t out_dot = 0;
    for (int o = 0; o < NNUE_G3_L3; ++o) out_dot += static_cast<int32_t>(h3[o]) * static_cast<int32_t>(ow[o]);
    int64_t denom = 127LL * static_cast<int64_t>(nw->g3_q_w);
    int64_t scaled = (static_cast<int64_t>(out_dot) + static_cast<int64_t>(nw->g3_out_b[ob])) * static_cast<int64_t>(nw->g3_scale);
    int nn_cp = static_cast<int>((scaled >= 0) ? ((scaled + (denom >> 1)) / denom) : ((scaled - (denom >> 1)) / denom));

    int psqt_cp = 0;
    if (nw->psqt) {
        int64_t psqt_diff = static_cast<int64_t>(acc.psqt[stm][ob]) - static_cast<int64_t>(acc.psqt[opp][ob]);
        psqt_cp = static_cast<int>((psqt_diff >= 0) ? ((psqt_diff + 16) / 32) : ((psqt_diff - 16) / 32));
    }

    if ((need_wdl || need_vol) && (nw->flags & T3_FLAG_WDL_VOL) && nw->g3_wdl_w) {
        double inv_d = 1.0 / static_cast<double>(denom);
        auto eval_h = [&](int h) -> double {
            const int8_t *hw = nw->g3_wdl_w + (static_cast<size_t>(ob) * 4 + h) * NNUE_G3_L3;
            int32_t s = 0;
            for (int o = 0; o < NNUE_G3_L3; ++o) s += static_cast<int32_t>(h3[o]) * static_cast<int32_t>(hw[o]);
            return static_cast<double>(s + nw->g3_wdl_b[ob * 4 + h]) * inv_d;
        };
        if (need_wdl) {
            double r0 = eval_h(0), r1 = eval_h(1), r2 = eval_h(2);
            double mx = std::max(r0, std::max(r1, r2));
            double ew = std::exp(std::max(-40.0, r0 - mx));
            double ed = std::exp(std::max(-40.0, r1 - mx));
            double el = std::exp(std::max(-40.0, r2 - mx));
            double inv_s = 1.0 / (ew + ed + el);
            out_pw = ew * inv_s; out_pd = ed * inv_s; out_pl = el * inv_s;
            out_has_wdl = true;
        }
        if (need_vol) {
            double v_cl = std::max(-20.0, std::min(20.0, eval_h(3)));
            out_vol = std::max(0, std::min(100, static_cast<int>(std::llround(100.0 / (1.0 + std::exp(-v_cl))))));
        }
    }
    return std::max(-25000, std::min(25000, nn_cp + psqt_cp));
}

#if defined(__AVX2__)
static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

static inline __m256i nnue_dpbusd_epi32(__m256i acc, __m256i u, __m256i w, __m256i vones) {
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
    (void)vones;
    return _mm256_dpbusd_epi32(acc, u, w);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, w), vones));
#endif
}
#endif

int nnue_eval_gen3(
    const NNUEWeights *nw, const NNUEAcc &acc, const Board &b,
    bool need_wdl, bool need_vol,
    double &out_pw, double &out_pd, double &out_pl, int &out_vol, bool &out_has_wdl
) {
#if !defined(__AVX2__)
    return nnue_eval_gen3_scalar(nw, acc, b, need_wdl, need_vol, out_pw, out_pd, out_pl, out_vol, out_has_wdl);
#else
    out_pw = 0.0; out_pd = 1.0; out_pl = 0.0;
    out_vol = 50;
    out_has_wdl = false;

    int stm = b.side;
    int opp = stm ^ 1;
    int ob = std::min(NNUE_OUT_BUCKETS - 1, std::max(0, (bit_count(b.all_occ) - 2) / 4));
    int l1 = nw->l1_size;
    int half = l1 >> 1;
    int n_chunks = l1 >> 2;

    alignas(32) uint8_t u_buf[NNUE_MAX_L1];
    alignas(16) uint16_t nnz_idx[NNUE_MAX_L1 / 4 + 8];
    int nnz_cnt = 0;

    const __m256i vzero  = _mm256_setzero_si256();
    const __m256i vqa    = _mm256_set1_epi16(static_cast<int16_t>(nw->qa));
    const __m128i vstep8 = _mm_set1_epi16(8);
    __m128i voff = _mm_setzero_si128();

    for (int p = 0; p < 2; ++p) {
        const int16_t *src = p ? acc.v[opp] : acc.v[stm];
        uint8_t *dst = u_buf + p * half;
        for (int j = 0; j < half; j += 32) {
            __m256i a0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + j)),           vzero), vqa);
            __m256i a1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + j + 16)),      vzero), vqa);
            __m256i b0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + half + j)),    vzero), vqa);
            __m256i b1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + half + j + 16)), vzero), vqa);
            __m256i p0 = _mm256_mulhi_epi16(_mm256_slli_epi16(a0, 7), b0);
            __m256i p1 = _mm256_mulhi_epi16(_mm256_slli_epi16(a1, 7), b1);
            __m256i packed = _mm256_packus_epi16(p0, p1);
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst + j), packed);
            uint32_t nz = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(packed, vzero))));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(nnz_idx + nnz_cnt), _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i *>(G3_NNZ_LUT[nz])), voff));
            nnz_cnt += __builtin_popcount(nz);
            voff = _mm_add_epi16(voff, vstep8);
        }
    }

    const uint32_t *u32 = reinterpret_cast<const uint32_t *>(u_buf);
    const int l2 = nw->g3_l2_size;
    const __m256i vones = _mm256_set1_epi16(1);
    const __m256i v32   = _mm256_set1_epi32(32);
    const __m256i v127  = _mm256_set1_epi32(127);
    alignas(32) uint32_t h2_32[NNUE_G3_MAX_L2 / 4];

    if (l2 == 16) {
        const int8_t *w2_base = nw->g3_l2_w_avx2 + static_cast<size_t>(ob) * n_chunks * 64;
        const int32_t *b2 = nw->g3_l2_b + static_cast<size_t>(ob) * 16;
        __m256i acc0a = _mm256_load_si256(reinterpret_cast<const __m256i *>(b2 + 0));
        __m256i acc1a = _mm256_load_si256(reinterpret_cast<const __m256i *>(b2 + 8));
        __m256i acc0b = vzero, acc1b = vzero;
        __m256i acc0c = vzero, acc1c = vzero;
        __m256i acc0d = vzero, acc1d = vzero;
        int idx = 0;
        for (; idx + 3 < nnz_cnt; idx += 4) {
            uint32_t ca = nnz_idx[idx + 0];
            uint32_t cb = nnz_idx[idx + 1];
            uint32_t cc = nnz_idx[idx + 2];
            uint32_t cd = nnz_idx[idx + 3];
            __m256i xa = _mm256_set1_epi32(static_cast<int32_t>(u32[ca]));
            __m256i xb = _mm256_set1_epi32(static_cast<int32_t>(u32[cb]));
            __m256i xc = _mm256_set1_epi32(static_cast<int32_t>(u32[cc]));
            __m256i xd = _mm256_set1_epi32(static_cast<int32_t>(u32[cd]));
            const int8_t *wca = w2_base + static_cast<size_t>(ca) * 64;
            const int8_t *wcb = w2_base + static_cast<size_t>(cb) * 64;
            const int8_t *wcc = w2_base + static_cast<size_t>(cc) * 64;
            const int8_t *wcd = w2_base + static_cast<size_t>(cd) * 64;
            acc0a = nnue_dpbusd_epi32(acc0a, xa, _mm256_load_si256(reinterpret_cast<const __m256i *>(wca +  0)), vones);
            acc1a = nnue_dpbusd_epi32(acc1a, xa, _mm256_load_si256(reinterpret_cast<const __m256i *>(wca + 32)), vones);
            acc0b = nnue_dpbusd_epi32(acc0b, xb, _mm256_load_si256(reinterpret_cast<const __m256i *>(wcb +  0)), vones);
            acc1b = nnue_dpbusd_epi32(acc1b, xb, _mm256_load_si256(reinterpret_cast<const __m256i *>(wcb + 32)), vones);
            acc0c = nnue_dpbusd_epi32(acc0c, xc, _mm256_load_si256(reinterpret_cast<const __m256i *>(wcc +  0)), vones);
            acc1c = nnue_dpbusd_epi32(acc1c, xc, _mm256_load_si256(reinterpret_cast<const __m256i *>(wcc + 32)), vones);
            acc0d = nnue_dpbusd_epi32(acc0d, xd, _mm256_load_si256(reinterpret_cast<const __m256i *>(wcd +  0)), vones);
            acc1d = nnue_dpbusd_epi32(acc1d, xd, _mm256_load_si256(reinterpret_cast<const __m256i *>(wcd + 32)), vones);
        }
        __m256i acc0 = _mm256_add_epi32(_mm256_add_epi32(acc0a, acc0b), _mm256_add_epi32(acc0c, acc0d));
        __m256i acc1 = _mm256_add_epi32(_mm256_add_epi32(acc1a, acc1b), _mm256_add_epi32(acc1c, acc1d));
        for (; idx < nnz_cnt; ++idx) {
            uint32_t c = nnz_idx[idx];
            __m256i x = _mm256_set1_epi32(static_cast<int32_t>(u32[c]));
            const int8_t *wc = w2_base + static_cast<size_t>(c) * 64;
            acc0 = nnue_dpbusd_epi32(acc0, x, _mm256_load_si256(reinterpret_cast<const __m256i *>(wc +  0)), vones);
            acc1 = nnue_dpbusd_epi32(acc1, x, _mm256_load_si256(reinterpret_cast<const __m256i *>(wc + 32)), vones);
        }
        __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(acc0, v32), 6), vzero), v127);
        __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(acc1, v32), 6), vzero), v127);
        __m256i pk16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        __m128i h2_v = _mm_packus_epi16(_mm256_castsi256_si128(pk16), _mm256_extracti128_si256(pk16, 1));
        _mm_store_si128(reinterpret_cast<__m128i *>(h2_32), h2_v);
    } else {
        const int8_t *w2_base = nw->g3_l2_w_avx2 + static_cast<size_t>(ob) * n_chunks * 128;
        const int32_t *b2 = nw->g3_l2_b + static_cast<size_t>(ob) * 32;
        __m256i acc0a = _mm256_load_si256(reinterpret_cast<const __m256i *>(b2 +  0));
        __m256i acc1a = _mm256_load_si256(reinterpret_cast<const __m256i *>(b2 +  8));
        __m256i acc2a = _mm256_load_si256(reinterpret_cast<const __m256i *>(b2 + 16));
        __m256i acc3a = _mm256_load_si256(reinterpret_cast<const __m256i *>(b2 + 24));
        __m256i acc0b = vzero, acc1b = vzero, acc2b = vzero, acc3b = vzero;
        int idx = 0;
        for (; idx + 1 < nnz_cnt; idx += 2) {
            uint32_t ca = nnz_idx[idx + 0];
            uint32_t cb = nnz_idx[idx + 1];
            __m256i xa = _mm256_set1_epi32(static_cast<int32_t>(u32[ca]));
            __m256i xb = _mm256_set1_epi32(static_cast<int32_t>(u32[cb]));
            const int8_t *wca = w2_base + static_cast<size_t>(ca) * 128;
            const int8_t *wcb = w2_base + static_cast<size_t>(cb) * 128;
            acc0a = nnue_dpbusd_epi32(acc0a, xa, _mm256_load_si256(reinterpret_cast<const __m256i *>(wca +  0)), vones);
            acc1a = nnue_dpbusd_epi32(acc1a, xa, _mm256_load_si256(reinterpret_cast<const __m256i *>(wca + 32)), vones);
            acc2a = nnue_dpbusd_epi32(acc2a, xa, _mm256_load_si256(reinterpret_cast<const __m256i *>(wca + 64)), vones);
            acc3a = nnue_dpbusd_epi32(acc3a, xa, _mm256_load_si256(reinterpret_cast<const __m256i *>(wca + 96)), vones);
            acc0b = nnue_dpbusd_epi32(acc0b, xb, _mm256_load_si256(reinterpret_cast<const __m256i *>(wcb +  0)), vones);
            acc1b = nnue_dpbusd_epi32(acc1b, xb, _mm256_load_si256(reinterpret_cast<const __m256i *>(wcb + 32)), vones);
            acc2b = nnue_dpbusd_epi32(acc2b, xb, _mm256_load_si256(reinterpret_cast<const __m256i *>(wcb + 64)), vones);
            acc3b = nnue_dpbusd_epi32(acc3b, xb, _mm256_load_si256(reinterpret_cast<const __m256i *>(wcb + 96)), vones);
        }
        __m256i acc0 = _mm256_add_epi32(acc0a, acc0b);
        __m256i acc1 = _mm256_add_epi32(acc1a, acc1b);
        __m256i acc2 = _mm256_add_epi32(acc2a, acc2b);
        __m256i acc3 = _mm256_add_epi32(acc3a, acc3b);
        for (; idx < nnz_cnt; ++idx) {
            uint32_t c = nnz_idx[idx];
            __m256i x = _mm256_set1_epi32(static_cast<int32_t>(u32[c]));
            const int8_t *wc = w2_base + static_cast<size_t>(c) * 128;
            acc0 = nnue_dpbusd_epi32(acc0, x, _mm256_load_si256(reinterpret_cast<const __m256i *>(wc +  0)), vones);
            acc1 = nnue_dpbusd_epi32(acc1, x, _mm256_load_si256(reinterpret_cast<const __m256i *>(wc + 32)), vones);
            acc2 = nnue_dpbusd_epi32(acc2, x, _mm256_load_si256(reinterpret_cast<const __m256i *>(wc + 64)), vones);
            acc3 = nnue_dpbusd_epi32(acc3, x, _mm256_load_si256(reinterpret_cast<const __m256i *>(wc + 96)), vones);
        }
        __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(acc0, v32), 6), vzero), v127);
        __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(acc1, v32), 6), vzero), v127);
        __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(acc2, v32), 6), vzero), v127);
        __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(acc3, v32), 6), vzero), v127);
        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
        __m256i h2_v32 = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i *>(h2_32), h2_v32);
    }

    const int k_chunks = l2 >> 2;
    const int8_t *w3_base = nw->g3_l3_w + static_cast<size_t>(ob) * k_chunks * 128;
    const int32_t *b3 = nw->g3_l3_b + static_cast<size_t>(ob) * NNUE_G3_L3;
    __m256i c0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(b3 +  0));
    __m256i c1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(b3 +  8));
    __m256i c2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(b3 + 16));
    __m256i c3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(b3 + 24));
    for (int k = 0; k < k_chunks; ++k) {
        if (!h2_32[k]) continue;
        __m256i x = _mm256_set1_epi32(static_cast<int32_t>(h2_32[k]));
        const int8_t *wk = w3_base + static_cast<size_t>(k) * 128;
        c0 = nnue_dpbusd_epi32(c0, x, _mm256_load_si256(reinterpret_cast<const __m256i *>(wk +  0)), vones);
        c1 = nnue_dpbusd_epi32(c1, x, _mm256_load_si256(reinterpret_cast<const __m256i *>(wk + 32)), vones);
        c2 = nnue_dpbusd_epi32(c2, x, _mm256_load_si256(reinterpret_cast<const __m256i *>(wk + 64)), vones);
        c3 = nnue_dpbusd_epi32(c3, x, _mm256_load_si256(reinterpret_cast<const __m256i *>(wk + 96)), vones);
    }
    __m256i r0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(c0, v32), 6), vzero), v127);
    __m256i r1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(c1, v32), 6), vzero), v127);
    __m256i r2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(c2, v32), 6), vzero), v127);
    __m256i r3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(c3, v32), 6), vzero), v127);
    __m256i s01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(r0, r1), 0xD8);
    __m256i s23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(r2, r3), 0xD8);
    __m256i h3_v = _mm256_permute4x64_epi64(_mm256_packus_epi16(s01, s23), 0xD8);

    __m256i ow = _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->g3_out_w + static_cast<size_t>(ob) * NNUE_G3_L3));
    int32_t out_dot = hsum_epi32_avx2(nnue_dpbusd_epi32(vzero, h3_v, ow, vones));
    int64_t denom = 127LL * static_cast<int64_t>(nw->g3_q_w);
    int64_t scaled = (static_cast<int64_t>(out_dot) + static_cast<int64_t>(nw->g3_out_b[ob])) * static_cast<int64_t>(nw->g3_scale);
    int nn_cp = static_cast<int>((scaled >= 0) ? ((scaled + (denom >> 1)) / denom) : ((scaled - (denom >> 1)) / denom));

    int psqt_cp = 0;
    if (nw->psqt) {
        int64_t psqt_diff = static_cast<int64_t>(acc.psqt[stm][ob]) - static_cast<int64_t>(acc.psqt[opp][ob]);
        psqt_cp = static_cast<int>((psqt_diff >= 0) ? ((psqt_diff + 16) / 32) : ((psqt_diff - 16) / 32));
    }

    if ((need_wdl || need_vol) && (nw->flags & T3_FLAG_WDL_VOL) && nw->g3_wdl_w) {
        double inv_d = 1.0 / static_cast<double>(denom);
        auto eval_h = [&](int h) -> double {
            __m256i hw = _mm256_load_si256(reinterpret_cast<const __m256i *>(nw->g3_wdl_w + (static_cast<size_t>(ob) * 4 + h) * NNUE_G3_L3));
            int32_t s = hsum_epi32_avx2(nnue_dpbusd_epi32(vzero, h3_v, hw, vones));
            return static_cast<double>(s + nw->g3_wdl_b[ob * 4 + h]) * inv_d;
        };
        if (need_wdl) {
            double r0_d = eval_h(0), r1_d = eval_h(1), r2_d = eval_h(2);
            double mx = std::max(r0_d, std::max(r1_d, r2_d));
            double ew = std::exp(std::max(-40.0, r0_d - mx));
            double ed = std::exp(std::max(-40.0, r1_d - mx));
            double el = std::exp(std::max(-40.0, r2_d - mx));
            double inv_s = 1.0 / (ew + ed + el);
            out_pw = ew * inv_s; out_pd = ed * inv_s; out_pl = el * inv_s;
            out_has_wdl = true;
        }
        if (need_vol) {
            double v_cl = std::max(-20.0, std::min(20.0, eval_h(3)));
            out_vol = std::max(0, std::min(100, static_cast<int>(std::llround(100.0 / (1.0 + std::exp(-v_cl))))));
        }
    }
    return std::max(-25000, std::min(25000, nn_cp + psqt_cp));
#endif
}

struct NNUEByteReader {
    FILE *fp = nullptr;
    const uint8_t *buf = nullptr;
    size_t size = 0;
    size_t pos = 0;

    bool read_bytes(void *dst, size_t nbytes) {
        if (fp) return std::fread(dst, 1, nbytes, fp) == nbytes;
        if (!buf || pos + nbytes > size) return false;
        std::memcpy(dst, buf + pos, nbytes);
        pos += nbytes;
        return true;
    }

    template<typename T>
    bool read_arr(T *dst, size_t count) {
        return read_bytes(dst, count * sizeof(T));
    }

    template<typename T>
    bool map_zero_copy(const T *&out_ptr, size_t count) {
        if (fp || !buf) return false;
        size_t nbytes = count * sizeof(T);
        if (pos + nbytes > size) return false;
        const uint8_t *p = buf + pos;
        if ((reinterpret_cast<uintptr_t>(p) & 31U) != 0U) return false;
        out_ptr = reinterpret_cast<const T *>(p);
        pos += nbytes;
        return true;
    }
};

static bool load_nnue_from_reader(NNUEWeights *dst, NNUEByteReader &rd) {
    char magic[8] = {};
    if (!rd.read_bytes(magic, 8)) return false;
    if (std::memcmp(magic, "TULP3", 5) != 0) return false;

    uint32_t hdr[10] = {};
    if (!rd.read_arr(hdr, 10)) return false;
    uint32_t version = hdr[0];
    int kb      = static_cast<int>(hdr[1]);
    int l1      = static_cast<int>(hdr[2]);
    int l2      = static_cast<int>(hdr[3]);
    int l3      = static_cast<int>(hdr[4]);
    int ob      = static_cast<int>(hdr[5]);
    uint32_t flags = hdr[6];
    int qa      = static_cast<int>(hdr[7]);
    int q_w     = static_cast<int>(hdr[8]);
    int sc      = static_cast<int>(hdr[9]);

    if (version < 1 || (kb != 8 && kb != 16 && kb != 32) || ob != NNUE_OUT_BUCKETS ||
        l1 < 128 || l1 > NNUE_MAX_L1 || (l1 & 127) != 0 ||
        (l2 != 16 && l2 != 32) || l3 != NNUE_G3_L3 ||
        qa != NNUE_G3_QA || q_w != NNUE_G3_QW || sc <= 0) {
        return false;
    }

    int feat_dim = kb * 768;
    int n_chunks = l1 >> 2;
    bool has_psqt = (flags & T3_FLAG_PSQT) != 0U;
    bool has_wdl  = (flags & T3_FLAG_WDL_VOL) != 0U;

    dst->free_all();
    dst->version = version;
    dst->king_buckets = kb;
    dst->feat_dim = feat_dim;
    dst->l1_size = l1;
    dst->out_buckets = ob;
    dst->flags = flags;
    dst->qa = qa;
    dst->g3_l2_size = l2;
    dst->g3_l3_size = l3;
    dst->g3_q_w = q_w;
    dst->g3_scale = sc;

    bool ok = true;
    // 1. FT weights (zero-copy when backed by aligned embedded .rdata/.rodata) & biases
    if (rd.map_zero_copy(dst->l1_w, static_cast<size_t>(feat_dim) * l1)) {
        dst->owns_l1_w = false;
    } else {
        int16_t *w_buf = static_cast<int16_t *>(alloc_aligned32(static_cast<size_t>(feat_dim) * l1 * sizeof(int16_t)));
        ok = w_buf && rd.read_arr(w_buf, static_cast<size_t>(feat_dim) * l1);
        dst->l1_w = w_buf;
        dst->owns_l1_w = true;
    }
    std::memset(dst->l1_b, 0, sizeof(dst->l1_b));
    if (ok) ok = rd.read_arr(dst->l1_b, static_cast<size_t>(l1));

    // 2. Optional PSQT skip connection (zero-copy when aligned)
    if (ok && has_psqt) {
        if (rd.map_zero_copy(dst->psqt, static_cast<size_t>(feat_dim) * ob)) {
            dst->owns_psqt = false;
        } else {
            int32_t *p_buf = static_cast<int32_t *>(alloc_aligned32(static_cast<size_t>(feat_dim) * ob * sizeof(int32_t)));
            ok = p_buf && rd.read_arr(p_buf, static_cast<size_t>(feat_dim) * ob);
            dst->psqt = p_buf;
            dst->owns_psqt = true;
        }
    }

    // 3. L2 weights [ob, l2, l1] -> chunk-major [ob, n_chunks, l2, 4] + L2 biases [ob, l2]
    if (ok) {
        size_t n_w2 = static_cast<size_t>(ob) * l2 * l1;
        std::vector<int8_t> raw_w2(n_w2);
        ok = rd.read_arr(raw_w2.data(), n_w2);
        if (ok) {
            dst->g3_l2_w = static_cast<int8_t *>(alloc_aligned32(n_w2));
            dst->g3_l2_w_avx2 = static_cast<int8_t *>(alloc_aligned32(n_w2));
            ok = (dst->g3_l2_w != nullptr && dst->g3_l2_w_avx2 != nullptr);
            if (ok) {
                for (int b_i = 0; b_i < ob; ++b_i) {
                    for (int c = 0; c < n_chunks; ++c) {
                        int c_perm = (c & ~7) | ((c & 4) >> 1) | ((c & 2) << 1) | (c & 1);
                        int8_t *pd = dst->g3_l2_w + (static_cast<size_t>(b_i) * n_chunks + c) * (l2 * 4);
                        int8_t *pa = dst->g3_l2_w_avx2 + (static_cast<size_t>(b_i) * n_chunks + c_perm) * (l2 * 4);
                        for (int o = 0; o < l2; ++o) {
                            const int8_t *ps = raw_w2.data() + (static_cast<size_t>(b_i) * l2 + o) * l1 + c * 4;
                            pd[o * 4 + 0] = pa[o * 4 + 0] = ps[0];
                            pd[o * 4 + 1] = pa[o * 4 + 1] = ps[1];
                            pd[o * 4 + 2] = pa[o * 4 + 2] = ps[2];
                            pd[o * 4 + 3] = pa[o * 4 + 3] = ps[3];
                        }
                    }
                }
            }
        }
        if (ok) {
            dst->g3_l2_b = static_cast<int32_t *>(alloc_aligned32(static_cast<size_t>(ob) * l2 * sizeof(int32_t)));
            ok = dst->g3_l2_b && rd.read_arr(dst->g3_l2_b, static_cast<size_t>(ob) * l2);
        }
    }

    // 4. L3 weights [ob, l3, l2] -> chunk-major [ob, l2/4, l3, 4] + L3 biases [ob, l3]
    if (ok) {
        size_t n_w3 = static_cast<size_t>(ob) * l3 * l2;
        std::vector<int8_t> raw_w3(n_w3);
        ok = rd.read_arr(raw_w3.data(), n_w3);
        if (ok) {
            dst->g3_l3_w = static_cast<int8_t *>(alloc_aligned32(n_w3));
            ok = (dst->g3_l3_w != nullptr);
            if (ok) {
                int k_chunks = l2 >> 2;
                for (int b_i = 0; b_i < ob; ++b_i) {
                    for (int k = 0; k < k_chunks; ++k) {
                        int8_t *pd = dst->g3_l3_w + (static_cast<size_t>(b_i) * k_chunks + k) * (l3 * 4);
                        for (int o = 0; o < l3; ++o) {
                            const int8_t *ps = raw_w3.data() + (static_cast<size_t>(b_i) * l3 + o) * l2 + k * 4;
                            pd[o * 4 + 0] = ps[0];
                            pd[o * 4 + 1] = ps[1];
                            pd[o * 4 + 2] = ps[2];
                            pd[o * 4 + 3] = ps[3];
                        }
                    }
                }
            }
        }
        if (ok) {
            dst->g3_l3_b = static_cast<int32_t *>(alloc_aligned32(static_cast<size_t>(ob) * l3 * sizeof(int32_t)));
            ok = dst->g3_l3_b && rd.read_arr(dst->g3_l3_b, static_cast<size_t>(ob) * l3);
        }
    }

    // 5. Output weights [ob, l3] + biases [ob]
    if (ok) {
        dst->g3_out_w = static_cast<int8_t *>(alloc_aligned32(static_cast<size_t>(ob) * l3));
        dst->g3_out_b = static_cast<int32_t *>(alloc_aligned32(static_cast<size_t>(ob) * sizeof(int32_t)));
        ok = dst->g3_out_w && dst->g3_out_b
             && rd.read_arr(dst->g3_out_w, static_cast<size_t>(ob) * l3)
             && rd.read_arr(dst->g3_out_b, static_cast<size_t>(ob));
    }

    // 6. Optional WDL+Vol head [ob, 4, l3] + biases [ob, 4]
    if (ok && has_wdl) {
        dst->g3_wdl_w = static_cast<int8_t *>(alloc_aligned32(static_cast<size_t>(ob) * 4 * l3));
        dst->g3_wdl_b = static_cast<int32_t *>(alloc_aligned32(static_cast<size_t>(ob) * 4 * sizeof(int32_t)));
        ok = dst->g3_wdl_w && dst->g3_wdl_b
             && rd.read_arr(dst->g3_wdl_w, static_cast<size_t>(ob) * 4 * l3)
             && rd.read_arr(dst->g3_wdl_b, static_cast<size_t>(ob) * 4);
    }

    if (!ok) {
        dst->free_all();
        return false;
    }
    dst->load_gen = NNUE_LOAD_GEN.fetch_add(1, std::memory_order_relaxed);
    init_g3_nnz_lut();
    dst->loaded = true;
    return true;
}

void ensure_nnue_object() {
    if (!ACTIVE_NNUE) ACTIVE_NNUE = new NNUEWeights();
}

void free_nnue_object() {
    delete ACTIVE_NNUE;
    ACTIVE_NNUE = nullptr;
}

bool load_embedded_nnue() {
    init_tables();
    ensure_nnue_object();
#if defined(TULPAR_EMBED_NNUE)
    size_t sz = static_cast<size_t>(gTulparEmbeddedNNUEEnd - gTulparEmbeddedNNUEData);
    NNUEByteReader rd;
    rd.buf = gTulparEmbeddedNNUEData;
    rd.size = sz;
    rd.pos = 0;
    return load_nnue_from_reader(ACTIVE_NNUE, rd);
#else
    return false;
#endif
}

bool load_nnue_file(const char *path) {
    init_tables();
    ensure_nnue_object();
    if (!path || !path[0]) {
        ACTIVE_NNUE->loaded = false;
        return false;
    }
    FILE *fp = fopen_utf8(path, "rb");
    if (!fp) return false;
    NNUEByteReader rd;
    rd.fp = fp;
    bool ok = load_nnue_from_reader(ACTIVE_NNUE, rd);
    std::fclose(fp);
    return ok;
}

void unload_nnue() {
    ensure_nnue_object();
    ACTIVE_NNUE->free_all();
}

void set_nnue_blend(int pct) {
    int np = std::max(0, std::min(100, pct));
    NNUE_BLEND_PCT.store(np, std::memory_order_relaxed);
}

void try_autoload_default_nnue(const char *argv0) {
#if defined(TULPAR_EMBED_NNUE)
    if (load_embedded_nnue()) return;
#endif
    const char *candidates[] = { "tulpar_gen3_best.nnue" };
    for (const char *c : candidates) {
        if (load_nnue_file(c)) return;
    }
    if (argv0 && argv0[0]) {
        std::string exe_p(argv0);
        size_t pos = exe_p.find_last_of("/\\");
        if (pos != std::string::npos) {
            std::string dir = exe_p.substr(0, pos + 1);
            for (const char *c : candidates) {
                std::string full = dir + c;
                if (load_nnue_file(full.c_str())) return;
            }
        }
    }
}
