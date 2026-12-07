/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef TULPAR_NNUE_H
#define TULPAR_NNUE_H

#include "board.h"
#include <atomic>
#include <cstdint>

enum Tulpar3Flags : uint32_t {
    T3_FLAG_WDL_VOL   = 1U << 2,
    T3_FLAG_PSQT      = 1U << 3,
    T3_FLAG_MAT_SCALE = 1U << 4
};

struct alignas(32) NNUEWeights {
    bool     loaded       = false;
    uint32_t version      = 0;
    int      king_buckets = 32;
    int      feat_dim     = 32 * 768;
    int      l1_size      = 2048;
    int      out_buckets  = NNUE_OUT_BUCKETS;
    uint32_t flags        = 0;
    int      qa           = NNUE_G3_QA;
    int      g3_l2_size   = NNUE_G3_L2;
    int      g3_l3_size   = NNUE_G3_L3;
    int      g3_q_w       = NNUE_G3_QW;
    int      g3_scale     = NNUE_SCALE;
    uint64_t load_gen     = 0;

    const int16_t *l1_w   = nullptr;
    const int32_t *psqt   = nullptr;
    bool owns_l1_w        = false;
    bool owns_psqt        = false;
    alignas(32) int16_t l1_b[NNUE_MAX_L1] = {};

    int8_t  *g3_l2_w      = nullptr;
    int8_t  *g3_l2_w_avx2 = nullptr;
    int32_t *g3_l2_b      = nullptr;
    int8_t  *g3_l3_w      = nullptr;
    int32_t *g3_l3_b      = nullptr;
    int8_t  *g3_out_w     = nullptr;
    int32_t *g3_out_b     = nullptr;
    int8_t  *g3_wdl_w     = nullptr;
    int32_t *g3_wdl_b     = nullptr;

    void free_all();
    ~NNUEWeights() { free_all(); }
};

struct alignas(32) NNUEAcc {
    alignas(32) int16_t v[2][NNUE_MAX_L1];
    alignas(32) int32_t psqt[2][NNUE_OUT_BUCKETS];
};

struct alignas(32) FinnyEntry {
    alignas(32) int16_t v[NNUE_MAX_L1];
    alignas(32) int32_t psqt[NNUE_OUT_BUCKETS];
    U64 pieces[2][6];
    const NNUEWeights *owner_nnue;
    uint64_t owner_gen;
};

extern NNUEWeights *ACTIVE_NNUE;
extern std::atomic<int> NNUE_BLEND_PCT;

void ensure_nnue_object();
void free_nnue_object();
bool load_embedded_nnue();
bool load_nnue_file(const char *path);
void unload_nnue();
void set_nnue_blend(int pct);
void try_autoload_default_nnue(const char *argv0);

void nnue_refresh_perspective(const NNUEWeights *nw, int16_t *dst, int32_t *pdst, const Board &b, int c);
void nnue_refresh_perspective_finny(
    FinnyEntry finny[2][NNUE_MAX_KING_BUCKETS][2],
    const NNUEWeights *nw, int16_t *dst, int32_t *pdst, const Board &b, int c
);
void nnue_update_move(
    FinnyEntry finny[2][NNUE_MAX_KING_BUCKETS][2],
    const NNUEWeights *nw, NNUEAcc &dst, const NNUEAcc &src,
    const Board &before, const Board &after, Move m
);
int nnue_eval_gen3(
    const NNUEWeights *nw, const NNUEAcc &acc, const Board &b,
    bool need_wdl, bool need_vol,
    double &out_pw, double &out_pd, double &out_pl, int &out_vol, bool &out_has_wdl
);
int nnue_eval_gen3_scalar(
    const NNUEWeights *nw, const NNUEAcc &acc, const Board &b,
    bool need_wdl, bool need_vol,
    double &out_pw, double &out_pd, double &out_pl, int &out_vol, bool &out_has_wdl
);

#endif // TULPAR_NNUE_H
