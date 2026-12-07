/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef TULPAR_TYPES_H
#define TULPAR_TYPES_H

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>

#if defined(_WIN32) || defined(_WIN64)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using U64  = uint64_t;
using Move = uint16_t;

enum PieceType : int {
    PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5, NONE = 6
};

enum Color : int {
    WHITE = 0, BLACK = 1
};

enum TulparMode : int {
    MODE_PREDATOR = 0,
    MODE_STANDARD = 1,
    MODE_SURVIVAL = 2
};

static constexpr int INF                  = 32000;
static constexpr int MATE                 = 30000;
static constexpr int KNOWN_WIN_SCORE      = 20000;
static constexpr int MAX_PLY              = 110;
static constexpr int MAX_PV_PLY           = 128;
static constexpr int MAX_THREADS          = 256;
static constexpr int PAWN_TT_SIZE         = 1 << 16;
static constexpr int PAWN_TT_MASK         = PAWN_TT_SIZE - 1;
static constexpr int EVAL_TT_SIZE         = 1 << 17;
static constexpr int EVAL_TT_MASK         = EVAL_TT_SIZE - 1;
static constexpr int CORR_SIZE            = 1 << 14;
static constexpr int CORR_MASK            = CORR_SIZE - 1;

static constexpr int NNUE_MAX_KING_BUCKETS = 32;
static constexpr int NNUE_MAX_L1           = 2048;
static constexpr int NNUE_OUT_BUCKETS      = 8;
static constexpr int NNUE_SCALE            = 400;
static constexpr int NNUE_G3_QA            = 255;
static constexpr int NNUE_G3_L2            = 16;
static constexpr int NNUE_G3_MAX_L2        = 32;
static constexpr int NNUE_G3_L3            = 32;
static constexpr int NNUE_G3_QW            = 64;

inline int pop_lsb(U64 &b) {
    int s = __builtin_ctzll(b);
    b &= b - 1;
    return s;
}

inline int bit_count(U64 b) {
    return __builtin_popcountll(b);
}

inline Move make_move_code(int from, int to, int flags) {
    return static_cast<Move>((from & 63) | ((to & 63) << 6) | ((flags & 15) << 12));
}
inline int  move_from(Move m)        { return m & 63; }
inline int  move_to(Move m)          { return (m >> 6) & 63; }
inline int  move_flags(Move m)       { return (m >> 12) & 15; }
inline bool move_is_capture(Move m)  { return (move_flags(m) & 4) != 0; }
inline bool move_is_promo(Move m)    { return (move_flags(m) & 8) != 0; }
inline int  move_promo_piece(Move m) { return (move_flags(m) & 3) + 1; }

inline U64 xorshift64(U64 &state) {
    U64 x = state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state = x;
    return x;
}

inline long long now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline const char *mode_to_name(int m) {
    switch (m) {
        case MODE_PREDATOR: return "PREDATOR";
        case MODE_SURVIVAL: return "SURVIVAL";
        default:            return "STANDARD";
    }
}

inline FILE *fopen_utf8(const char *path, const char *mode) {
    if (!path || !path[0] || !mode) return nullptr;
#if defined(_WIN32) || defined(_WIN64)
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, nullptr, 0);
    if (wlen > 0) {
        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, &wpath[0], wlen) > 0) {
            std::wstring wmode;
            for (const char *p = mode; *p; ++p) wmode.push_back(static_cast<wchar_t>(static_cast<unsigned char>(*p)));
            FILE *fp = _wfopen(wpath.c_str(), wmode.c_str());
            if (fp) return fp;
        }
    }
#endif
    return std::fopen(path, mode);
}

#ifdef TUNE
#define TUNE_FIELD(name, def, mn, mx) int name = def;
#else
#define TUNE_FIELD(name, def, mn, mx) static constexpr int name = def;
#endif

struct TuneParams {
    // LMR curve & modulation
    TUNE_FIELD(lmr_base_x100,         82,   20,  160)
    TUNE_FIELD(lmr_div_x100,         228,  130,  320)
    TUNE_FIELD(lmr_hist_div,        8155, 1500, 14000)
    TUNE_FIELD(lmr_not_impr_fp,      914,  384, 1536)
    TUNE_FIELD(lmr_ttcap_fp,         928,  256, 1536)

    // Pruning margins
    TUNE_FIELD(razor_base,           197,  100,  450)
    TUNE_FIELD(razor_depth_mul,       79,   40,  180)
    TUNE_FIELD(rfp_margin,            89,   45,  140)
    TUNE_FIELD(rfp_improving_sub,     26,    0,   60)
    TUNE_FIELD(rfp_max_depth,          7,    4,    9)
    TUNE_FIELD(nmp_base_r,             3,    2,    4)
    TUNE_FIELD(nmp_depth_div_x100,   432,  350,  900)
    TUNE_FIELD(nmp_eval_div,         210,  100,  320)
    TUNE_FIELD(futility_base,         63,   40,  220)
    TUNE_FIELD(futility_mul,         112,   45,  180)
    TUNE_FIELD(lmp_base,               3,    2,    8)
    TUNE_FIELD(see_quiet_mul,         50,   20,  120)
    TUNE_FIELD(see_cap_mul,           54,   30,  180)

    // Aspiration & History bonus scaling
    TUNE_FIELD(asp_init_delta,        16,    6,   36)
    TUNE_FIELD(hist_bonus_mul,       214,  100,  380)
    TUNE_FIELD(hist_bonus_sub,       113,    0,  280)

    // ProbCut & Multi-Cut
    TUNE_FIELD(probcut_margin,       168,  100,  320)
    TUNE_FIELD(probcut_min_depth,      5,    4,    7)
    TUNE_FIELD(multicut_min_depth,     6,    5,    9)
    TUNE_FIELD(multicut_r,             3,    2,    4)
    TUNE_FIELD(multicut_m,             6,    4,   10)
    TUNE_FIELD(multicut_c,             3,    2,    5)

    // Extensions (Singular / Double / Negative)
    TUNE_FIELD(se_min_depth,           7,    5,   10)
    TUNE_FIELD(se_depth_mul,           2,    1,    4)
    TUNE_FIELD(se_double_margin,      28,    8,   60)
    TUNE_FIELD(se_double_limit,        6,    2,   12)

    // Correction History weights (sum scaled /4096)
    TUNE_FIELD(corr_pawn_wt,          42,   16,  160)
    TUNE_FIELD(corr_nonpawn_wt,       74,   16,  160)
    TUNE_FIELD(corr_minor_wt,         51,   16,  140)
    TUNE_FIELD(corr_major_wt,         42,   16,  140)
    TUNE_FIELD(corr_cont_wt,          68,   16,  160)
    TUNE_FIELD(corr_max_clamp,       174,   80,  300)

    // SurvivalMode safety & WDL margins
    TUNE_FIELD(surv_rfp_margin,      135,   90,  220)
    TUNE_FIELD(surv_razor_base,      340,  220,  500)
    TUNE_FIELD(surv_qdelta_margin,   320,  200,  450)
    TUNE_FIELD(surv_wdl_scale,        75,   40,  140)
    TUNE_FIELD(surv_draw_base,        20,   15,   25)

    // Volatility thresholds
    TUNE_FIELD(vol_low_thresh,        35,   10,   55)
    TUNE_FIELD(vol_high_thresh,       65,   50,   90)
    TUNE_FIELD(vol_rfp_bonus,         18,    0,   50)
    TUNE_FIELD(vol_fut_bonus,         24,    0,   60)
};

extern TuneParams TP;

#ifdef TUNE
struct TuneEntry {
    const char *name;
    int *ptr;
    int def_val;
    int min_val;
    int max_val;
    bool rebuild_lmr;
};
int tune_count();
int tune_get_meta(int idx, char *name_buf, int buf_size, int *out_def, int *out_min, int *out_max);
int tune_set(const char *name, int value);
#endif

#endif // TULPAR_TYPES_H
