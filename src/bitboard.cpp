/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "bitboard.h"

#include <algorithm>
#include <cmath>
#include <cstring>

TuneParams TP;

U64 KNIGHT_ATTACKS[64];
U64 KING_ATTACKS[64];
U64 PAWN_ATTACKS[2][64];
U64 LINE_BB[64][64];
U64 BETWEEN_BB[64][64];

static U64 ROOK_TABLE[102400];
static U64 BISHOP_TABLE[5248];
Magic ROOK_MAGICS[64];
Magic BISHOP_MAGICS[64];

U64 ZOBRIST_PIECE[2][6][64];
U64 ZOBRIST_CASTLE[16];
U64 ZOBRIST_EP[65];
U64 ZOBRIST_SIDE;

// PeSTO Middlegame & Endgame Values (Ronald Friederich)
const int MG_VALUE[7]  = { 82, 337, 365, 477, 1025, 20000, 0 };
const int EG_VALUE[7]  = { 94, 281, 297, 512,  936, 20000, 0 };
const int SEE_VALUE[7] = { 100, 325, 335, 500, 975, 20000, 0 };
const int PHASE_INC[6] = { 0, 1, 1, 2, 4, 0 };

static const int MG_PAWN_TABLE[64] = {
      0,   0,   0,   0,   0,   0,  0,   0,
     98, 134,  61,  95,  68, 126, 34, -11,
     -6,   7,  26,  31,  65,  56, 25, -20,
    -14,  13,   6,  21,  23,  12, 17, -23,
    -27,  -2,  -5,  12,  17,   6, 10, -25,
    -26,  -4,  -4, -10,   3,   3, 33, -12,
    -35,  -1, -20, -23, -15,  24, 38, -22,
      0,   0,   0,   0,   0,   0,  0,   0,
};

static const int EG_PAWN_TABLE[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
};

static const int MG_KNIGHT_TABLE[64] = {
   -167, -89, -34, -49,  61, -97, -15, -107,
    -73, -41,  72,  36,  23,  62,   7,  -17,
    -47,  60,  37,  65,  84, 129,  73,   44,
     -9,  17,  19,  53,  37,  69,  18,   22,
    -13,   4,  16,  13,  28,  19,  21,   -8,
    -23,  -9,  12,  10,  19,  17,  25,  -16,
    -29, -53, -12,  -3,  -1,  18, -14,  -19,
   -105, -21, -58, -33, -17, -28, -19,  -23,
};

static const int EG_KNIGHT_TABLE[64] = {
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
};

static const int MG_BISHOP_TABLE[64] = {
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
};

static const int EG_BISHOP_TABLE[64] = {
    -14, -21, -11,  -8, -7,  -9, -17, -24,
     -8,  -4,   7, -12, -3, -13,  -4, -14,
      2,  -8,   0,  -1, -2,   6,   0,   4,
     -3,   9,  12,   9, 14,  10,   3,   2,
     -6,   3,  13,  19,  7,  10,  -3,  -9,
    -12,  -3,   8,  10, 13,   3,  -7, -15,
    -14, -18,  -7,  -1,  4,  -9, -15, -27,
    -23,  -9, -23,  -5, -9, -16,  -5, -17,
};

static const int MG_ROOK_TABLE[64] = {
     32,  42,  32,  51, 63,  9,  31,  43,
     27,  32,  58,  62, 80, 67,  26,  44,
     -5,  19,  26,  36, 17, 45,  61,  16,
    -24, -11,   7,  26, 24, 35,  -8, -20,
    -36, -26, -12,  -1,  9, -7,   6, -23,
    -45, -25, -16, -17,  3,  0,  -5, -33,
    -44, -16, -20,  -9, -1, 11,  -6, -71,
    -19, -13,   1,  17, 16,  7, -37, -26,
};

static const int EG_ROOK_TABLE[64] = {
    13, 10, 18, 15, 12,  12,   8,   5,
    11, 13, 13, 11, -3,   3,   8,   3,
     7,  7,  7,  5,  4,  -3,  -5,  -3,
     4,  3, 13,  1,  2,   1,  -1,   2,
     3,  5,  8,  4, -5,  -6,  -8, -11,
    -4,  0, -5, -1, -7, -12,  -8, -16,
    -6, -6,  0,  2, -9,  -9, -11,  -3,
    -9,  2,  3, -1, -5, -13,   4, -20,
};

static const int MG_QUEEN_TABLE[64] = {
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
};

static const int EG_QUEEN_TABLE[64] = {
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
};

static const int MG_KING_TABLE[64] = {
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
};

static const int EG_KING_TABLE[64] = {
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43
};

int MG_PST[2][6][64];
int EG_PST[2][6][64];
U64 FILE_MASK[8];
U64 ADJ_FILE_MASK[8];
U64 PASSED_PAWN_MASK[2][64];
U64 KING_SHIELD_FRONT[2][8];
int LMR_TABLE[64][64];

const int PASSED_BONUS_MG[8] = { 0, 5, 10, 22, 42, 72, 120, 0 };
const int PASSED_BONUS_EG[8] = { 0, 12, 22, 42, 72, 125, 205, 0 };

// WDL Lookup Table
static constexpr int WDL_LUT_MAX_CP = 2000;
static constexpr int WDL_LUT_STEP   = 2;
static constexpr int WDL_LUT_LEN    = (WDL_LUT_MAX_CP * 2) / WDL_LUT_STEP + 1;
static constexpr int WDL_Q          = 16384;
static uint16_t WDL_WIN_LUT[25][WDL_LUT_LEN];

// Exact KPK Endgame Bitbase (~192 KB)
static uint8_t KPK_TABLE[2 * 24 * 64 * 64];
static bool ENGINE_INITIALIZED = false;

void eval_to_wdl_exact(int root_pov_cp, int phase, double &p_win, double &p_draw, double &p_loss) {
    double v = std::max(-2000.0, std::min(2000.0, static_cast<double>(root_pov_cp)));
    int cl_phase = std::max(0, std::min(24, phase));
    double a = 105.0 + 4.5 * (24 - cl_phase);
    double b = 75.0 + 1.0 * (24 - cl_phase);
    p_win  = 1.0 / (1.0 + std::exp((a - v) / b));
    p_loss = 1.0 / (1.0 + std::exp((a + v) / b));
    p_draw = std::max(0.0, 1.0 - p_win - p_loss);
    double s = p_win + p_draw + p_loss;
    if (s > 0.0) { p_win /= s; p_draw /= s; p_loss /= s; }
}

static void init_wdl_lut() {
    for (int ph = 0; ph <= 24; ++ph) {
        for (int i = 0; i < WDL_LUT_LEN; ++i) {
            int cp = -WDL_LUT_MAX_CP + i * WDL_LUT_STEP;
            double pw = 0.0, pd = 0.0, pl = 0.0;
            eval_to_wdl_exact(cp, ph, pw, pd, pl);
            int q = static_cast<int>(std::llround(pw * static_cast<double>(WDL_Q)));
            WDL_WIN_LUT[ph][i] = static_cast<uint16_t>(std::max(0, std::min(WDL_Q, q)));
        }
    }
}

void eval_to_wdl_fast(int root_pov_cp, int phase, double &p_win, double &p_draw, double &p_loss) {
    int cl_phase = std::max(0, std::min(24, phase));
    int cl_cp = std::max(-WDL_LUT_MAX_CP, std::min(WDL_LUT_MAX_CP, root_pov_cp));
    int idx_w = (cl_cp + WDL_LUT_MAX_CP) / WDL_LUT_STEP;
    int idx_l = (-cl_cp + WDL_LUT_MAX_CP) / WDL_LUT_STEP;
    p_win  = static_cast<double>(WDL_WIN_LUT[cl_phase][idx_w]) * (1.0 / static_cast<double>(WDL_Q));
    p_loss = static_cast<double>(WDL_WIN_LUT[cl_phase][idx_l]) * (1.0 / static_cast<double>(WDL_Q));
    p_draw = std::max(0.0, 1.0 - p_win - p_loss);
}

int survival_wdl_transform_direct_cp(int root_pov_cp, double pw, double pd, double pl, double loss_penalty_k) {
    if (std::abs(root_pov_cp) >= 19500) return root_pov_cp;
    double u_asym = pw + 0.5 * pd - loss_penalty_k * pl;
    double u_neut = pw + 0.5 * pd;
    int delta_cp = static_cast<int>(std::llround((u_asym - u_neut) * static_cast<double>(TP.surv_wdl_scale)));
    int res = root_pov_cp + delta_cp;
    return std::max(-25000, std::min(25000, res));
}

int survival_wdl_transform_cp(int root_pov_cp, int phase, double loss_penalty_k) {
    if (std::abs(root_pov_cp) >= 19500) return root_pov_cp;
    double pw = 0.0, pd = 0.0, pl = 0.0;
    eval_to_wdl_fast(root_pov_cp, phase, pw, pd, pl);
    return survival_wdl_transform_direct_cp(root_pov_cp, pw, pd, pl, loss_penalty_k);
}

int survival_wdl_inverse_cp(int surv_cp, int phase, double loss_penalty_k) {
    if (std::abs(surv_cp) >= 19500) return surv_cp;
    int lo = -2000, hi = 2000;
    for (int it = 0; it < 14; ++it) {
        int mid = (lo + hi) >> 1;
        if (survival_wdl_transform_cp(mid, phase, loss_penalty_k) < surv_cp) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

void init_lmr_table() {
    double base = static_cast<double>(TP.lmr_base_x100) * 0.01;
    double div  = std::max(0.5, static_cast<double>(TP.lmr_div_x100) * 0.01);
    for (int d = 0; d < 64; ++d) {
        for (int m = 0; m < 64; ++m) {
            if (d == 0 || m == 0) LMR_TABLE[d][m] = 0;
            else LMR_TABLE[d][m] = static_cast<int>(std::llround(1024.0 * (base + std::log(static_cast<double>(d)) * std::log(static_cast<double>(m)) / div)));
        }
    }
}

static U64 mask_rook_occ(int sq) {
    U64 attacks = 0ULL;
    int r = sq >> 3, c = sq & 7;
    for (int tr = r + 1; tr <= 6; ++tr) attacks |= (1ULL << (tr * 8 + c));
    for (int tr = r - 1; tr >= 1; --tr) attacks |= (1ULL << (tr * 8 + c));
    for (int tc = c + 1; tc <= 6; ++tc) attacks |= (1ULL << (r * 8 + tc));
    for (int tc = c - 1; tc >= 1; --tc) attacks |= (1ULL << (r * 8 + tc));
    return attacks;
}

static U64 mask_bishop_occ(int sq) {
    U64 attacks = 0ULL;
    int r = sq >> 3, c = sq & 7;
    for (int tr = r + 1, tc = c + 1; tr <= 6 && tc <= 6; ++tr, ++tc) attacks |= (1ULL << (tr * 8 + tc));
    for (int tr = r + 1, tc = c - 1; tr <= 6 && tc >= 1; ++tr, --tc) attacks |= (1ULL << (tr * 8 + tc));
    for (int tr = r - 1, tc = c + 1; tr >= 1 && tc <= 6; --tr, ++tc) attacks |= (1ULL << (tr * 8 + tc));
    for (int tr = r - 1, tc = c - 1; tr >= 1 && tc >= 1; --tr, --tc) attacks |= (1ULL << (tr * 8 + tc));
    return attacks;
}

static U64 rook_attacks_slow(int sq, U64 block) {
    U64 attacks = 0ULL;
    int r = sq >> 3, c = sq & 7;
    for (int tr = r + 1; tr <= 7; ++tr) { U64 b = 1ULL << (tr * 8 + c); attacks |= b; if (block & b) break; }
    for (int tr = r - 1; tr >= 0; --tr) { U64 b = 1ULL << (tr * 8 + c); attacks |= b; if (block & b) break; }
    for (int tc = c + 1; tc <= 7; ++tc) { U64 b = 1ULL << (r * 8 + tc); attacks |= b; if (block & b) break; }
    for (int tc = c - 1; tc >= 0; --tc) { U64 b = 1ULL << (r * 8 + tc); attacks |= b; if (block & b) break; }
    return attacks;
}

static U64 bishop_attacks_slow(int sq, U64 block) {
    U64 attacks = 0ULL;
    int r = sq >> 3, c = sq & 7;
    for (int tr = r + 1, tc = c + 1; tr <= 7 && tc <= 7; ++tr, ++tc) { U64 b = 1ULL << (tr * 8 + tc); attacks |= b; if (block & b) break; }
    for (int tr = r + 1, tc = c - 1; tr <= 7 && tc >= 0; ++tr, --tc) { U64 b = 1ULL << (tr * 8 + tc); attacks |= b; if (block & b) break; }
    for (int tr = r - 1, tc = c + 1; tr >= 0 && tc <= 7; --tr, ++tc) { U64 b = 1ULL << (tr * 8 + tc); attacks |= b; if (block & b) break; }
    for (int tr = r - 1, tc = c - 1; tr >= 0 && tc >= 0; --tr, --tc) { U64 b = 1ULL << (tr * 8 + tc); attacks |= b; if (block & b) break; }
    return attacks;
}

static void init_magics() {
    U64 *r_ptr = ROOK_TABLE;
    U64 *b_ptr = BISHOP_TABLE;

    U64 blockers[4096];
    U64 attacks[4096];
#if !(defined(USE_PEXT) && defined(__BMI2__))
    U64 prng = 0x104A2B7D9E3779B9ULL;
    int used_iter[4096];
    U64 used_att[4096];
#endif

    for (int is_rook = 0; is_rook <= 1; ++is_rook) {
        for (int sq = 0; sq < 64; ++sq) {
            U64 mask = is_rook ? mask_rook_occ(sq) : mask_bishop_occ(sq);
            int bits = bit_count(mask);
            int n = 1 << bits;

            int bit_idx[12];
            int nb = 0;
            U64 mtmp = mask;
            while (mtmp) bit_idx[nb++] = pop_lsb(mtmp);

            for (int i = 0; i < n; ++i) {
                U64 occ = 0ULL;
                for (int b = 0; b < nb; ++b) {
                    if (i & (1 << b)) occ |= (1ULL << bit_idx[b]);
                }
                blockers[i] = occ;
                attacks[i] = is_rook ? rook_attacks_slow(sq, occ) : bishop_attacks_slow(sq, occ);
            }

            Magic &me = is_rook ? ROOK_MAGICS[sq] : BISHOP_MAGICS[sq];
            me.mask = mask;
#if !(defined(USE_PEXT) && defined(__BMI2__))
            std::memset(used_iter, 0, sizeof(int) * n);
            int iter = 0;
            int shift = 64 - bits;
            U64 magic = 0ULL;
            while (true) {
                U64 m1 = xorshift64(prng);
                U64 m2 = xorshift64(prng);
                U64 m3 = xorshift64(prng);
                magic = m1 & m2 & m3;
                if (bit_count((mask * magic) & 0xFF00000000000000ULL) < 6) continue;
                iter++;
                bool fail = false;
                for (int i = 0; i < n; ++i) {
                    int idx = static_cast<int>((blockers[i] * magic) >> shift);
                    if (used_iter[idx] != iter) {
                        used_iter[idx] = iter;
                        used_att[idx] = attacks[i];
                    } else if (used_att[idx] != attacks[i]) {
                        fail = true;
                        break;
                    }
                }
                if (!fail) break;
            }
            me.magic = magic;
            me.shift = shift;
#endif
            me.attacks = is_rook ? r_ptr : b_ptr;
            for (int i = 0; i < n; ++i) {
                me.attacks[me.index(blockers[i])] = attacks[i];
            }
            if (is_rook) r_ptr += n;
            else b_ptr += n;
        }
    }
}

static inline int kpk_index(int stm, int wp_idx24, int wk, int bk) {
    return (((stm * 24 + wp_idx24) << 12) | (wk << 6) | bk);
}

static inline int kpk_wp_from_idx24(int idx24) {
    int r = 1 + (idx24 >> 2);
    int f = idx24 & 3;
    return (r << 3) | f;
}

static inline int kpk_idx24_from_wp(int wp) {
    int r = wp >> 3;
    int f = wp & 7;
    return ((r - 1) << 2) | f;
}

static void init_kpk_bitbase() {
    std::memset(KPK_TABLE, 0, sizeof(KPK_TABLE));
    for (int stm = 0; stm < 2; ++stm) {
        for (int wp24 = 0; wp24 < 24; ++wp24) {
            int wp = kpk_wp_from_idx24(wp24);
            for (int wk = 0; wk < 64; ++wk) {
                for (int bk = 0; bk < 64; ++bk) {
                    int idx = kpk_index(stm, wp24, wk, bk);
                    if (wk == bk || wk == wp || bk == wp || (KING_ATTACKS[wk] & (1ULL << bk))) {
                        KPK_TABLE[idx] = 1;
                        continue;
                    }
                    if (stm == WHITE && (PAWN_ATTACKS[WHITE][wp] & (1ULL << bk))) {
                        KPK_TABLE[idx] = 1;
                        continue;
                    }
                    if (stm == BLACK) {
                        bool can_cap_pawn = (KING_ATTACKS[bk] & (1ULL << wp)) && !(KING_ATTACKS[wk] & (1ULL << wp));
                        if (can_cap_pawn) KPK_TABLE[idx] = 1;
                    } else {
                        if ((wp >> 3) == 6) {
                            int promo_sq = wp + 8;
                            if (wk != promo_sq && bk != promo_sq &&
                                (!(KING_ATTACKS[bk] & (1ULL << promo_sq)) || (KING_ATTACKS[wk] & (1ULL << promo_sq)))) {
                                KPK_TABLE[idx] = 2;
                            }
                        }
                    }
                }
            }
        }
    }

    bool changed = true;
    while (changed) {
        changed = false;
        for (int stm = 0; stm < 2; ++stm) {
            for (int wp24 = 0; wp24 < 24; ++wp24) {
                int wp = kpk_wp_from_idx24(wp24);
                int wr = wp >> 3;
                for (int wk = 0; wk < 64; ++wk) {
                    for (int bk = 0; bk < 64; ++bk) {
                        int idx = kpk_index(stm, wp24, wk, bk);
                        if (KPK_TABLE[idx] != 0) continue;

                        if (stm == WHITE) {
                            bool found_win = false;
                            bool has_unknown = false;
                            U64 km = KING_ATTACKS[wk] & ~(1ULL << wp) & ~(1ULL << bk) & ~KING_ATTACKS[bk];
                            while (km) {
                                int nwk = pop_lsb(km);
                                uint8_t child = KPK_TABLE[kpk_index(BLACK, wp24, nwk, bk)];
                                if (child == 2) { found_win = true; break; }
                                if (child == 0) has_unknown = true;
                            }
                            if (!found_win && wr < 6) {
                                int nwp = wp + 8;
                                if (nwp != wk && nwp != bk) {
                                    uint8_t child = KPK_TABLE[kpk_index(BLACK, kpk_idx24_from_wp(nwp), wk, bk)];
                                    if (child == 2) found_win = true;
                                    else if (child == 0) has_unknown = true;
                                }
                            }
                            if (!found_win && wr == 1) {
                                int sq1 = wp + 8, nwp = wp + 16;
                                if (sq1 != wk && sq1 != bk && nwp != wk && nwp != bk) {
                                    uint8_t child = KPK_TABLE[kpk_index(BLACK, kpk_idx24_from_wp(nwp), wk, bk)];
                                    if (child == 2) found_win = true;
                                    else if (child == 0) has_unknown = true;
                                }
                            }
                            if (found_win) { KPK_TABLE[idx] = 2; changed = true; }
                            else if (!has_unknown) { KPK_TABLE[idx] = 1; changed = true; }
                        } else {
                            bool found_draw = false;
                            bool has_unknown = false;
                            U64 illegal_sq = KING_ATTACKS[wk] | PAWN_ATTACKS[WHITE][wp] | (1ULL << wk);
                            U64 km = KING_ATTACKS[bk] & ~illegal_sq;
                            if (!km) {
                                KPK_TABLE[idx] = 1; changed = true; continue;
                            }
                            while (km) {
                                int nbk = pop_lsb(km);
                                if (nbk == wp) { found_draw = true; break; }
                                uint8_t child = KPK_TABLE[kpk_index(WHITE, wp24, wk, nbk)];
                                if (child == 1) { found_draw = true; break; }
                                if (child == 0) has_unknown = true;
                            }
                            if (found_draw) { KPK_TABLE[idx] = 1; changed = true; }
                            else if (!has_unknown) { KPK_TABLE[idx] = 2; changed = true; }
                        }
                    }
                }
            }
        }
    }
}

bool probe_kpk_win(int wk, int wp, int bk, int stm, int pawn_color) {
    if (pawn_color == BLACK) {
        wk ^= 56; wp ^= 56; bk ^= 56;
        stm ^= 1;
    }
    if ((wp & 7) >= 4) {
        wk ^= 7; wp ^= 7; bk ^= 7;
    }
    int r = wp >> 3;
    if (r < 1 || r > 6) return false;
    return KPK_TABLE[kpk_index(stm, kpk_idx24_from_wp(wp), wk, bk)] == 2;
}

void init_tables() {
    if (ENGINE_INITIALIZED) return;
    ENGINE_INITIALIZED = true;

    const int *mg_tables[6] = { MG_PAWN_TABLE, MG_KNIGHT_TABLE, MG_BISHOP_TABLE, MG_ROOK_TABLE, MG_QUEEN_TABLE, MG_KING_TABLE };
    const int *eg_tables[6] = { EG_PAWN_TABLE, EG_KNIGHT_TABLE, EG_BISHOP_TABLE, EG_ROOK_TABLE, EG_QUEEN_TABLE, EG_KING_TABLE };

    for (int p = 0; p < 6; ++p) {
        for (int sq = 0; sq < 64; ++sq) {
            MG_PST[WHITE][p][sq] = MG_VALUE[p] + mg_tables[p][sq ^ 56];
            EG_PST[WHITE][p][sq] = EG_VALUE[p] + eg_tables[p][sq ^ 56];
            MG_PST[BLACK][p][sq] = MG_VALUE[p] + mg_tables[p][sq];
            EG_PST[BLACK][p][sq] = EG_VALUE[p] + eg_tables[p][sq];
        }
    }

    init_lmr_table();

    for (int f = 0; f < 8; ++f) {
        FILE_MASK[f] = 0x0101010101010101ULL << f;
        ADJ_FILE_MASK[f] = 0ULL;
        if (f > 0) ADJ_FILE_MASK[f] |= 0x0101010101010101ULL << (f - 1);
        if (f < 7) ADJ_FILE_MASK[f] |= 0x0101010101010101ULL << (f + 1);
    }

    for (int f = 0; f < 8; ++f) {
        int fc = std::max(1, std::min(6, f));
        U64 files3 = FILE_MASK[fc - 1] | FILE_MASK[fc] | FILE_MASK[fc + 1];
        KING_SHIELD_FRONT[WHITE][f] = files3 & (0x0000000000FFFF00ULL);
        KING_SHIELD_FRONT[BLACK][f] = files3 & (0x00FFFF0000000000ULL);
    }

    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3;
        int f = sq & 7;
        U64 files = FILE_MASK[f] | ADJ_FILE_MASK[f];
        U64 w_front = 0ULL, b_front = 0ULL;
        for (int nr = r + 1; nr < 8; ++nr) w_front |= (0xFFULL << (nr * 8));
        for (int nr = 0; nr < r; ++nr) b_front |= (0xFFULL << (nr * 8));
        PASSED_PAWN_MASK[WHITE][sq] = files & w_front;
        PASSED_PAWN_MASK[BLACK][sq] = files & b_front;

        U64 n_att = 0ULL;
        const int nr[8] = {-2,-2,-1,-1, 1, 1, 2, 2};
        const int nf[8] = {-1, 1,-2, 2,-2, 2,-1, 1};
        for (int i = 0; i < 8; ++i) {
            int tr = r + nr[i], tf = f + nf[i];
            if (tr >= 0 && tr < 8 && tf >= 0 && tf < 8) n_att |= (1ULL << (tr * 8 + tf));
        }
        KNIGHT_ATTACKS[sq] = n_att;

        U64 k_att = 0ULL;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int df = -1; df <= 1; ++df) {
                if (dr == 0 && df == 0) continue;
                int tr = r + dr, tf = f + df;
                if (tr >= 0 && tr < 8 && tf >= 0 && tf < 8) k_att |= (1ULL << (tr * 8 + tf));
            }
        }
        KING_ATTACKS[sq] = k_att;

        U64 wp = 0ULL, bp = 0ULL;
        if (r < 7) {
            if (f > 0) wp |= (1ULL << ((r + 1) * 8 + (f - 1)));
            if (f < 7) wp |= (1ULL << ((r + 1) * 8 + (f + 1)));
        }
        if (r > 0) {
            if (f > 0) bp |= (1ULL << ((r - 1) * 8 + (f - 1)));
            if (f < 7) bp |= (1ULL << ((r - 1) * 8 + (f + 1)));
        }
        PAWN_ATTACKS[WHITE][sq] = wp;
        PAWN_ATTACKS[BLACK][sq] = bp;
    }

    init_magics();
    for (int s1 = 0; s1 < 64; ++s1) {
        U64 r1 = ROOK_MAGICS[s1].attacks[ROOK_MAGICS[s1].index(0ULL)];
        U64 b1 = BISHOP_MAGICS[s1].attacks[BISHOP_MAGICS[s1].index(0ULL)];
        for (int s2 = 0; s2 < 64; ++s2) {
            LINE_BB[s1][s2] = 0ULL;
            BETWEEN_BB[s1][s2] = 0ULL;
            if (s1 == s2) continue;
            U64 b_s1 = 1ULL << s1, b_s2 = 1ULL << s2;
            if (b1 & b_s2) {
                U64 b2 = BISHOP_MAGICS[s2].attacks[BISHOP_MAGICS[s2].index(0ULL)];
                LINE_BB[s1][s2] = (b1 & b2) | b_s1 | b_s2;
                BETWEEN_BB[s1][s2] = BISHOP_MAGICS[s1].attacks[BISHOP_MAGICS[s1].index(b_s2)] &
                                     BISHOP_MAGICS[s2].attacks[BISHOP_MAGICS[s2].index(b_s1)];
            } else if (r1 & b_s2) {
                U64 r2 = ROOK_MAGICS[s2].attacks[ROOK_MAGICS[s2].index(0ULL)];
                LINE_BB[s1][s2] = (r1 & r2) | b_s1 | b_s2;
                BETWEEN_BB[s1][s2] = ROOK_MAGICS[s1].attacks[ROOK_MAGICS[s1].index(b_s2)] &
                                     ROOK_MAGICS[s2].attacks[ROOK_MAGICS[s2].index(b_s1)];
            }
        }
    }
    init_kpk_bitbase();
    init_wdl_lut();

    U64 seed = 0x9E3779B97F4A7C15ULL;
    for (int c = 0; c < 2; ++c)
        for (int p = 0; p < 6; ++p)
            for (int s = 0; s < 64; ++s)
                ZOBRIST_PIECE[c][p][s] = xorshift64(seed);
    for (int i = 0; i < 16; ++i) ZOBRIST_CASTLE[i] = xorshift64(seed);
    for (int i = 0; i < 65; ++i) ZOBRIST_EP[i] = xorshift64(seed);
    ZOBRIST_SIDE = xorshift64(seed);
}

#ifdef TUNE
static const TuneEntry TUNE_REGISTRY[] = {
    { "Tune_lmr_base_x100",       &TP.lmr_base_x100,       82,   20,  160, true  },
    { "Tune_lmr_div_x100",        &TP.lmr_div_x100,       228,  130,  320, true  },
    { "Tune_lmr_hist_div",        &TP.lmr_hist_div,      8155, 1500, 14000, false },
    { "Tune_lmr_not_impr_fp",     &TP.lmr_not_impr_fp,    914,  384, 1536, false },
    { "Tune_lmr_ttcap_fp",        &TP.lmr_ttcap_fp,       928,  256, 1536, false },
    { "Tune_razor_base",          &TP.razor_base,         197,  100,  450, false },
    { "Tune_razor_depth_mul",     &TP.razor_depth_mul,     79,   40,  180, false },
    { "Tune_rfp_margin",          &TP.rfp_margin,          89,   45,  140, false },
    { "Tune_rfp_improving_sub",   &TP.rfp_improving_sub,   26,    0,   60, false },
    { "Tune_rfp_max_depth",       &TP.rfp_max_depth,        7,    4,    9, false },
    { "Tune_nmp_base_r",          &TP.nmp_base_r,           3,    2,    4, false },
    { "Tune_nmp_depth_div_x100",  &TP.nmp_depth_div_x100, 432,  350,  900, false },
    { "Tune_nmp_eval_div",        &TP.nmp_eval_div,       210,  100,  320, false },
    { "Tune_futility_base",       &TP.futility_base,       63,   40,  220, false },
    { "Tune_futility_mul",        &TP.futility_mul,       112,   45,  180, false },
    { "Tune_lmp_base",            &TP.lmp_base,             3,    2,    8, false },
    { "Tune_see_quiet_mul",       &TP.see_quiet_mul,       50,   20,  120, false },
    { "Tune_see_cap_mul",         &TP.see_cap_mul,         54,   30,  180, false },
    { "Tune_asp_init_delta",      &TP.asp_init_delta,      16,    6,   36, false },
    { "Tune_hist_bonus_mul",      &TP.hist_bonus_mul,     214,  100,  380, false },
    { "Tune_hist_bonus_sub",      &TP.hist_bonus_sub,     113,    0,  280, false },
    { "Tune_probcut_margin",      &TP.probcut_margin,     168,  100,  320, false },
    { "Tune_probcut_min_depth",   &TP.probcut_min_depth,    5,    4,    7, false },
    { "Tune_multicut_min_depth",  &TP.multicut_min_depth,   6,    5,    9, false },
    { "Tune_multicut_r",          &TP.multicut_r,           3,    2,    4, false },
    { "Tune_multicut_m",          &TP.multicut_m,           6,    4,   10, false },
    { "Tune_multicut_c",          &TP.multicut_c,           3,    2,    5, false },
    { "Tune_se_min_depth",        &TP.se_min_depth,         7,    5,   10, false },
    { "Tune_se_depth_mul",        &TP.se_depth_mul,         2,    1,    4, false },
    { "Tune_se_double_margin",    &TP.se_double_margin,    28,    8,   60, false },
    { "Tune_se_double_limit",     &TP.se_double_limit,      6,    2,   12, false },
    { "Tune_corr_pawn_wt",        &TP.corr_pawn_wt,        42,   16,  160, false },
    { "Tune_corr_nonpawn_wt",     &TP.corr_nonpawn_wt,     74,   16,  160, false },
    { "Tune_corr_minor_wt",       &TP.corr_minor_wt,       51,   16,  140, false },
    { "Tune_corr_major_wt",       &TP.corr_major_wt,       42,   16,  140, false },
    { "Tune_corr_cont_wt",        &TP.corr_cont_wt,        68,   16,  160, false },
    { "Tune_corr_max_clamp",      &TP.corr_max_clamp,     174,   80,  300, false },
    { "Tune_surv_rfp_margin",     &TP.surv_rfp_margin,    135,   90,  220, false },
    { "Tune_surv_razor_base",     &TP.surv_razor_base,    340,  220,  500, false },
    { "Tune_surv_qdelta_margin",  &TP.surv_qdelta_margin, 320,  200,  450, false },
    { "Tune_surv_wdl_scale",      &TP.surv_wdl_scale,      75,   40,  140, false },
    { "Tune_surv_draw_base",      &TP.surv_draw_base,      20,   15,   25, false },
    { "Tune_vol_low_thresh",      &TP.vol_low_thresh,      35,   10,   55, false },
    { "Tune_vol_high_thresh",     &TP.vol_high_thresh,     65,   50,   90, false },
    { "Tune_vol_rfp_bonus",       &TP.vol_rfp_bonus,       18,    0,   50, false },
    { "Tune_vol_fut_bonus",       &TP.vol_fut_bonus,       24,    0,   60, false }
};
static constexpr int TUNE_REG_COUNT = static_cast<int>(sizeof(TUNE_REGISTRY) / sizeof(TUNE_REGISTRY[0]));

int tune_count() { return TUNE_REG_COUNT; }
int tune_get_meta(int idx, char *name_buf, int buf_size, int *out_def, int *out_min, int *out_max) {
    if (idx < 0 || idx >= TUNE_REG_COUNT) return 0;
    const TuneEntry &e = TUNE_REGISTRY[idx];
    if (name_buf && buf_size > 0) std::snprintf(name_buf, static_cast<size_t>(buf_size), "%s", e.name);
    if (out_def) *out_def = e.def_val;
    if (out_min) *out_min = e.min_val;
    if (out_max) *out_max = e.max_val;
    return 1;
}
int tune_set(const char *name, int value) {
    if (!name) return 0;
    for (int i = 0; i < TUNE_REG_COUNT; ++i) {
        if (std::strcmp(TUNE_REGISTRY[i].name, name) == 0) {
            int clamped = std::max(TUNE_REGISTRY[i].min_val, std::min(TUNE_REGISTRY[i].max_val, value));
            *(TUNE_REGISTRY[i].ptr) = clamped;
            if (TUNE_REGISTRY[i].rebuild_lmr) init_lmr_table();
            return 1;
        }
    }
    return 0;
}
#endif
