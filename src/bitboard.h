/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef TULPAR_BITBOARD_H
#define TULPAR_BITBOARD_H

#include "types.h"

#if defined(__AVX2__) || (defined(USE_PEXT) && defined(__BMI2__))
#include <immintrin.h>
#endif

struct Magic {
    U64 mask;
#if !(defined(USE_PEXT) && defined(__BMI2__))
    U64 magic;
    int shift;
#endif
    U64 *attacks;

    inline int index(U64 occ) const {
#if defined(USE_PEXT) && defined(__BMI2__)
        return static_cast<int>(_pext_u64(occ, mask));
#else
        return static_cast<int>(((occ & mask) * magic) >> shift);
#endif
    }
};

extern U64 KNIGHT_ATTACKS[64];
extern U64 KING_ATTACKS[64];
extern U64 PAWN_ATTACKS[2][64];
extern U64 LINE_BB[64][64];
extern U64 BETWEEN_BB[64][64];

extern Magic ROOK_MAGICS[64];
extern Magic BISHOP_MAGICS[64];

extern U64 ZOBRIST_PIECE[2][6][64];
extern U64 ZOBRIST_CASTLE[16];
extern U64 ZOBRIST_EP[65];
extern U64 ZOBRIST_SIDE;

extern const int MG_VALUE[7];
extern const int EG_VALUE[7];
extern const int SEE_VALUE[7];
extern const int PHASE_INC[6];

extern int MG_PST[2][6][64];
extern int EG_PST[2][6][64];
extern U64 FILE_MASK[8];
extern U64 ADJ_FILE_MASK[8];
extern U64 PASSED_PAWN_MASK[2][64];
extern U64 KING_SHIELD_FRONT[2][8];
extern int LMR_TABLE[64][64];

extern const int PASSED_BONUS_MG[8];
extern const int PASSED_BONUS_EG[8];

inline U64 rook_attacks(int sq, U64 occ) {
    const Magic &m = ROOK_MAGICS[sq];
    return m.attacks[m.index(occ)];
}

inline U64 bishop_attacks(int sq, U64 occ) {
    const Magic &m = BISHOP_MAGICS[sq];
    return m.attacks[m.index(occ)];
}

inline U64 queen_attacks(int sq, U64 occ) {
    return rook_attacks(sq, occ) | bishop_attacks(sq, occ);
}

void init_tables();
void init_lmr_table();
bool probe_kpk_win(int wk, int wp, int bk, int stm, int pawn_color);

void eval_to_wdl_exact(int root_pov_cp, int phase, double &p_win, double &p_draw, double &p_loss);
void eval_to_wdl_fast(int root_pov_cp, int phase, double &p_win, double &p_draw, double &p_loss);
int survival_wdl_transform_direct_cp(int root_pov_cp, double pw, double pd, double pl, double loss_penalty_k);
int survival_wdl_transform_cp(int root_pov_cp, int phase, double loss_penalty_k);
int survival_wdl_inverse_cp(int surv_cp, int phase, double loss_penalty_k);

#endif // TULPAR_BITBOARD_H
