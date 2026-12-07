/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef TULPAR_BOARD_H
#define TULPAR_BOARD_H

#include "bitboard.h"
#include <string>

struct Board {
    U64 pieces[2][6];
    U64 occ[2];
    U64 all_occ;
    uint8_t piece_on[64];
    uint8_t color_on[64];
    int side;
    int castle;
    int ep_sq;
    uint8_t halfmove;
    U64 hash;
    U64 pawn_hash;
    U64 nonpawn_hash[2];
    U64 minor_hash;
    U64 major_hash;
    int phase;
};

inline U64 all_pawn_attacks(U64 pawns, int side) {
    if (side == WHITE) {
        return ((pawns & ~FILE_MASK[0]) << 7) | ((pawns & ~FILE_MASK[7]) << 9);
    } else {
        return ((pawns & ~FILE_MASK[7]) >> 7) | ((pawns & ~FILE_MASK[0]) >> 9);
    }
}

inline bool is_square_attacked_occ(const Board &b, int sq, int by_side, U64 occ) {
    if (PAWN_ATTACKS[by_side ^ 1][sq] & b.pieces[by_side][PAWN]) return true;
    if (KNIGHT_ATTACKS[sq] & b.pieces[by_side][KNIGHT]) return true;
    if (KING_ATTACKS[sq] & b.pieces[by_side][KING]) return true;
    if (bishop_attacks(sq, occ) & (b.pieces[by_side][BISHOP] | b.pieces[by_side][QUEEN])) return true;
    if (rook_attacks(sq, occ) & (b.pieces[by_side][ROOK] | b.pieces[by_side][QUEEN])) return true;
    return false;
}

inline bool is_square_attacked(const Board &b, int sq, int by_side) {
    return is_square_attacked_occ(b, sq, by_side, b.all_occ);
}

inline bool in_check(const Board &b, int side) {
    U64 k = b.pieces[side][KING];
    if (!k) return true;
    int k_sq = __builtin_ctzll(k);
    return is_square_attacked(b, k_sq, side ^ 1);
}

inline U64 slider_blockers(const Board &b, int ksq, int attacker_side) {
    U64 blockers = 0ULL;
    U64 snipers = (rook_attacks(ksq, 0ULL) & (b.pieces[attacker_side][ROOK] | b.pieces[attacker_side][QUEEN])) |
                  (bishop_attacks(ksq, 0ULL) & (b.pieces[attacker_side][BISHOP] | b.pieces[attacker_side][QUEEN]));
    U64 occ = b.all_occ;
    while (snipers) {
        int sq = pop_lsb(snipers);
        U64 btw = BETWEEN_BB[ksq][sq] & occ;
        if (btw && !(btw & (btw - 1))) blockers |= btw;
    }
    return blockers;
}

inline U64 checkers_to_king(const Board &b, int side, int ksq) {
    int opp = side ^ 1;
    U64 occ = b.all_occ;
    return (PAWN_ATTACKS[side][ksq] & b.pieces[opp][PAWN]) |
           (KNIGHT_ATTACKS[ksq] & b.pieces[opp][KNIGHT]) |
           (bishop_attacks(ksq, occ) & (b.pieces[opp][BISHOP] | b.pieces[opp][QUEEN])) |
           (rook_attacks(ksq, occ) & (b.pieces[opp][ROOK] | b.pieces[opp][QUEEN]));
}

inline U64 attackers_to_sq(const Board &b, int sq, U64 occ) {
    U64 diag = bishop_attacks(sq, occ);
    U64 orth = rook_attacks(sq, occ);
    return (PAWN_ATTACKS[BLACK][sq] & b.pieces[WHITE][PAWN]) |
           (PAWN_ATTACKS[WHITE][sq] & b.pieces[BLACK][PAWN]) |
           (KNIGHT_ATTACKS[sq] & (b.pieces[WHITE][KNIGHT] | b.pieces[BLACK][KNIGHT])) |
           (KING_ATTACKS[sq] & (b.pieces[WHITE][KING] | b.pieces[BLACK][KING])) |
           (diag & (b.pieces[WHITE][BISHOP] | b.pieces[BLACK][BISHOP] | b.pieces[WHITE][QUEEN] | b.pieces[BLACK][QUEEN])) |
           (orth & (b.pieces[WHITE][ROOK] | b.pieces[BLACK][ROOK] | b.pieces[WHITE][QUEEN] | b.pieces[BLACK][QUEEN]));
}

bool has_legal_ep_capture(const Board &b, int ep_cand);
bool see_ge(const Board &b, Move m, int threshold);
bool is_pseudo_legal(const Board &b, Move m);
void make_move_unchecked(Board &b, Move m);
inline bool make_move(Board &b, Move m) {
    int side = b.side;
    make_move_unchecked(b, m);
    return !in_check(b, side);
}
void make_null_move(Board &b);

template<bool CapturesOnly>
int generate_pseudo_moves_tpl(const Board &b, Move *list);

inline int generate_pseudo_moves(const Board &b, Move *list, bool captures_only) {
    return captures_only ? generate_pseudo_moves_tpl<true>(b, list)
                         : generate_pseudo_moves_tpl<false>(b, list);
}
int generate_quiet_moves(const Board &b, Move *list);

bool is_insufficient_material(const Board &b);
bool has_any_legal_move(const Board &b);

void setup_board(Board &b, const uint64_t *bitboards12, int side, int castle, int ep_sq);
void setup_startpos(Board &b);
bool setup_fen(Board &b, const char *fen);

std::string move_to_uci(Move m);
Move parse_uci_move_cstr(const Board &b, const char *tok, size_t len);
inline Move parse_uci_move(const Board &b, const std::string &tok) {
    return parse_uci_move_cstr(b, tok.c_str(), tok.size());
}

#endif // TULPAR_BOARD_H
