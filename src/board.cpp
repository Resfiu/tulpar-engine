/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "board.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>

static const int CASTLE_MASK[64] = {
    13, 15, 15, 15, 12, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
     7, 15, 15, 15,  3, 15, 15, 11
};

static inline void remove_piece(Board &b, int c, int p, int sq) {
    U64 bit = 1ULL << sq;
    b.pieces[c][p] ^= bit;
    b.occ[c] ^= bit;
    b.piece_on[sq] = NONE;
    b.color_on[sq] = 2;
    U64 z = ZOBRIST_PIECE[c][p][sq];
    b.hash ^= z;
    if (p == PAWN) {
        b.pawn_hash ^= z;
    } else {
        if (p != KING) b.nonpawn_hash[c] ^= z;
        if (p == KNIGHT || p == BISHOP || p == KING) b.minor_hash ^= z;
        if (p == ROOK || p == QUEEN || p == KING) b.major_hash ^= z;
    }
    b.phase -= PHASE_INC[p];
}

static inline void add_piece(Board &b, int c, int p, int sq) {
    U64 bit = 1ULL << sq;
    b.pieces[c][p] |= bit;
    b.occ[c] |= bit;
    b.piece_on[sq] = static_cast<uint8_t>(p);
    b.color_on[sq] = static_cast<uint8_t>(c);
    U64 z = ZOBRIST_PIECE[c][p][sq];
    b.hash ^= z;
    if (p == PAWN) {
        b.pawn_hash ^= z;
    } else {
        if (p != KING) b.nonpawn_hash[c] ^= z;
        if (p == KNIGHT || p == BISHOP || p == KING) b.minor_hash ^= z;
        if (p == ROOK || p == QUEEN || p == KING) b.major_hash ^= z;
    }
    b.phase += PHASE_INC[p];
}

bool has_legal_ep_capture(const Board &b, int ep_cand) {
    if (ep_cand < 0 || ep_cand >= 64) return false;
    int us = b.side;
    int them = us ^ 1;
    U64 ep_pawns = PAWN_ATTACKS[them][ep_cand] & b.pieces[us][PAWN];
    if (!ep_pawns) return false;
    if (b.piece_on[ep_cand] != NONE) return false;
    int cap_sq = (us == WHITE) ? (ep_cand - 8) : (ep_cand + 8);
    if (cap_sq < 0 || cap_sq >= 64) return false;
    if (b.piece_on[cap_sq] != PAWN || b.color_on[cap_sq] != them) return false;

    while (ep_pawns) {
        int from = pop_lsb(ep_pawns);
        Board tmp = b;
        U64 f_bit = 1ULL << from;
        U64 t_bit = 1ULL << ep_cand;
        U64 c_bit = 1ULL << cap_sq;
        tmp.pieces[us][PAWN]   = (tmp.pieces[us][PAWN] ^ f_bit) | t_bit;
        tmp.pieces[them][PAWN] ^= c_bit;
        tmp.all_occ = (tmp.all_occ ^ f_bit ^ c_bit) | t_bit;
        if (!in_check(tmp, us)) return true;
    }
    return false;
}

bool see_ge(const Board &b, Move m, int threshold) {
    int from = move_from(m);
    int to = move_to(m);
    int flags = move_flags(m);
    if (flags == 2 || flags == 3 || flags == 5 || (flags & 8)) return true;

    int victim = b.piece_on[to];
    int gain = (victim < 6 ? SEE_VALUE[victim] : 0) - threshold;
    if (gain < 0) return false;

    int next_p = b.piece_on[from];
    gain -= SEE_VALUE[next_p];
    if (gain >= 0) return true;

    U64 occ = b.all_occ ^ (1ULL << from);
    U64 attackers = attackers_to_sq(b, to, occ) & occ;
    U64 diag_sliders = b.pieces[WHITE][BISHOP] | b.pieces[BLACK][BISHOP] | b.pieces[WHITE][QUEEN] | b.pieces[BLACK][QUEEN];
    U64 orth_sliders = b.pieces[WHITE][ROOK] | b.pieces[BLACK][ROOK] | b.pieces[WHITE][QUEEN] | b.pieces[BLACK][QUEEN];

    int stm = b.side ^ 1;
    while (true) {
        U64 my_att = attackers & b.occ[stm];
        if (!my_att) break;

        int p;
        U64 p_bb = 0;
        for (p = PAWN; p <= KING; ++p) {
            if ((p_bb = (my_att & b.pieces[stm][p]))) break;
        }
        int sq = __builtin_ctzll(p_bb);
        occ ^= (1ULL << sq);

        if (p == PAWN || p == BISHOP || p == QUEEN)
            attackers |= bishop_attacks(to, occ) & diag_sliders & occ;
        if (p == ROOK || p == QUEEN)
            attackers |= rook_attacks(to, occ) & orth_sliders & occ;

        attackers &= occ;
        stm ^= 1;
        gain = -gain - 1 - SEE_VALUE[p];
        if (gain >= 0) {
            if (p == KING && (attackers & b.occ[stm])) stm ^= 1;
            break;
        }
    }
    return (stm != b.side);
}

bool is_pseudo_legal(const Board &b, Move m) {
    if (!m) return false;
    int from = move_from(m);
    int to = move_to(m);
    int flags = move_flags(m);
    if (b.color_on[from] != b.side) return false;
    int p = b.piece_on[from];
    if (p == NONE) return false;

    int side = b.side;
    int opp = side ^ 1;
    if (b.color_on[to] == side) return false;

    bool has_victim = (b.color_on[to] == opp);
    if (flags == 2) {
        if (p != KING || has_victim) return false;
        if (side == WHITE) {
            return from == 4 && to == 6 && (b.castle & 1) && !(b.all_occ & 0x60ULL) &&
                   b.piece_on[7] == ROOK && b.color_on[7] == WHITE &&
                   !is_square_attacked(b, 4, BLACK) && !is_square_attacked(b, 5, BLACK) && !is_square_attacked(b, 6, BLACK);
        } else {
            return from == 60 && to == 62 && (b.castle & 4) && !(b.all_occ & 0x6000000000000000ULL) &&
                   b.piece_on[63] == ROOK && b.color_on[63] == BLACK &&
                   !is_square_attacked(b, 60, WHITE) && !is_square_attacked(b, 61, WHITE) && !is_square_attacked(b, 62, WHITE);
        }
    }
    if (flags == 3) {
        if (p != KING || has_victim) return false;
        if (side == WHITE) {
            return from == 4 && to == 2 && (b.castle & 2) && !(b.all_occ & 0x0EULL) &&
                   b.piece_on[0] == ROOK && b.color_on[0] == WHITE &&
                   !is_square_attacked(b, 4, BLACK) && !is_square_attacked(b, 3, BLACK) && !is_square_attacked(b, 2, BLACK);
        } else {
            return from == 60 && to == 58 && (b.castle & 8) && !(b.all_occ & 0x0E00000000000000ULL) &&
                   b.piece_on[56] == ROOK && b.color_on[56] == BLACK &&
                   !is_square_attacked(b, 60, WHITE) && !is_square_attacked(b, 59, WHITE) && !is_square_attacked(b, 58, WHITE);
        }
    }
    if (flags == 5) {
        return p == PAWN && to == b.ep_sq && !has_victim && (PAWN_ATTACKS[side][from] & (1ULL << to));
    }
    if ((flags & 4) != 0 && !has_victim) return false;
    if ((flags & 4) == 0 && has_victim) return false;

    if (p == PAWN) {
        int r = from >> 3;
        bool is_promo_rank = (side == WHITE) ? (r == 6) : (r == 1);
        if (is_promo_rank != ((flags & 8) != 0)) return false;
        if (flags == 1) {
            int mid = (from + to) >> 1;
            int exp_r = (side == WHITE) ? 1 : 6;
            int exp_to = (side == WHITE) ? (from + 16) : (from - 16);
            return r == exp_r && to == exp_to && !has_victim && b.piece_on[mid] == NONE;
        }
        if (flags & 4) {
            return (PAWN_ATTACKS[side][from] & (1ULL << to)) != 0;
        } else {
            int exp_to = (side == WHITE) ? (from + 8) : (from - 8);
            return to == exp_to;
        }
    }
    if (flags != 0 && flags != 4) return false;

    U64 to_bit = 1ULL << to;
    switch (p) {
        case KNIGHT: return (KNIGHT_ATTACKS[from] & to_bit) != 0;
        case KING:   return (KING_ATTACKS[from] & to_bit) != 0;
        case BISHOP: return (bishop_attacks(from, b.all_occ) & to_bit) != 0;
        case ROOK:   return (rook_attacks(from, b.all_occ) & to_bit) != 0;
        case QUEEN:  return (queen_attacks(from, b.all_occ) & to_bit) != 0;
        default: return false;
    }
}

void make_move_unchecked(Board &b, Move m) {
    int side = b.side;
    int opp = side ^ 1;
    int from = move_from(m);
    int to = move_to(m);
    int flags = move_flags(m);
    int p = b.piece_on[from];

    b.hash ^= ZOBRIST_EP[b.ep_sq];
    b.hash ^= ZOBRIST_CASTLE[b.castle];

    remove_piece(b, side, p, from);

    if (flags & 4) {
        if (flags == 5) {
            int cap_sq = (side == WHITE) ? (to - 8) : (to + 8);
            remove_piece(b, opp, PAWN, cap_sq);
        } else {
            int cap_p = b.piece_on[to];
            remove_piece(b, opp, cap_p, to);
        }
    }

    if (flags & 8) {
        int promo_p = move_promo_piece(m);
        add_piece(b, side, promo_p, to);
    } else {
        add_piece(b, side, p, to);
    }

    if (flags == 2) {
        if (side == WHITE) { remove_piece(b, WHITE, ROOK, 7); add_piece(b, WHITE, ROOK, 5); }
        else { remove_piece(b, BLACK, ROOK, 63); add_piece(b, BLACK, ROOK, 61); }
    } else if (flags == 3) {
        if (side == WHITE) { remove_piece(b, WHITE, ROOK, 0); add_piece(b, WHITE, ROOK, 3); }
        else { remove_piece(b, BLACK, ROOK, 56); add_piece(b, BLACK, ROOK, 59); }
    }

    b.castle &= CASTLE_MASK[from] & CASTLE_MASK[to];
    if (p == PAWN || (flags & 4) != 0) b.halfmove = 0;
    else if (b.halfmove < 250) b.halfmove++;

    b.side = opp;
    b.all_occ = b.occ[WHITE] | b.occ[BLACK];

    int ep_cand = (flags == 1) ? ((from + to) >> 1) : 64;
    b.ep_sq = (ep_cand < 64 && has_legal_ep_capture(b, ep_cand)) ? ep_cand : 64;

    b.hash ^= ZOBRIST_EP[b.ep_sq];
    b.hash ^= ZOBRIST_CASTLE[b.castle];
    b.hash ^= ZOBRIST_SIDE;
}

void make_null_move(Board &b) {
    b.hash ^= ZOBRIST_EP[b.ep_sq];
    b.ep_sq = 64;
    b.hash ^= ZOBRIST_EP[64];
    b.hash ^= ZOBRIST_SIDE;
    b.side ^= 1;
}

template<bool CapturesOnly>
int generate_pseudo_moves_tpl(const Board &b, Move *list) {
    int count = 0;
    int side = b.side;
    int opp = side ^ 1;
    U64 opp_occ = b.occ[opp];
    U64 all = b.all_occ;
    U64 empty = ~all;

    U64 pawns = b.pieces[side][PAWN];
    if (side == WHITE) {
        U64 promo_p = pawns & 0x00FF000000000000ULL;
        U64 norm_p  = pawns & ~0x00FF000000000000ULL;
        U64 cap_l = ((norm_p & ~FILE_MASK[0]) << 7) & opp_occ;
        U64 cap_r = ((norm_p & ~FILE_MASK[7]) << 9) & opp_occ;
        while (cap_l) { int to = pop_lsb(cap_l); list[count++] = make_move_code(to - 7, to, 4); }
        while (cap_r) { int to = pop_lsb(cap_r); list[count++] = make_move_code(to - 9, to, 4); }
        if (promo_p) {
            U64 pc_l = ((promo_p & ~FILE_MASK[0]) << 7) & opp_occ;
            U64 pc_r = ((promo_p & ~FILE_MASK[7]) << 9) & opp_occ;
            while (pc_l) {
                int to = pop_lsb(pc_l); int from = to - 7;
                list[count++] = make_move_code(from, to, 15);
                list[count++] = make_move_code(from, to, 12);
                list[count++] = make_move_code(from, to, 14);
                list[count++] = make_move_code(from, to, 13);
            }
            while (pc_r) {
                int to = pop_lsb(pc_r); int from = to - 9;
                list[count++] = make_move_code(from, to, 15);
                list[count++] = make_move_code(from, to, 12);
                list[count++] = make_move_code(from, to, 14);
                list[count++] = make_move_code(from, to, 13);
            }
            U64 pp = (promo_p << 8) & empty;
            while (pp) {
                int to = pop_lsb(pp); int from = to - 8;
                list[count++] = make_move_code(from, to, 11);
                if (!CapturesOnly) {
                    list[count++] = make_move_code(from, to, 8);
                    list[count++] = make_move_code(from, to, 10);
                    list[count++] = make_move_code(from, to, 9);
                }
            }
        }
        if (b.ep_sq < 64) {
            U64 ep_p = PAWN_ATTACKS[BLACK][b.ep_sq] & pawns;
            while (ep_p) { list[count++] = make_move_code(pop_lsb(ep_p), b.ep_sq, 5); }
        }
        if (!CapturesOnly) {
            U64 sp = (norm_p << 8) & empty;
            U64 dp = ((sp & 0x0000000000FF0000ULL) << 8) & empty;
            while (sp) { int to = pop_lsb(sp); list[count++] = make_move_code(to - 8, to, 0); }
            while (dp) { int to = pop_lsb(dp); list[count++] = make_move_code(to - 16, to, 1); }
        }
    } else {
        U64 promo_p = pawns & 0x000000000000FF00ULL;
        U64 norm_p  = pawns & ~0x000000000000FF00ULL;
        U64 cap_l = ((norm_p & ~FILE_MASK[7]) >> 7) & opp_occ;
        U64 cap_r = ((norm_p & ~FILE_MASK[0]) >> 9) & opp_occ;
        while (cap_l) { int to = pop_lsb(cap_l); list[count++] = make_move_code(to + 7, to, 4); }
        while (cap_r) { int to = pop_lsb(cap_r); list[count++] = make_move_code(to + 9, to, 4); }
        if (promo_p) {
            U64 pc_l = ((promo_p & ~FILE_MASK[7]) >> 7) & opp_occ;
            U64 pc_r = ((promo_p & ~FILE_MASK[0]) >> 9) & opp_occ;
            while (pc_l) {
                int to = pop_lsb(pc_l); int from = to + 7;
                list[count++] = make_move_code(from, to, 15);
                list[count++] = make_move_code(from, to, 12);
                list[count++] = make_move_code(from, to, 14);
                list[count++] = make_move_code(from, to, 13);
            }
            while (pc_r) {
                int to = pop_lsb(pc_r); int from = to + 9;
                list[count++] = make_move_code(from, to, 15);
                list[count++] = make_move_code(from, to, 12);
                list[count++] = make_move_code(from, to, 14);
                list[count++] = make_move_code(from, to, 13);
            }
            U64 pp = (promo_p >> 8) & empty;
            while (pp) {
                int to = pop_lsb(pp); int from = to + 8;
                list[count++] = make_move_code(from, to, 11);
                if (!CapturesOnly) {
                    list[count++] = make_move_code(from, to, 8);
                    list[count++] = make_move_code(from, to, 10);
                    list[count++] = make_move_code(from, to, 9);
                }
            }
        }
        if (b.ep_sq < 64) {
            U64 ep_p = PAWN_ATTACKS[WHITE][b.ep_sq] & pawns;
            while (ep_p) { list[count++] = make_move_code(pop_lsb(ep_p), b.ep_sq, 5); }
        }
        if (!CapturesOnly) {
            U64 sp = (norm_p >> 8) & empty;
            U64 dp = ((sp & 0x0000FF0000000000ULL) >> 8) & empty;
            while (sp) { int to = pop_lsb(sp); list[count++] = make_move_code(to + 8, to, 0); }
            while (dp) { int to = pop_lsb(dp); list[count++] = make_move_code(to + 16, to, 1); }
        }
    }

    U64 knights = b.pieces[side][KNIGHT];
    while (knights) {
        int from = pop_lsb(knights);
        U64 att = KNIGHT_ATTACKS[from];
        U64 caps = att & opp_occ;
        while (caps) { int to = pop_lsb(caps); list[count++] = make_move_code(from, to, 4); }
        if (!CapturesOnly) {
            U64 quiets = att & empty;
            while (quiets) { int to = pop_lsb(quiets); list[count++] = make_move_code(from, to, 0); }
        }
    }

    U64 bishops = b.pieces[side][BISHOP];
    while (bishops) {
        int from = pop_lsb(bishops);
        U64 att = bishop_attacks(from, all);
        U64 caps = att & opp_occ;
        while (caps) { int to = pop_lsb(caps); list[count++] = make_move_code(from, to, 4); }
        if (!CapturesOnly) {
            U64 quiets = att & empty;
            while (quiets) { int to = pop_lsb(quiets); list[count++] = make_move_code(from, to, 0); }
        }
    }

    U64 rooks = b.pieces[side][ROOK];
    while (rooks) {
        int from = pop_lsb(rooks);
        U64 att = rook_attacks(from, all);
        U64 caps = att & opp_occ;
        while (caps) { int to = pop_lsb(caps); list[count++] = make_move_code(from, to, 4); }
        if (!CapturesOnly) {
            U64 quiets = att & empty;
            while (quiets) { int to = pop_lsb(quiets); list[count++] = make_move_code(from, to, 0); }
        }
    }

    U64 queens = b.pieces[side][QUEEN];
    while (queens) {
        int from = pop_lsb(queens);
        U64 att = queen_attacks(from, all);
        U64 caps = att & opp_occ;
        while (caps) { int to = pop_lsb(caps); list[count++] = make_move_code(from, to, 4); }
        if (!CapturesOnly) {
            U64 quiets = att & empty;
            while (quiets) { int to = pop_lsb(quiets); list[count++] = make_move_code(from, to, 0); }
        }
    }

    U64 king = b.pieces[side][KING];
    if (king) {
        int from = __builtin_ctzll(king);
        U64 att = KING_ATTACKS[from];
        U64 caps = att & opp_occ;
        while (caps) { int to = pop_lsb(caps); list[count++] = make_move_code(from, to, 4); }
        if (!CapturesOnly) {
            U64 quiets = att & empty;
            while (quiets) { int to = pop_lsb(quiets); list[count++] = make_move_code(from, to, 0); }

            if (side == WHITE && from == 4) {
                if ((b.castle & 1) && !(all & 0x60ULL)) {
                    if (!is_square_attacked(b, 4, BLACK) && !is_square_attacked(b, 5, BLACK) && !is_square_attacked(b, 6, BLACK))
                        list[count++] = make_move_code(4, 6, 2);
                }
                if ((b.castle & 2) && !(all & 0x0EULL)) {
                    if (!is_square_attacked(b, 4, BLACK) && !is_square_attacked(b, 3, BLACK) && !is_square_attacked(b, 2, BLACK))
                        list[count++] = make_move_code(4, 2, 3);
                }
            } else if (side == BLACK && from == 60) {
                if ((b.castle & 4) && !(all & 0x6000000000000000ULL)) {
                    if (!is_square_attacked(b, 60, WHITE) && !is_square_attacked(b, 61, WHITE) && !is_square_attacked(b, 62, WHITE))
                        list[count++] = make_move_code(60, 62, 2);
                }
                if ((b.castle & 8) && !(all & 0x0E00000000000000ULL)) {
                    if (!is_square_attacked(b, 60, WHITE) && !is_square_attacked(b, 59, WHITE) && !is_square_attacked(b, 58, WHITE))
                        list[count++] = make_move_code(60, 58, 3);
                }
            }
        }
    }
    return count;
}

template int generate_pseudo_moves_tpl<true>(const Board &b, Move *list);
template int generate_pseudo_moves_tpl<false>(const Board &b, Move *list);

int generate_quiet_moves(const Board &b, Move *list) {
    int count = 0;
    int side = b.side;
    U64 all = b.all_occ;
    U64 empty = ~all;
    U64 pawns = b.pieces[side][PAWN];

    if (side == WHITE) {
        U64 promo_pawns = pawns & 0x00FF000000000000ULL;
        U64 non_promo = pawns & ~0x00FF000000000000ULL;
        U64 single_push = (non_promo << 8) & empty;
        U64 double_push = ((single_push & 0x0000000000FF0000ULL) << 8) & empty;
        while (single_push) { int to = pop_lsb(single_push); list[count++] = make_move_code(to - 8, to, 0); }
        while (double_push) { int to = pop_lsb(double_push); list[count++] = make_move_code(to - 16, to, 1); }
        U64 up = (promo_pawns << 8) & empty;
        while (up) {
            int to = pop_lsb(up);
            int from = to - 8;
            list[count++] = make_move_code(from, to, 8);
            list[count++] = make_move_code(from, to, 10);
            list[count++] = make_move_code(from, to, 9);
        }
    } else {
        U64 promo_pawns = pawns & 0x000000000000FF00ULL;
        U64 non_promo = pawns & ~0x000000000000FF00ULL;
        U64 single_push = (non_promo >> 8) & empty;
        U64 double_push = ((single_push & 0x0000FF0000000000ULL) >> 8) & empty;
        while (single_push) { int to = pop_lsb(single_push); list[count++] = make_move_code(to + 8, to, 0); }
        while (double_push) { int to = pop_lsb(double_push); list[count++] = make_move_code(to + 16, to, 1); }
        U64 up = (promo_pawns >> 8) & empty;
        while (up) {
            int to = pop_lsb(up);
            int from = to + 8;
            list[count++] = make_move_code(from, to, 8);
            list[count++] = make_move_code(from, to, 10);
            list[count++] = make_move_code(from, to, 9);
        }
    }

    U64 knights = b.pieces[side][KNIGHT];
    while (knights) {
        int from = pop_lsb(knights);
        U64 quiets = KNIGHT_ATTACKS[from] & empty;
        while (quiets) { int to = pop_lsb(quiets); list[count++] = make_move_code(from, to, 0); }
    }
    U64 bishops = b.pieces[side][BISHOP];
    while (bishops) {
        int from = pop_lsb(bishops);
        U64 quiets = bishop_attacks(from, all) & empty;
        while (quiets) { int to = pop_lsb(quiets); list[count++] = make_move_code(from, to, 0); }
    }
    U64 rooks = b.pieces[side][ROOK];
    while (rooks) {
        int from = pop_lsb(rooks);
        U64 quiets = rook_attacks(from, all) & empty;
        while (quiets) { int to = pop_lsb(quiets); list[count++] = make_move_code(from, to, 0); }
    }
    U64 queens = b.pieces[side][QUEEN];
    while (queens) {
        int from = pop_lsb(queens);
        U64 quiets = queen_attacks(from, all) & empty;
        while (quiets) { int to = pop_lsb(quiets); list[count++] = make_move_code(from, to, 0); }
    }
    U64 king = b.pieces[side][KING];
    if (king) {
        int from = __builtin_ctzll(king);
        U64 quiets = KING_ATTACKS[from] & empty;
        while (quiets) { int to = pop_lsb(quiets); list[count++] = make_move_code(from, to, 0); }
        if (side == WHITE && from == 4) {
            if ((b.castle & 1) && !(all & 0x60ULL)) {
                if (!is_square_attacked(b, 4, BLACK) && !is_square_attacked(b, 5, BLACK) && !is_square_attacked(b, 6, BLACK))
                    list[count++] = make_move_code(4, 6, 2);
            }
            if ((b.castle & 2) && !(all & 0x0EULL)) {
                if (!is_square_attacked(b, 4, BLACK) && !is_square_attacked(b, 3, BLACK) && !is_square_attacked(b, 2, BLACK))
                    list[count++] = make_move_code(4, 2, 3);
            }
        } else if (side == BLACK && from == 60) {
            if ((b.castle & 4) && !(all & 0x6000000000000000ULL)) {
                if (!is_square_attacked(b, 60, WHITE) && !is_square_attacked(b, 61, WHITE) && !is_square_attacked(b, 62, WHITE))
                    list[count++] = make_move_code(60, 62, 2);
            }
            if ((b.castle & 8) && !(all & 0x0E00000000000000ULL)) {
                if (!is_square_attacked(b, 60, WHITE) && !is_square_attacked(b, 59, WHITE) && !is_square_attacked(b, 58, WHITE))
                    list[count++] = make_move_code(60, 58, 3);
            }
        }
    }
    return count;
}

bool is_insufficient_material(const Board &b) {
    if (b.pieces[WHITE][PAWN] | b.pieces[BLACK][PAWN] |
        b.pieces[WHITE][ROOK] | b.pieces[BLACK][ROOK] |
        b.pieces[WHITE][QUEEN] | b.pieces[BLACK][QUEEN]) return false;
    int wn = bit_count(b.pieces[WHITE][KNIGHT]);
    int wb = bit_count(b.pieces[WHITE][BISHOP]);
    int bn = bit_count(b.pieces[BLACK][KNIGHT]);
    int bb = bit_count(b.pieces[BLACK][BISHOP]);
    if (wn + wb <= 1 && bn + bb <= 1) {
        if (wn + wb == 0 && bn + bb == 0) return true;
        if ((wn + wb == 1 && bn + bb == 0) || (wn + wb == 0 && bn + bb == 1)) return true;
    }
    return false;
}

bool has_any_legal_move(const Board &b) {
    Move mv[256];
    int n = generate_pseudo_moves(b, mv, false);
    for (int i = 0; i < n; ++i) {
        Board nb = b;
        if (make_move(nb, mv[i])) return true;
    }
    return false;
}

void setup_board(Board &b, const uint64_t *bitboards12, int side, int castle, int ep_sq) {
    init_tables();
    std::memset(&b, 0, sizeof(Board));
    for (int s = 0; s < 64; ++s) { b.piece_on[s] = NONE; b.color_on[s] = 2; }
    for (int c = 0; c < 2; ++c) {
        for (int p = 0; p < 6; ++p) {
            U64 bb = bitboards12[c * 6 + p];
            while (bb) add_piece(b, c, p, pop_lsb(bb));
        }
    }
    b.side = side;
    b.castle = castle & 15;
    b.all_occ = b.occ[WHITE] | b.occ[BLACK];
    int cand_ep = (ep_sq >= 0 && ep_sq < 64) ? ep_sq : 64;
    b.ep_sq = (cand_ep < 64 && has_legal_ep_capture(b, cand_ep)) ? cand_ep : 64;
    b.hash ^= ZOBRIST_CASTLE[b.castle];
    b.hash ^= ZOBRIST_EP[b.ep_sq];
    if (side == BLACK) b.hash ^= ZOBRIST_SIDE;
}

void setup_startpos(Board &b) {
    static const uint64_t start_bb[12] = {
        0x000000000000FF00ULL, 0x0000000000000042ULL, 0x0000000000000024ULL,
        0x0000000000000081ULL, 0x0000000000000008ULL, 0x0000000000000010ULL,
        0x00FF000000000000ULL, 0x4200000000000000ULL, 0x2400000000000000ULL,
        0x8100000000000000ULL, 0x0800000000000000ULL, 0x1000000000000000ULL
    };
    setup_board(b, start_bb, WHITE, 15, 64);
}

bool setup_fen(Board &b, const char *fen) {
    if (!fen) return false;
    uint64_t bb12[12] = {};
    int rank = 7, file = 0;
    const char *p = fen;
    while (*p && *p != ' ') {
        char c = *p++;
        if (c == '/') { rank--; file = 0; continue; }
        if (c >= '1' && c <= '8') { file += (c - '0'); continue; }
        int side = WHITE, pt = -1;
        switch (c) {
            case 'P': side = WHITE; pt = PAWN;   break;
            case 'N': side = WHITE; pt = KNIGHT; break;
            case 'B': side = WHITE; pt = BISHOP; break;
            case 'R': side = WHITE; pt = ROOK;   break;
            case 'Q': side = WHITE; pt = QUEEN;  break;
            case 'K': side = WHITE; pt = KING;   break;
            case 'p': side = BLACK; pt = PAWN;   break;
            case 'n': side = BLACK; pt = KNIGHT; break;
            case 'b': side = BLACK; pt = BISHOP; break;
            case 'r': side = BLACK; pt = ROOK;   break;
            case 'q': side = BLACK; pt = QUEEN;  break;
            case 'k': side = BLACK; pt = KING;   break;
            default: break;
        }
        if (pt >= 0 && rank >= 0 && rank < 8 && file >= 0 && file < 8) {
            bb12[side * 6 + pt] |= (1ULL << (rank * 8 + file));
            file++;
        }
    }
    while (*p == ' ') p++;
    int stm = (*p == 'b') ? BLACK : WHITE;
    while (*p && *p != ' ') p++;
    while (*p == ' ') p++;
    int castle = 0;
    while (*p && *p != ' ') {
        if (*p == 'K') castle |= 1;
        else if (*p == 'Q') castle |= 2;
        else if (*p == 'k') castle |= 4;
        else if (*p == 'q') castle |= 8;
        p++;
    }
    while (*p == ' ') p++;
    int ep = 64;
    if (*p >= 'a' && *p <= 'h' && p[1] >= '1' && p[1] <= '8') {
        ep = (p[1] - '1') * 8 + (p[0] - 'a');
    }
    while (*p && *p != ' ') p++;
    while (*p == ' ') p++;
    int hm = 0;
    if (*p >= '0' && *p <= '9') hm = std::max(0, std::min(250, std::atoi(p)));
    setup_board(b, bb12, stm, castle, ep);
    b.halfmove = static_cast<uint8_t>(hm);
    return true;
}

std::string move_to_uci(Move m) {
    if (!m) return "0000";
    int f = move_from(m), t = move_to(m);
    std::string s;
    s.push_back(static_cast<char>('a' + (f & 7)));
    s.push_back(static_cast<char>('1' + (f >> 3)));
    s.push_back(static_cast<char>('a' + (t & 7)));
    s.push_back(static_cast<char>('1' + (t >> 3)));
    if (move_is_promo(m)) {
        int pr = move_promo_piece(m);
        static const char PC[6] = { 'p', 'n', 'b', 'r', 'q', 'k' };
        if (pr >= KNIGHT && pr <= QUEEN) s.push_back(PC[pr]);
    }
    return s;
}

Move parse_uci_move_cstr(const Board &b, const char *tok, size_t len) {
    if (!tok || len < 4) return 0;
    int ff = tok[0] - 'a', fr = tok[1] - '1';
    int tf = tok[2] - 'a', tr = tok[3] - '1';
    if (ff < 0 || ff > 7 || fr < 0 || fr > 7 || tf < 0 || tf > 7 || tr < 0 || tr > 7) return 0;
    int from = fr * 8 + ff;
    int to = tr * 8 + tf;
    int want_promo = 0;
    if (len >= 5) {
        char pc = static_cast<char>(std::tolower(static_cast<unsigned char>(tok[4])));
        if (pc == 'q') want_promo = QUEEN;
        else if (pc == 'r') want_promo = ROOK;
        else if (pc == 'b') want_promo = BISHOP;
        else if (pc == 'n') want_promo = KNIGHT;
    }
    Move pseudo[256];
    int pcnt = generate_pseudo_moves(b, pseudo, false);
    for (int i = 0; i < pcnt; ++i) {
        Move m = pseudo[i];
        if (move_from(m) == from && move_to(m) == to) {
            if (want_promo > 0) {
                if (move_is_promo(m) && move_promo_piece(m) == want_promo) {
                    Board nb = b;
                    if (make_move(nb, m)) return m;
                }
            } else if (!move_is_promo(m)) {
                Board nb = b;
                if (make_move(nb, m)) return m;
            }
        }
    }
    return 0;
}
