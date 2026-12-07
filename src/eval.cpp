/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "eval.h"
#include "search.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

OpponentTracker OPPONENT_TRACKER;

void OpponentTracker::reset() {
    has_prev_search = false;
    last_our_move = 0;
    expected_opp_move = 0;
    expected_pre_opp_hash = 0ULL;
    prev_eval_cp = 0;
    tracked_side = WHITE;
    pv_match_ema = 0.50;
    depth_shock_ema = 0.00;
    threat_index = 41.0;
    adaptive_mode = MODE_STANDARD;
    pv_observed_turn = false;
    shock_observed_turn = false;
    observations = 0;
    last_pv_matched = -1;
    last_eval_drop_cp = 0;
    last_shock_hit = 0;
    shock_streak = 0;
}

int OpponentTracker::effective_mode() const {
    if (opt_survival_mode) return MODE_SURVIVAL;
    if (opt_predator_mode) return MODE_PREDATOR;
    if (opt_adaptive_mode) return adaptive_mode;
    return MODE_STANDARD;
}

int OpponentTracker::active_contempt_cp() const {
    int m = effective_mode();
    if (m == MODE_PREDATOR) return 30;
    if (m == MODE_SURVIVAL) return -20;
    return 0;
}

void OpponentTracker::recompute_threat_and_mode() {
    double raw = 82.0 * pv_match_ema + 45.0 * depth_shock_ema;
    threat_index = std::max(0.0, std::min(100.0, raw));
    if (threat_index >= 72.0) {
        adaptive_mode = MODE_SURVIVAL;
    } else if (threat_index <= 33.0) {
        adaptive_mode = MODE_PREDATOR;
    } else {
        if (adaptive_mode == MODE_SURVIVAL && threat_index <= 65.0) {
            adaptive_mode = MODE_STANDARD;
        } else if (adaptive_mode == MODE_PREDATOR && threat_index >= 39.0) {
            adaptive_mode = MODE_STANDARD;
        }
    }
}

int OpponentTracker::observe_opponent(U64 pre_opp_hash, int opp_from, int opp_to, int opp_promo, int current_eval_cp, bool has_eval) {
    if (!has_prev_search) return effective_mode();
    if (pre_opp_hash != 0ULL && expected_pre_opp_hash != 0ULL && pre_opp_hash != expected_pre_opp_hash) {
        return effective_mode();
    }

    bool valid_eval = has_eval && std::abs(prev_eval_cp) < 29000 && std::abs(current_eval_cp) < 29000;
    bool non_trivial_eval = valid_eval && !(prev_eval_cp == 0 && current_eval_cp == 0);
    int drop = valid_eval ? (prev_eval_cp - current_eval_cp) : 0;

    bool changed = false;
    const double alpha_pv = 0.28;
    if (!pv_observed_turn && opp_from >= 0 && opp_to >= 0 && expected_opp_move != 0) {
        int exp_from = move_from(expected_opp_move);
        int exp_to = move_to(expected_opp_move);
        int exp_promo = move_is_promo(expected_opp_move) ? move_promo_piece(expected_opp_move) : 0;
        bool matched = (opp_from == exp_from && opp_to == exp_to && opp_promo == exp_promo);
        double pv_sig = 0.0;
        if (matched) {
            pv_sig = 1.0;
            last_pv_matched = 1;
        } else if (non_trivial_eval && drop >= -5) {
            pv_sig = 0.75;
            last_pv_matched = 1;
        } else {
            pv_sig = 0.0;
            last_pv_matched = 0;
        }
        pv_match_ema = (1.0 - alpha_pv) * pv_match_ema + alpha_pv * pv_sig;
        pv_observed_turn = true;
        observations++;
        changed = true;
    } else if (pv_observed_turn && !shock_observed_turn && last_pv_matched == 0 && non_trivial_eval && drop >= -5) {
        pv_match_ema = std::min(1.0, pv_match_ema + alpha_pv * 0.75);
        last_pv_matched = 1;
        changed = true;
    }

    if (has_eval && !shock_observed_turn) {
        if (valid_eval) {
            last_eval_drop_cp = drop;
            double shock_sig = 0.0;
            double alpha_sh = 0.30;
            if (drop >= 30) {
                shock_streak++;
                double streak_bonus = (shock_streak >= 2) ? 0.08 : 0.0;
                shock_sig = std::min(1.0, 0.70 + static_cast<double>(drop - 30) / 140.0 + streak_bonus);
                if (shock_streak >= 2) alpha_sh = 0.34;
                last_shock_hit = 1;
            } else if (non_trivial_eval && drop >= 10) {
                shock_streak++;
                shock_sig = std::min(0.75, 0.28 + static_cast<double>(drop - 10) / 45.0 + (shock_streak >= 2 ? 0.14 : 0.0));
                if (shock_streak >= 2) alpha_sh = 0.32;
                last_shock_hit = (shock_streak >= 2) ? 1 : 0;
            } else {
                shock_streak = 0;
                last_shock_hit = 0;
                if (drop <= -45) alpha_sh = 0.36;
            }
            depth_shock_ema = (1.0 - alpha_sh) * depth_shock_ema + alpha_sh * shock_sig;
            changed = true;
        }
        shock_observed_turn = true;
    }

    if (changed) recompute_threat_and_mode();
    return effective_mode();
}

void OpponentTracker::refine_post_search_eval(int post_search_neutral_cp) {
    if (!has_prev_search || !shock_observed_turn) return;
    if (std::abs(prev_eval_cp) >= 29000 || std::abs(post_search_neutral_cp) >= 29000) return;
    if (prev_eval_cp == 0 && post_search_neutral_cp == 0) return;
    int full_drop = prev_eval_cp - post_search_neutral_cp;
    if (full_drop <= last_eval_drop_cp + 8) return;

    bool changed = false;
    if (last_pv_matched == 0 && full_drop >= -5) {
        pv_match_ema = std::min(1.0, pv_match_ema + 0.28 * 0.75);
        last_pv_matched = 1;
        changed = true;
    }
    if (full_drop >= 12) {
        if (last_eval_drop_cp < 10) shock_streak++;
        last_eval_drop_cp = full_drop;
        double extra_shock = std::min(0.35, static_cast<double>(full_drop - 10) / 130.0 + (shock_streak >= 2 ? 0.08 : 0.0));
        depth_shock_ema = std::min(1.0, depth_shock_ema + extra_shock);
        if (full_drop >= 30 || shock_streak >= 2) last_shock_hit = 1;
        changed = true;
    }
    if (changed) recompute_threat_and_mode();
}

void OpponentTracker::commit_our_search(U64 post_our_move_hash, int our_side, Move our_best_move, Move expected_reply_pv1, int neutral_eval_cp) {
    has_prev_search = true;
    tracked_side = our_side;
    last_our_move = our_best_move;
    expected_opp_move = expected_reply_pv1;
    expected_pre_opp_hash = post_our_move_hash;
    prev_eval_cp = neutral_eval_cp;
    pv_observed_turn = false;
    shock_observed_turn = false;
}

int OpponentTracker::format_telemetry(char *buf, int buf_size) const {
    if (!buf || buf_size <= 0) return 0;
    int m = effective_mode();
    int n = std::snprintf(
        buf, static_cast<size_t>(buf_size),
        "tulpar_mode=%s threat=%.1f pv_match=%.2f shock=%.2f contempt=%d",
        mode_to_name(m), threat_index, pv_match_ema, depth_shock_ema, active_contempt_cp()
    );
    return (n > 0) ? n : 0;
}

int evaluate_hce(SearchWorker &w, const Board &b) {
    if (b.phase == 0 && (b.pieces[WHITE][PAWN] | b.pieces[BLACK][PAWN]) != 0ULL) {
        int wp_cnt = bit_count(b.pieces[WHITE][PAWN]);
        int bp_cnt = bit_count(b.pieces[BLACK][PAWN]);
        if (wp_cnt + bp_cnt == 1 && b.pieces[WHITE][KING] && b.pieces[BLACK][KING]) {
            int wk = __builtin_ctzll(b.pieces[WHITE][KING]);
            int bk = __builtin_ctzll(b.pieces[BLACK][KING]);
            if (wp_cnt == 1) {
                int wp = __builtin_ctzll(b.pieces[WHITE][PAWN]);
                bool win = probe_kpk_win(wk, wp, bk, b.side, WHITE);
                int sc = win ? (1550 + (wp >> 3) * 30) : 0;
                return (b.side == WHITE) ? sc : -sc;
            } else {
                int bp = __builtin_ctzll(b.pieces[BLACK][PAWN]);
                bool win = probe_kpk_win(wk, bp, bk, b.side, BLACK);
                int sc = win ? -(1550 + (7 - (bp >> 3)) * 30) : 0;
                return (b.side == WHITE) ? sc : -sc;
            }
        }
    }

    EvalHashEntry &ee = w.eval_tt[b.hash & EVAL_TT_MASK];
    if (ee.key == b.hash) return static_cast<int>(ee.score);

    int mg_w = 0, mg_b = 0, eg_w = 0, eg_b = 0;
    for (int pt = 0; pt < 6; ++pt) {
        U64 wbb = b.pieces[WHITE][pt];
        while (wbb) { int sq = pop_lsb(wbb); mg_w += MG_PST[WHITE][pt][sq]; eg_w += EG_PST[WHITE][pt][sq]; }
        U64 bbb = b.pieces[BLACK][pt];
        while (bbb) { int sq = pop_lsb(bbb); mg_b += MG_PST[BLACK][pt][sq]; eg_b += EG_PST[BLACK][pt][sq]; }
    }

    if (bit_count(b.pieces[WHITE][BISHOP]) >= 2) { mg_w += 34; eg_w += 52; }
    if (bit_count(b.pieces[BLACK][BISHOP]) >= 2) { mg_b += 34; eg_b += 52; }

    U64 wp = b.pieces[WHITE][PAWN];
    U64 bp = b.pieces[BLACK][PAWN];
    U64 all = b.all_occ;

    int wk_sq = b.pieces[WHITE][KING] ? __builtin_ctzll(b.pieces[WHITE][KING]) : 4;
    int bk_sq = b.pieces[BLACK][KING] ? __builtin_ctzll(b.pieces[BLACK][KING]) : 60;

    if (!w.pawn_tt) w.pawn_tt = new PawnHashEntry[PAWN_TT_SIZE]();
    PawnHashEntry &pe = w.pawn_tt[b.pawn_hash & PAWN_TT_MASK];
    U64 w_pawn_att, b_pawn_att;
    if (pe.valid && pe.wp == wp && pe.bp == bp) {
        w_pawn_att = pe.w_att;
        b_pawn_att = pe.b_att;
        mg_w += pe.mg_diff;
        eg_w += pe.eg_diff;
    } else {
        w_pawn_att = all_pawn_attacks(wp, WHITE);
        b_pawn_att = all_pawn_attacks(bp, BLACK);
        int p_mg = 0, p_eg = 0;

        int w_def_pawns = bit_count(wp & w_pawn_att);
        int b_def_pawns = bit_count(bp & b_pawn_att);
        p_mg += (w_def_pawns - b_def_pawns) * 8;
        p_eg += (w_def_pawns - b_def_pawns) * 6;

        U64 w_pawns = wp;
        while (w_pawns) {
            int sq = pop_lsb(w_pawns);
            int r = sq >> 3;
            int f = sq & 7;
            if (!(PASSED_PAWN_MASK[WHITE][sq] & bp)) {
                int bonus_mg = PASSED_BONUS_MG[r];
                int bonus_eg = PASSED_BONUS_EG[r];
                if ((1ULL << sq) & w_pawn_att) { bonus_mg += 14; bonus_eg += 24; }
                p_mg += bonus_mg;
                p_eg += bonus_eg;
            }
            if (!(ADJ_FILE_MASK[f] & wp)) { p_mg -= 10; p_eg -= 14; }
            if (wp & (1ULL << (sq + 8))) { p_mg -= 11; p_eg -= 15; }
        }
        U64 b_pawns = bp;
        while (b_pawns) {
            int sq = pop_lsb(b_pawns);
            int r = 7 - (sq >> 3);
            int f = sq & 7;
            if (!(PASSED_PAWN_MASK[BLACK][sq] & wp)) {
                int bonus_mg = PASSED_BONUS_MG[r];
                int bonus_eg = PASSED_BONUS_EG[r];
                if ((1ULL << sq) & b_pawn_att) { bonus_mg += 14; bonus_eg += 24; }
                p_mg -= bonus_mg;
                p_eg -= bonus_eg;
            }
            if (!(ADJ_FILE_MASK[f] & bp)) { p_mg += 10; p_eg += 14; }
            if (sq >= 8 && (bp & (1ULL << (sq - 8)))) { p_mg += 11; p_eg += 15; }
        }

        pe.wp = wp;
        pe.bp = bp;
        pe.w_att = w_pawn_att;
        pe.b_att = b_pawn_att;
        pe.mg_diff = static_cast<int16_t>(p_mg);
        pe.eg_diff = static_cast<int16_t>(p_eg);
        pe.valid = true;
        mg_w += p_mg;
        eg_w += p_eg;
    }

    U64 b_non_pawns = b.occ[BLACK] ^ bp ^ b.pieces[BLACK][KING];
    U64 w_non_pawns = b.occ[WHITE] ^ wp ^ b.pieces[WHITE][KING];
    int w_pawn_threats = bit_count(w_pawn_att & b_non_pawns);
    int b_pawn_threats = bit_count(b_pawn_att & w_non_pawns);
    mg_w += w_pawn_threats * 32; eg_w += w_pawn_threats * 24;
    mg_b += b_pawn_threats * 32; eg_b += b_pawn_threats * 24;

    if (b.phase >= 10) {
        U64 w_space = (0x000000003C3C3C00ULL) & ~wp & ~b_pawn_att;
        U64 b_space = (0x003C3C3C00000000ULL) & ~bp & ~w_pawn_att;
        U64 w_behind = (wp >> 8) | (wp >> 16);
        U64 b_behind = (bp << 8) | (bp << 16);
        int ws = bit_count(w_space) + bit_count(w_space & w_behind);
        int bs = bit_count(b_space) + bit_count(b_space & b_behind);
        mg_w += (ws * 2);
        mg_b += (bs * 2);
    }

    U64 w_safe = ~(b.occ[WHITE] | b_pawn_att);
    U64 b_safe = ~(b.occ[BLACK] | w_pawn_att);

    U64 wk_zone = KING_ATTACKS[wk_sq] | (1ULL << wk_sq);
    U64 bk_zone = KING_ATTACKS[bk_sq] | (1ULL << bk_sq);
    int w_king_attack_units = 0;
    int b_king_attack_units = 0;

    U64 wn = b.pieces[WHITE][KNIGHT];
    while (wn) {
        int sq = pop_lsb(wn);
        U64 att = KNIGHT_ATTACKS[sq];
        int mob = bit_count(att & w_safe);
        mg_w += (mob - 4) * 4;
        eg_w += (mob - 4) * 4;
        if (mob <= 1) { mg_w -= (mob == 0 ? 28 : 12); eg_w -= 10; }
        if ((w_pawn_att & (1ULL << sq)) && !(PASSED_PAWN_MASK[WHITE][sq] & ADJ_FILE_MASK[sq & 7] & bp)) {
            mg_w += 18; eg_w += 12;
        }
        if (att & bk_zone) w_king_attack_units += 2;
    }
    U64 bn = b.pieces[BLACK][KNIGHT];
    while (bn) {
        int sq = pop_lsb(bn);
        U64 att = KNIGHT_ATTACKS[sq];
        int mob = bit_count(att & b_safe);
        mg_b += (mob - 4) * 4;
        eg_b += (mob - 4) * 4;
        if (mob <= 1) { mg_b -= (mob == 0 ? 28 : 12); eg_b -= 10; }
        if ((b_pawn_att & (1ULL << sq)) && !(PASSED_PAWN_MASK[BLACK][sq] & ADJ_FILE_MASK[sq & 7] & wp)) {
            mg_b += 18; eg_b += 12;
        }
        if (att & wk_zone) b_king_attack_units += 2;
    }

    U64 wb = b.pieces[WHITE][BISHOP];
    while (wb) {
        int sq = pop_lsb(wb);
        U64 att = bishop_attacks(sq, all);
        int mob = bit_count(att & w_safe);
        mg_w += (mob - 6) * 4;
        eg_w += (mob - 6) * 4;
        if (mob <= 1) { mg_w -= (mob == 0 ? 32 : 14); eg_w -= 12; }
        if (att & bk_zone) w_king_attack_units += 2;
    }
    U64 bb = b.pieces[BLACK][BISHOP];
    while (bb) {
        int sq = pop_lsb(bb);
        U64 att = bishop_attacks(sq, all);
        int mob = bit_count(att & b_safe);
        mg_b += (mob - 6) * 4;
        eg_b += (mob - 6) * 4;
        if (mob <= 1) { mg_b -= (mob == 0 ? 32 : 14); eg_b -= 12; }
        if (att & wk_zone) b_king_attack_units += 2;
    }

    U64 wr = b.pieces[WHITE][ROOK];
    while (wr) {
        int sq = pop_lsb(wr);
        U64 fmask = FILE_MASK[sq & 7];
        if (!(fmask & wp)) {
            if (!(fmask & bp)) { mg_w += 24; eg_w += 16; }
            else { mg_w += 12; eg_w += 8; }
        }
        if ((sq >> 3) == 6 && ((bp & 0x00FF000000000000ULL) || (bk_sq >> 3) >= 6)) {
            mg_w += 22; eg_w += 30;
        }
        U64 att = rook_attacks(sq, all);
        int mob = bit_count(att & w_safe);
        mg_w += (mob - 7) * 2;
        eg_w += (mob - 7) * 3;
        if (att & bk_zone) w_king_attack_units += 3;
    }
    U64 br = b.pieces[BLACK][ROOK];
    while (br) {
        int sq = pop_lsb(br);
        U64 fmask = FILE_MASK[sq & 7];
        if (!(fmask & bp)) {
            if (!(fmask & wp)) { mg_b += 24; eg_b += 16; }
            else { mg_b += 12; eg_b += 8; }
        }
        if ((sq >> 3) == 1 && ((wp & 0x000000000000FF00ULL) || (wk_sq >> 3) <= 1)) {
            mg_b += 22; eg_b += 30;
        }
        U64 att = rook_attacks(sq, all);
        int mob = bit_count(att & b_safe);
        mg_b += (mob - 7) * 2;
        eg_b += (mob - 7) * 3;
        if (att & wk_zone) b_king_attack_units += 3;
    }

    U64 wq = b.pieces[WHITE][QUEEN];
    while (wq) {
        int sq = pop_lsb(wq);
        U64 att = queen_attacks(sq, all);
        int mob = bit_count(att & w_safe);
        mg_w += (mob - 12) * 1;
        eg_w += (mob - 12) * 2;
        if (att & bk_zone) w_king_attack_units += 5;
    }
    U64 bq = b.pieces[BLACK][QUEEN];
    while (bq) {
        int sq = pop_lsb(bq);
        U64 att = queen_attacks(sq, all);
        int mob = bit_count(att & b_safe);
        mg_b += (mob - 12) * 1;
        eg_b += (mob - 12) * 2;
        if (att & wk_zone) b_king_attack_units += 5;
    }

    if ((wk_sq >> 3) <= 1) {
        U64 shield = KING_SHIELD_FRONT[WHITE][wk_sq & 7] & wp;
        mg_w += bit_count(shield) * 11;
        if (!(FILE_MASK[wk_sq & 7] & wp)) mg_w -= 18;
    }
    if ((bk_sq >> 3) >= 6) {
        U64 shield = KING_SHIELD_FRONT[BLACK][bk_sq & 7] & bp;
        mg_b += bit_count(shield) * 11;
        if (!(FILE_MASK[bk_sq & 7] & bp)) mg_b -= 18;
    }
    if (w_king_attack_units >= 4 && b.pieces[WHITE][QUEEN]) {
        mg_w += std::min(260, w_king_attack_units * w_king_attack_units * 3);
    }
    if (b_king_attack_units >= 4 && b.pieces[BLACK][QUEEN]) {
        mg_b += std::min(260, b_king_attack_units * b_king_attack_units * 3);
    }

    int phase = std::min(24, b.phase);
    if (phase <= 10) {
        U64 w_pass_scan = wp;
        while (w_pass_scan) {
            int sq = pop_lsb(w_pass_scan);
            if (!(PASSED_PAWN_MASK[WHITE][sq] & bp)) {
                int r = sq >> 3, f = sq & 7;
                int promo_sq = 56 + f;
                int wk_d = std::max(std::abs((wk_sq >> 3) - (promo_sq >> 3)), std::abs((wk_sq & 7) - f));
                int bk_d = std::max(std::abs((bk_sq >> 3) - (promo_sq >> 3)), std::abs((bk_sq & 7) - f));
                eg_w += (bk_d * 10 - wk_d * 5) * std::max(1, r - 2);
                if (b.pieces[WHITE][ROOK] & FILE_MASK[f] & ~(PASSED_PAWN_MASK[WHITE][sq])) eg_w += 22;
                if (b_non_pawns == 0 && !(PASSED_PAWN_MASK[WHITE][sq] & FILE_MASK[f] & all)) {
                    int p_dist = 7 - std::max(r, 1);
                    int k_dist = bk_d - (b.side == BLACK ? 1 : 0);
                    if (p_dist < k_dist) eg_w += 480;
                }
            }
        }
        U64 b_pass_scan = bp;
        while (b_pass_scan) {
            int sq = pop_lsb(b_pass_scan);
            if (!(PASSED_PAWN_MASK[BLACK][sq] & wp)) {
                int r = 7 - (sq >> 3), f = sq & 7;
                int promo_sq = f;
                int bk_d = std::max(std::abs((bk_sq >> 3) - (promo_sq >> 3)), std::abs((bk_sq & 7) - f));
                int wk_d = std::max(std::abs((wk_sq >> 3) - (promo_sq >> 3)), std::abs((wk_sq & 7) - f));
                eg_b += (wk_d * 10 - bk_d * 5) * std::max(1, r - 2);
                if (b.pieces[BLACK][ROOK] & FILE_MASK[f] & ~(PASSED_PAWN_MASK[BLACK][sq])) eg_b += 22;
                if (w_non_pawns == 0 && !(PASSED_PAWN_MASK[BLACK][sq] & FILE_MASK[f] & all)) {
                    int p_dist = 7 - std::max(r, 1);
                    int k_dist = wk_d - (b.side == WHITE ? 1 : 0);
                    if (p_dist < k_dist) eg_b += 480;
                }
            }
        }
    }

    int mg_diff = mg_w - mg_b;
    int eg_diff = eg_w - eg_b;
    int score = (mg_diff * phase + eg_diff * (24 - phase)) / 24;

    if (phase == 2 && bit_count(b.pieces[WHITE][BISHOP]) == 1 && bit_count(b.pieces[BLACK][BISHOP]) == 1) {
        bool w_light = (b.pieces[WHITE][BISHOP] & 0x55AA55AA55AA55AAULL) != 0;
        bool b_light = (b.pieces[BLACK][BISHOP] & 0x55AA55AA55AA55AAULL) != 0;
        if (w_light != b_light) {
            int p_diff = std::abs(bit_count(wp) - bit_count(bp));
            score = (p_diff <= 1) ? ((score * 45) / 100) : ((score * 70) / 100);
        }
    }

    if (wp == 0ULL && eg_diff > 0 && phase <= 4 && bit_count(b.pieces[BLACK][ROOK]) == bit_count(b.pieces[WHITE][ROOK])) {
        if (bit_count(w_non_pawns) - bit_count(b_non_pawns) <= 1 && eg_diff < 450) score = (score * 25) / 100;
    }
    if (bp == 0ULL && eg_diff < 0 && phase <= 4 && bit_count(b.pieces[WHITE][ROOK]) == bit_count(b.pieces[BLACK][ROOK])) {
        if (bit_count(b_non_pawns) - bit_count(w_non_pawns) <= 1 && -eg_diff < 450) score = (score * 25) / 100;
    }

    if (phase <= 8 && std::abs(eg_diff) >= 330 && b.pieces[WHITE][KING] && b.pieces[BLACK][KING]) {
        int wkr = wk_sq >> 3, wkf = wk_sq & 7;
        int bkr = bk_sq >> 3, bkf = bk_sq & 7;
        int king_dist = std::abs(wkr - bkr) + std::abs(wkf - bkf);
        if (eg_diff > 0) {
            int b_center = std::max(3 - bkr, bkr - 4) + std::max(3 - bkf, bkf - 4);
            score += b_center * 18 + (14 - king_dist) * 8;
        } else {
            int w_center = std::max(3 - wkr, wkr - 4) + std::max(3 - wkf, wkf - 4);
            score -= w_center * 18 + (14 - king_dist) * 8;
        }
    }

    int final_eval = (b.side == WHITE) ? (score + 12) : (-score + 12);
    ee.key = b.hash;
    ee.score = static_cast<int16_t>(final_eval);
    ee.vol = 50;
    ee.wdl_win = 0;
    ee.wdl_loss = 0;
    ee.has_wdl = 0;
    return final_eval;
}

int draw_score(const SearchWorker &w, const Board &b) {
    int our_draw_cp = 0;
    if (w.search_mode == MODE_PREDATOR) {
        our_draw_cp = -30;
    } else if (w.search_mode == MODE_SURVIVAL) {
        if (w.root_static_eval < -60) our_draw_cp = std::min(25, TP.surv_draw_base + 5);
        else if (w.root_static_eval > 120) our_draw_cp = std::max(15, TP.surv_draw_base - 5);
        else our_draw_cp = TP.surv_draw_base;
    } else {
        our_draw_cp = 0;
    }
    return (b.side == w.root_side) ? our_draw_cp : -our_draw_cp;
}

int compute_material_score(const Board &b) {
    int p  = bit_count(b.pieces[WHITE][PAWN]   | b.pieces[BLACK][PAWN]);
    int n  = bit_count(b.pieces[WHITE][KNIGHT] | b.pieces[BLACK][KNIGHT]);
    int bi = bit_count(b.pieces[WHITE][BISHOP] | b.pieces[BLACK][BISHOP]);
    int r  = bit_count(b.pieces[WHITE][ROOK]   | b.pieces[BLACK][ROOK]);
    int q  = bit_count(b.pieces[WHITE][QUEEN]  | b.pieces[BLACK][QUEEN]);
    return 100 * p + 450 * (n + bi) + 650 * r + 1250 * q;
}

int apply_mode_eval_adjustment(
    const SearchWorker &w, const Board &b, int base_eval,
    bool has_direct_wdl, double pw_stm, double pd_stm, double pl_stm
) {
    if (w.search_mode == MODE_STANDARD) return base_eval;

    int root_cp = (b.side == w.root_side) ? base_eval : -base_eval;

    if (w.search_mode == MODE_PREDATOR) {
        if (std::abs(root_cp) < 500) {
            int cur_phase = std::min(24, b.phase);
            int traded_phase = std::max(0, w.root_phase - cur_phase);
            int trade_pen = std::min(24, traded_phase * 3);
            if (w.root_queens >= 2 && (b.pieces[WHITE][QUEEN] | b.pieces[BLACK][QUEEN]) == 0ULL) {
                trade_pen += 12;
            }
            U64 wp = b.pieces[WHITE][PAWN];
            U64 bp = b.pieces[BLACK][PAWN];
            int tension = std::min(12, bit_count(all_pawn_attacks(wp, WHITE) & bp) * 4);
            root_cp += (tension - trade_pen);
        }
        return (b.side == w.root_side) ? root_cp : -root_cp;
    }

    int opp = w.root_side ^ 1;
    int opp_q_now = bit_count(b.pieces[opp][QUEEN]);
    int opp_r_now = bit_count(b.pieces[opp][ROOK]);
    int trade_bonus = 0;
    if (root_cp <= 180 && root_cp >= -500) {
        int opp_q_gone = std::max(0, w.root_opp_queens - opp_q_now);
        int opp_r_gone = std::max(0, w.root_opp_rooks - opp_r_now);
        trade_bonus = std::min(36, opp_q_gone * 20 + opp_r_gone * 10);
    }
    int total_pieces = bit_count(b.all_occ);
    if (total_pieces <= 5 && root_cp >= -75 && root_cp <= 60) {
        trade_bonus += 18;
    }
    int adj_cp = root_cp + trade_bonus;

    int surv_cp;
    if (has_direct_wdl) {
        double pw_r = (b.side == w.root_side) ? pw_stm : pl_stm;
        double pl_r = (b.side == w.root_side) ? pl_stm : pw_stm;
        surv_cp = survival_wdl_transform_direct_cp(adj_cp, pw_r, pd_stm, pl_r, w.loss_penalty_k);
    } else {
        surv_cp = survival_wdl_transform_cp(adj_cp, b.phase, w.loss_penalty_k);
    }
    return (b.side == w.root_side) ? surv_cp : -surv_cp;
}

int apply_material_scale(const Board &b, int eval) {
    if (std::abs(eval) >= KNOWN_WIN_SCORE - 200) return eval;
    int material = compute_material_score(b);
    return (eval * (720 + material / 32)) / 1024;
}

int apply_rule50_dampening(const Board &b, int eval) {
    if (b.halfmove < 60 || std::abs(eval) >= KNOWN_WIN_SCORE - 200) return eval;
    int hm = std::min<int>(b.halfmove, 100);
    return (eval * (128 - hm)) / 68;
}

int evaluate(SearchWorker &w, const Board &b, int acc_ply, int alpha, int beta, int *out_vol) {
    (void)alpha; (void)beta;
    if (out_vol) *out_vol = 50;

    if (b.phase == 0 && (b.pieces[WHITE][PAWN] | b.pieces[BLACK][PAWN]) != 0ULL) {
        int wp_cnt = bit_count(b.pieces[WHITE][PAWN]);
        int bp_cnt = bit_count(b.pieces[BLACK][PAWN]);
        if (wp_cnt + bp_cnt == 1 && b.pieces[WHITE][KING] && b.pieces[BLACK][KING]) {
            int wk = __builtin_ctzll(b.pieces[WHITE][KING]);
            int bk = __builtin_ctzll(b.pieces[BLACK][KING]);
            if (wp_cnt == 1) {
                int wp = __builtin_ctzll(b.pieces[WHITE][PAWN]);
                bool win = probe_kpk_win(wk, wp, bk, b.side, WHITE);
                if (!win) return draw_score(w, b);
                int sc = 1550 + (wp >> 3) * 30;
                return apply_rule50_dampening(b, (b.side == WHITE) ? sc : -sc);
            } else {
                int bp = __builtin_ctzll(b.pieces[BLACK][PAWN]);
                bool win = probe_kpk_win(wk, bp, bk, b.side, BLACK);
                if (!win) return draw_score(w, b);
                int sc = -(1550 + (7 - (bp >> 3)) * 30);
                return apply_rule50_dampening(b, (b.side == WHITE) ? sc : -sc);
            }
        }
    }

    int base_eval = 0;
    bool has_wdl = false;
    double pw_stm = 0.0, pd_stm = 1.0, pl_stm = 0.0;

    if (w.nnue && w.nnue->loaded && w.nnue_blend_pct > 0) {
        bool wdl_flag = (w.nnue->flags & T3_FLAG_WDL_VOL) != 0U;
        bool need_wdl = wdl_flag && (w.search_mode == MODE_SURVIVAL);

        EvalHashEntry &ee = w.eval_tt[b.hash & EVAL_TT_MASK];
        if (ee.key == b.hash) {
            bool has_cached_wdl = (ee.has_wdl & 1U) != 0U;
            if (!need_wdl || has_cached_wdl) {
                base_eval = static_cast<int>(ee.score);
                if (out_vol) *out_vol = (ee.vol <= 100) ? static_cast<int>(ee.vol) : 50;
                if (has_cached_wdl) {
                    pw_stm = static_cast<double>(ee.wdl_win) * (1.0 / 255.0);
                    pl_stm = static_cast<double>(ee.wdl_loss) * (1.0 / 255.0);
                    pd_stm = std::max(0.0, 1.0 - pw_stm - pl_stm);
                    has_wdl = true;
                }
                return apply_rule50_dampening(b, apply_mode_eval_adjustment(w, b, base_eval, has_wdl, pw_stm, pd_stm, pl_stm));
            }
        }

        nnue_ensure_acc(w, acc_ply);
        int vol = 50;
        int n_sc = nnue_eval_gen3(w.nnue, w.acc_stack[acc_ply], b, need_wdl, false, pw_stm, pd_stm, pl_stm, vol, has_wdl);
        if (out_vol) *out_vol = vol;
        if (w.nnue->flags & T3_FLAG_MAT_SCALE) {
            n_sc = apply_material_scale(b, n_sc);
        }
        if (w.nnue_blend_pct >= 100) {
            base_eval = n_sc;
        } else {
            int h_sc = evaluate_hce(w, b);
            base_eval = (n_sc * w.nnue_blend_pct + h_sc * (100 - w.nnue_blend_pct)) / 100;
        }
        ee.key = b.hash;
        ee.score = static_cast<int16_t>(base_eval);
        ee.vol = wdl_flag ? 255 : static_cast<uint8_t>(vol);
        if (has_wdl) {
            ee.has_wdl = 1U;
            ee.wdl_win  = static_cast<uint8_t>(std::max(0, std::min(255, static_cast<int>(std::llround(pw_stm * 255.0)))));
            ee.wdl_loss = static_cast<uint8_t>(std::max(0, std::min(255, static_cast<int>(std::llround(pl_stm * 255.0)))));
        } else {
            ee.has_wdl = 0U;
        }
    } else {
        base_eval = evaluate_hce(w, b);
    }
    return apply_rule50_dampening(b, apply_mode_eval_adjustment(w, b, base_eval, has_wdl, pw_stm, pd_stm, pl_stm));
}
