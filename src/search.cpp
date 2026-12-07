/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "search.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

alignas(64) SearchWorker *WORKERS[MAX_THREADS] = {};
alignas(64) std::atomic<bool> GLOBAL_STOP{false};
alignas(64) std::atomic<bool> PONDERING{false};
alignas(64) long long DEADLINE_MS = 0;
long long HARD_DEADLINE_MS = 0;
long long TM_OPT_MS = 0;
std::atomic<long long> SEARCH_TIMER_START_MS{0};
bool      TM_DYNAMIC = false;
int       MOVE_OVERHEAD_MS = 20;
U64       GAME_HISTORY[512];
int       GAME_HISTORY_N = 0;
int       NUM_THREADS = 1;
int       ROOT_RULE50 = 0;
alignas(64) std::atomic<long long> GLOBAL_NODE_LIMIT{0};

Move LAST_SEARCH_PV0 = 0;
Move LAST_SEARCH_PV1 = 0;
int  LAST_SEARCH_NEUTRAL_EVAL = 0;
U64  LAST_SEARCH_TT_SALT = 0ULL;

void ensure_workers(int count) {
    int n = std::max(1, std::min(MAX_THREADS, count));
    for (int i = 0; i < n; ++i) {
        if (!WORKERS[i]) {
            WORKERS[i] = new SearchWorker();
            std::memset(WORKERS[i], 0, sizeof(SearchWorker));
            WORKERS[i]->tid = i;
            WORKERS[i]->search_mode = MODE_STANDARD;
            WORKERS[i]->last_search_mode = MODE_STANDARD;
            WORKERS[i]->loss_penalty_k = 3.5;
            for (int p = 0; p < 128; ++p) WORKERS[i]->move_piece_stack[p] = NONE;
        }
    }
}

void free_workers() {
    for (int i = 0; i < MAX_THREADS; ++i) {
        if (WORKERS[i]) {
            delete[] WORKERS[i]->pawn_tt;
            WORKERS[i]->pawn_tt = nullptr;
            delete WORKERS[i];
            WORKERS[i] = nullptr;
        }
    }
}

void clear_worker_corr(SearchWorker *w) {
    std::memset(w->pawn_corr, 0, sizeof(w->pawn_corr));
    std::memset(w->nonpawn_corr, 0, sizeof(w->nonpawn_corr));
    std::memset(w->minor_corr, 0, sizeof(w->minor_corr));
    std::memset(w->major_corr, 0, sizeof(w->major_corr));
    std::memset(w->cont_corr, 0, sizeof(w->cont_corr));
}

void clear_search_caches() {
    init_tables();
    TT_AGE.fetch_add(1, std::memory_order_relaxed);
    for (int i = 0; i < MAX_THREADS; ++i) {
        if (WORKERS[i]) {
            std::memset(WORKERS[i]->killers, 0, sizeof(WORKERS[i]->killers));
            std::memset(WORKERS[i]->counter_moves, 0, sizeof(WORKERS[i]->counter_moves));
            std::memset(WORKERS[i]->cap_history, 0, sizeof(WORKERS[i]->cap_history));
            std::memset(WORKERS[i]->cont_hist, 0, sizeof(WORKERS[i]->cont_hist));
            std::memset(WORKERS[i]->history, 0, sizeof(WORKERS[i]->history));
            std::memset(WORKERS[i]->eval_tt, 0, sizeof(WORKERS[i]->eval_tt));
            if (WORKERS[i]->pawn_tt) std::memset(WORKERS[i]->pawn_tt, 0, sizeof(PawnHashEntry) * PAWN_TT_SIZE);
            clear_worker_corr(WORKERS[i]);
        }
    }
    GAME_HISTORY_N = 0;
    OPPONENT_TRACKER.reset();
    LAST_SEARCH_PV0 = 0;
    LAST_SEARCH_PV1 = 0;
    LAST_SEARCH_NEUTRAL_EVAL = 0;
}

void set_threads(int n) {
    NUM_THREADS = std::max(1, std::min(MAX_THREADS, n));
}

void set_game_history(const uint64_t *hashes, int n) {
    GAME_HISTORY_N = std::max(0, std::min(n, 512));
    for (int i = 0; i < GAME_HISTORY_N; ++i) GAME_HISTORY[i] = hashes[i];
}

void nnue_mark_lazy(SearchWorker &w, int child_ply, const Board *child_b, Move m) {
    if (!w.nnue || !w.nnue->loaded || w.nnue_blend_pct <= 0) return;
    w.acc_computed[child_ply] = false;
    w.acc_board_ptr[child_ply] = child_b;
    w.acc_move[child_ply] = m;
}

static inline void nnue_copy_acc(NNUEAcc &dst, const NNUEAcc &src, int l1) {
    size_t bytes = static_cast<size_t>(l1) * sizeof(int16_t);
    std::memcpy(dst.v[WHITE], src.v[WHITE], bytes);
    std::memcpy(dst.v[BLACK], src.v[BLACK], bytes);
    std::memcpy(dst.psqt[WHITE], src.psqt[WHITE], NNUE_OUT_BUCKETS * sizeof(int32_t));
    std::memcpy(dst.psqt[BLACK], src.psqt[BLACK], NNUE_OUT_BUCKETS * sizeof(int32_t));
}

void nnue_refresh_slot(SearchWorker &w, int acc_ply, const Board &b) {
    if (!w.nnue || !w.nnue->loaded) return;
    nnue_refresh_perspective_finny(w.finny, w.nnue, w.acc_stack[acc_ply].v[WHITE], w.acc_stack[acc_ply].psqt[WHITE], b, WHITE);
    nnue_refresh_perspective_finny(w.finny, w.nnue, w.acc_stack[acc_ply].v[BLACK], w.acc_stack[acc_ply].psqt[BLACK], b, BLACK);
    w.acc_computed[acc_ply] = true;
    w.acc_board_ptr[acc_ply] = &b;
}

void nnue_ensure_acc(SearchWorker &w, int acc_ply) {
    if (!w.nnue || !w.nnue->loaded || w.nnue_blend_pct <= 0) return;
    if (w.acc_computed[acc_ply]) return;
    int p = acc_ply;
    while (p > 0 && !w.acc_computed[p]) p--;
    if (!w.acc_computed[p]) {
        nnue_refresh_slot(w, acc_ply, *w.acc_board_ptr[acc_ply]);
        return;
    }
    int l1 = w.nnue->l1_size;
    for (int k = p + 1; k <= acc_ply; ++k) {
        Move m = w.acc_move[k];
        if (m == 0) {
            nnue_copy_acc(w.acc_stack[k], w.acc_stack[k - 1], l1);
        } else {
            nnue_update_move(w.finny, w.nnue, w.acc_stack[k], w.acc_stack[k - 1], *w.acc_board_ptr[k - 1], *w.acc_board_ptr[k], m);
        }
        w.acc_computed[k] = true;
    }
}

static inline bool time_up(SearchWorker &w) {
    if (w.use_local_stop) {
        if (w.local_stop) return true;
        if (w.node_limit > 0 && w.nodes >= w.node_limit) {
            w.local_stop = true;
            return true;
        }
        if (w.local_deadline_ms > 0 && (w.nodes & 127) == 0 && now_ms() >= w.local_deadline_ms) {
            w.local_stop = true;
            return true;
        }
        return false;
    }
    if (GLOBAL_STOP.load(std::memory_order_relaxed)) return true;
    if (PONDERING.load(std::memory_order_relaxed)) return false;
    if (w.tid == 0) {
        if (w.node_limit > 0 && (w.nodes & 255) == 0 && w.nodes >= w.node_limit) {
            GLOBAL_STOP.store(true, std::memory_order_relaxed);
            return true;
        }
        if ((DEADLINE_MS || HARD_DEADLINE_MS) && (w.nodes & 255) == 0) {
            long long now = now_ms();
            if ((DEADLINE_MS && now >= DEADLINE_MS) || (HARD_DEADLINE_MS && now >= HARD_DEADLINE_MS)) {
                GLOBAL_STOP.store(true, std::memory_order_relaxed);
                return true;
            }
        }
    }
    return false;
}

static inline U64 get_king_zone(const Board &b, int side) {
    U64 kbb = b.pieces[side][KING];
    if (!kbb) return 0ULL;
    int ksq = __builtin_ctzll(kbb);
    U64 z = KING_ATTACKS[ksq] | kbb;
    z |= (side == WHITE) ? (z << 8) : (z >> 8);
    return z;
}

bool has_king_zone_threat(const Board &b, int our_side) {
    U64 kbb = b.pieces[our_side][KING];
    if (!kbb) return true;
    int ksq = __builtin_ctzll(kbb);
    int opp = our_side ^ 1;
    U64 kzone = get_king_zone(b, our_side);
    int threats = 0;

    if (all_pawn_attacks(b.pieces[opp][PAWN], opp) & kzone) threats += 1;

    U64 kn = b.pieces[opp][KNIGHT];
    while (kn) {
        if (KNIGHT_ATTACKS[pop_lsb(kn)] & kzone) { threats += 2; break; }
    }

    U64 bq = b.pieces[opp][BISHOP] | b.pieces[opp][QUEEN];
    if (bq && (bishop_attacks(ksq, b.all_occ) & bq)) {
        threats += 2;
    } else {
        U64 bi = b.pieces[opp][BISHOP];
        while (bi) {
            if (bishop_attacks(pop_lsb(bi), b.all_occ) & kzone) { threats += 1; break; }
        }
    }

    U64 rq = b.pieces[opp][ROOK] | b.pieces[opp][QUEEN];
    int kf = ksq & 7;
    U64 king_files = FILE_MASK[kf] | ADJ_FILE_MASK[kf];
    if (rq & king_files) {
        if (rook_attacks(ksq, b.all_occ) & rq) threats += 3;
        else if (!(FILE_MASK[kf] & b.pieces[our_side][PAWN])) threats += 2;
    }

    U64 qu = b.pieces[opp][QUEEN];
    while (qu) {
        if (queen_attacks(pop_lsb(qu), b.all_occ) & kzone) { threats += 3; break; }
    }

    return threats >= 3;
}

static inline bool move_threatens_king_zone(const Board &next, Move m, int our_side) {
    U64 kzone = get_king_zone(next, our_side);
    if (!kzone) return false;
    int to = move_to(m);
    if (kzone & (1ULL << to)) return true;
    int moved_p = next.piece_on[to];
    int opp = our_side ^ 1;
    if (moved_p == PAWN)   return (PAWN_ATTACKS[opp][to] & kzone) != 0ULL;
    if (moved_p == KNIGHT) return (KNIGHT_ATTACKS[to] & kzone) != 0ULL;
    if (moved_p == BISHOP) return (bishop_attacks(to, next.all_occ) & kzone) != 0ULL;
    if (moved_p == ROOK)   return (rook_attacks(to, next.all_occ) & kzone) != 0ULL;
    if (moved_p == QUEEN)  return (queen_attacks(to, next.all_occ) & kzone) != 0ULL;
    return false;
}

static inline bool opp_has_promo_threat(const Board &b, int opp) {
    U64 promo_zone = (opp == WHITE) ? 0x00FF000000000000ULL : 0x000000000000FF00ULL;
    return (b.pieces[opp][PAWN] & promo_zone) != 0ULL;
}

static inline int get_correction(const SearchWorker &w, const Board &b, int ply = 0) {
    int p_corr   = static_cast<int>(w.pawn_corr[b.side][b.pawn_hash & CORR_MASK]) * ((TP.corr_pawn_wt * 3) >> 1);
    int npw_corr = static_cast<int>(w.nonpawn_corr[b.side][WHITE][b.nonpawn_hash[WHITE] & CORR_MASK]) * ((TP.corr_nonpawn_wt * 5) >> 2);
    int npb_corr = static_cast<int>(w.nonpawn_corr[b.side][BLACK][b.nonpawn_hash[BLACK] & CORR_MASK]) * ((TP.corr_nonpawn_wt * 5) >> 2);
    int mi_corr  = static_cast<int>(w.minor_corr[b.side][b.minor_hash & CORR_MASK]) * TP.corr_minor_wt;
    int ma_corr  = static_cast<int>(w.major_corr[b.side][b.major_hash & CORR_MASK]) * TP.corr_major_wt;
    int ct_corr  = 0;
    if (ply >= 1 && ply < 128 && w.move_piece_stack[ply - 1] < 6) {
        int pc1 = w.move_color_stack[ply - 1] * 6 + w.move_piece_stack[ply - 1];
        ct_corr = static_cast<int>(w.cont_corr[b.side][pc1][w.move_to_stack[ply - 1]]) * TP.corr_cont_wt;
    }
    int corr = (p_corr + npw_corr + npb_corr + mi_corr + ma_corr + ct_corr) / 4096;
    return std::max(-TP.corr_max_clamp, std::min(TP.corr_max_clamp, corr));
}

static inline void update_corr_entry(int16_t &slot, int err, int weight) {
    int v = static_cast<int>(slot);
    v += (err * weight * 8 - v * weight) / 64;
    slot = static_cast<int16_t>(std::max(-8192, std::min(8192, v)));
}

static inline void update_correction(SearchWorker &w, const Board &b, int static_eval, int best_score, int depth, int ply = 0) {
    int err = std::max(-1024, std::min(1024, best_score - static_eval));
    int weight = std::min(depth + 1, 10);
    update_corr_entry(w.pawn_corr[b.side][b.pawn_hash & CORR_MASK], err, weight);
    update_corr_entry(w.nonpawn_corr[b.side][WHITE][b.nonpawn_hash[WHITE] & CORR_MASK], err, weight);
    update_corr_entry(w.nonpawn_corr[b.side][BLACK][b.nonpawn_hash[BLACK] & CORR_MASK], err, weight);
    update_corr_entry(w.minor_corr[b.side][b.minor_hash & CORR_MASK], err, weight);
    update_corr_entry(w.major_corr[b.side][b.major_hash & CORR_MASK], err, weight);
    if (ply >= 1 && ply < 128 && w.move_piece_stack[ply - 1] < 6) {
        int pc1 = w.move_color_stack[ply - 1] * 6 + w.move_piece_stack[ply - 1];
        update_corr_entry(w.cont_corr[b.side][pc1][w.move_to_stack[ply - 1]], err, weight);
    }
}

static inline void update_history(SearchWorker &w, int side, int from, int to, int bonus) {
    int clamped = std::max(-16384, std::min(16384, bonus));
    int &h = w.history[side][from][to];
    h += clamped - (h * std::abs(clamped)) / 16384;
}

static inline void update_cont_slot(int16_t &slot, int bonus) {
    int clamped = std::max(-16384, std::min(16384, bonus));
    int v = static_cast<int>(slot);
    v += clamped - (v * std::abs(clamped)) / 16384;
    slot = static_cast<int16_t>(v);
}

static inline void update_cont_history(SearchWorker &w, int p, int to, int ply, int bonus) {
    if (p >= 6) return;
    int b12 = (bonus * 5) / 4;
    if (ply >= 1 && w.move_piece_stack[ply - 1] < 6) {
        int pc1 = w.move_color_stack[ply - 1] * 6 + w.move_piece_stack[ply - 1];
        update_cont_slot(w.cont_hist[pc1][w.move_to_stack[ply - 1]][p][to], b12);
    }
    if (ply >= 2 && w.move_piece_stack[ply - 2] < 6) {
        int pc2 = w.move_color_stack[ply - 2] * 6 + w.move_piece_stack[ply - 2];
        update_cont_slot(w.cont_hist[pc2][w.move_to_stack[ply - 2]][p][to], b12);
    }
    if (ply >= 4 && w.move_piece_stack[ply - 4] < 6) {
        int pc4 = w.move_color_stack[ply - 4] * 6 + w.move_piece_stack[ply - 4];
        update_cont_slot(w.cont_hist[pc4][w.move_to_stack[ply - 4]][p][to], bonus >> 1);
    }
}

struct ContHistPtrs {
    const int16_t (*c1)[64];
    const int16_t (*c2)[64];
    const int16_t (*c4)[64];
};

static inline ContHistPtrs resolve_cont_ptrs(const SearchWorker &w, int ply) {
    ContHistPtrs p = { nullptr, nullptr, nullptr };
    if (ply >= 1 && w.move_piece_stack[ply - 1] < 6) {
        p.c1 = w.cont_hist[w.move_color_stack[ply - 1] * 6 + w.move_piece_stack[ply - 1]][w.move_to_stack[ply - 1]];
    }
    if (ply >= 2 && w.move_piece_stack[ply - 2] < 6) {
        p.c2 = w.cont_hist[w.move_color_stack[ply - 2] * 6 + w.move_piece_stack[ply - 2]][w.move_to_stack[ply - 2]];
    }
    if (ply >= 4 && w.move_piece_stack[ply - 4] < 6) {
        p.c4 = w.cont_hist[w.move_color_stack[ply - 4] * 6 + w.move_piece_stack[ply - 4]][w.move_to_stack[ply - 4]];
    }
    return p;
}

static inline int get_quiet_history_ptrs(const SearchWorker &w, int side, int p, int from, int to, const ContHistPtrs &cp) {
    int h = w.history[side][from][to];
    if (p < 6) {
        if (cp.c1) h += static_cast<int>(cp.c1[p][to]);
        if (cp.c2) h += static_cast<int>(cp.c2[p][to]);
        if (cp.c4) h += (static_cast<int>(cp.c4[p][to])) >> 1;
    }
    return h;
}

static inline void update_cap_history(SearchWorker &w, int side, int p, int to, int victim, int bonus) {
    if (p >= 6 || victim >= 6) return;
    int clamped = std::max(-16384, std::min(16384, bonus));
    int16_t &ch = w.cap_history[side][p][to][victim];
    int v = static_cast<int>(ch);
    v += clamped - (v * std::abs(clamped)) / 16384;
    ch = static_cast<int16_t>(v);
}

static inline int score_move_fast(
    const SearchWorker &w, const Board &b, Move m, Move tt_move, Move counter_m, int ply, U64 opp_pawn_att,
    const ContHistPtrs *cp = nullptr
) {
    if (m == tt_move) return 2000000;
    int from = move_from(m);
    int to = move_to(m);
    int flags = move_flags(m);
    int p = b.piece_on[from];

    int s = 0;
    if (flags & 8) s += 800000 + move_promo_piece(m) * 10000;
    if (flags & 4) {
        int victim = (flags == 5) ? PAWN : b.piece_on[to];
        int mvv_lva = SEE_VALUE[victim] * 12 - SEE_VALUE[p];
        int ch = (p < 6 && victim < 6) ? static_cast<int>(w.cap_history[b.side][p][to][victim]) : 0;
        int mode_ord = 0;
        if (w.search_mode == MODE_SURVIVAL && b.side == w.root_side) {
            if (victim == QUEEN && SEE_VALUE[victim] >= SEE_VALUE[p]) mode_ord = 14000;
            else if (victim == ROOK && SEE_VALUE[victim] >= SEE_VALUE[p]) mode_ord = 8000;
        } else if (w.search_mode == MODE_PREDATOR && b.side == w.root_side) {
            if (victim >= KNIGHT && std::abs(SEE_VALUE[victim] - SEE_VALUE[p]) <= 35) mode_ord = -6000;
        }
        return 1000000 + s + mvv_lva + (ch >> 1) + mode_ord;
    }
    if (s > 0) return s;

    if (ply < 128) {
        if (m == w.killers[ply][0]) return 90000;
        if (m == w.killers[ply][1]) return 85000;
    }
    if (counter_m && m == counter_m) return 80000;

    if (p >= KNIGHT && p <= QUEEN) {
        if (opp_pawn_att & (1ULL << to)) s -= 4500;
        else if (opp_pawn_att & (1ULL << from)) s += 4000;
    }
    s += cp ? get_quiet_history_ptrs(w, b.side, p, from, to, *cp) : w.history[b.side][from][to];
    s += (MG_PST[b.side][p][to] - MG_PST[b.side][p][from]) * 8;
    return s;
}

static inline void pick_move(Move *moves, int *scores, int count, int idx) {
    int best_i = idx;
    int best_s = scores[idx];
    for (int i = idx + 1; i < count; ++i) {
        if (scores[i] > best_s) {
            best_s = scores[i];
            best_i = i;
        }
    }
    if (best_i != idx) {
        std::swap(moves[idx], moves[best_i]);
        std::swap(scores[idx], scores[best_i]);
    }
}

static inline void pick_move_with_hist(Move *moves, int *scores, int *hists, int count, int idx) {
    int best_i = idx;
    int best_s = scores[idx];
    for (int i = idx + 1; i < count; ++i) {
        if (scores[i] > best_s) {
            best_s = scores[i];
            best_i = i;
        }
    }
    if (best_i != idx) {
        std::swap(moves[idx], moves[best_i]);
        std::swap(scores[idx], scores[best_i]);
        std::swap(hists[idx], hists[best_i]);
    }
}

static inline int score_capture_inline(const SearchWorker &w, const Board &b, Move m) {
    int fl = move_flags(m);
    int fr = move_from(m);
    int to = move_to(m);
    int p = b.piece_on[fr];
    int s = (fl & 8) ? (800000 + move_promo_piece(m) * 10000) : 0;
    if (fl & 4) {
        int victim = (fl == 5) ? PAWN : b.piece_on[to];
        int mvv_lva = SEE_VALUE[victim] * 12 - SEE_VALUE[p];
        int ch = (p < 6 && victim < 6) ? static_cast<int>(w.cap_history[b.side][p][to][victim]) : 0;
        int mode_ord = 0;
        if (w.search_mode == MODE_SURVIVAL && b.side == w.root_side) {
            if (victim == QUEEN && SEE_VALUE[victim] >= SEE_VALUE[p]) mode_ord = 14000;
            else if (victim == ROOK && SEE_VALUE[victim] >= SEE_VALUE[p]) mode_ord = 8000;
        } else if (w.search_mode == MODE_PREDATOR && b.side == w.root_side) {
            if (victim >= KNIGHT && std::abs(SEE_VALUE[victim] - SEE_VALUE[p]) <= 35) mode_ord = -6000;
        }
        s += 1000000 + mvv_lva + (ch >> 1) + mode_ord;
    }
    return s;
}

static int quiescence(SearchWorker &w, const Board &b, int alpha, int beta, int acc_ply, int qply, int known_in_check = -1) {
    w.nodes++;
    int cur_ply = acc_ply + qply;
    if (cur_ply > w.seldepth) w.seldepth = cur_ply;
    if (time_up(w)) return 0;

    if (acc_ply > 0 && b.halfmove >= 100) {
        bool chk100 = (known_in_check >= 0) ? (known_in_check != 0) : in_check(b, b.side);
        if (!chk100 || has_any_legal_move(b)) return draw_score(w, b);
        return -MATE + acc_ply;
    }

    bool is_qpv = (beta - alpha > 1);
    int alpha_orig = alpha;
    U64 tkey = b.hash ^ w.tt_salt;
    int tt_sc = 0, tt_dp = -1, tt_fl = 0;
    Move tt_move = 0;
    bool tt_hit = tt_probe(tkey, tt_sc, tt_dp, tt_fl, tt_move);
    int tts = 0;
    if (tt_hit) {
        tts = tt_sc;
        if (tts > MATE - 100) tts -= acc_ply;
        else if (tts < -MATE + 100) tts += acc_ply;
        if (!is_qpv || tt_fl == TT_EXACT) {
            if (tt_fl == TT_EXACT) return tts;
            if (tt_fl == TT_LOWER && tts >= beta) return tts;
            if (tt_fl == TT_UPPER && tts <= alpha) return tts;
        }
    }

    bool chk = (known_in_check >= 0) ? (known_in_check != 0) : in_check(b, b.side);
    int best_score = -INF;
    int stand_pat = -INF;
    if (!chk) {
        int raw_sp = evaluate(w, b, acc_ply, alpha, beta);
        stand_pat = (std::abs(raw_sp) < MATE - 200) ? (raw_sp + get_correction(w, b, acc_ply)) : raw_sp;
        if (tt_hit && std::abs(tts) < MATE - 200) {
            if (tt_fl == TT_EXACT || (tt_fl == TT_LOWER && tts > stand_pat) || (tt_fl == TT_UPPER && tts < stand_pat)) {
                stand_pat = tts;
            }
        }
        best_score = stand_pat;
        if (stand_pat >= beta) return stand_pat;
        if (stand_pat > alpha) alpha = stand_pat;
        if (qply >= 10) return stand_pat;
    } else if (qply >= 12) {
        return evaluate(w, b, acc_ply, alpha, beta);
    }

    Move moves[256];
    int scores[256];
    int count = generate_pseudo_moves(b, moves, !chk);
    if (!chk) {
        for (int i = 0; i < count; ++i) {
            Move m = moves[i];
            if (m == tt_move) { scores[i] = 2000000; continue; }
            int fl = move_flags(m);
            int fr = move_from(m);
            int to = move_to(m);
            int p = b.piece_on[fr];
            int s = (fl & 8) ? (800000 + move_promo_piece(m) * 10000) : 0;
            if (fl & 4) {
                int vic = (fl == 5) ? PAWN : b.piece_on[to];
                s += 1000000 + SEE_VALUE[vic] * 12 - SEE_VALUE[p] + (static_cast<int>(w.cap_history[b.side][p][to][vic]) >> 1);
            }
            scores[i] = s;
        }
    } else {
        U64 opp_pawn_att = all_pawn_attacks(b.pieces[b.side ^ 1][PAWN], b.side ^ 1);
        for (int i = 0; i < count; ++i) {
            scores[i] = score_move_fast(w, b, moves[i], tt_move, 0, 32 + qply, opp_pawn_att, nullptr);
        }
    }

    bool surv_opp_q = (w.search_mode == MODE_SURVIVAL && b.side != w.root_side);
    U64 our_kzone_q = surv_opp_q ? get_king_zone(b, w.root_side) : 0ULL;
    bool has_promo_q = (b.pieces[b.side][PAWN] & ((b.side == WHITE) ? 0x00FF000000000000ULL : 0x000000000000FF00ULL)) != 0ULL;
    int next_acc = (acc_ply < 126) ? (acc_ply + 1) : 126;
    int legal_moves = 0;
    Move best_move = 0;
    bool have_pin_info = false;
    int us_ksq = -1;
    U64 pinned = 0ULL;
    bool double_chk = false;
    U64 evade_mask = ~0ULL;

    for (int i = 0; i < count; ++i) {
        pick_move(moves, scores, count, i);
        Move m = moves[i];

        if (!chk && !move_is_promo(m)) {
            int flags = move_flags(m);
            int to = move_to(m);
            int victim = (flags == 5) ? PAWN : b.piece_on[to];
            bool kz_cap = surv_opp_q && qply <= 2 && ((our_kzone_q & (1ULL << to)) != 0ULL);
            int delta_m = surv_opp_q ? TP.surv_qdelta_margin : ((b.phase > 4) ? 135 : 200);
            if (!kz_cap && (!has_promo_q || b.phase > 4) && stand_pat + MG_VALUE[victim] + delta_m <= alpha) {
                if (stand_pat + MG_VALUE[victim] + delta_m > best_score) best_score = stand_pat + MG_VALUE[victim] + delta_m;
                continue;
            }
            if (!see_ge(b, m, kz_cap ? -150 : 0)) continue;
        } else if (chk && best_score > -MATE + 200 && legal_moves >= 2 && m != tt_move
                   && !move_is_capture(m) && !move_is_promo(m) && b.piece_on[move_from(m)] != KING) {
            if (!see_ge(b, m, 0)) {
                Board tmp_ev = b;
                if (!make_move(tmp_ev, m) || !in_check(tmp_ev, tmp_ev.side)) continue;
            }
        }

        if (!have_pin_info) {
            have_pin_info = true;
            U64 kbb = b.pieces[b.side][KING];
            us_ksq = kbb ? __builtin_ctzll(kbb) : -1;
            if (us_ksq >= 0) {
                pinned = slider_blockers(b, us_ksq, b.side ^ 1) & b.occ[b.side];
                if (chk) {
                    U64 checkers = checkers_to_king(b, b.side, us_ksq);
                    double_chk = (checkers & (checkers - 1)) != 0ULL;
                    evade_mask = (!double_chk && checkers) ? (BETWEEN_BB[us_ksq][__builtin_ctzll(checkers)] | checkers) : 0ULL;
                }
            }
        }

        int m_from = move_from(m);
        int m_to = move_to(m);
        int m_fl = move_flags(m);
        int m_piece = b.piece_on[m_from];
        Board next;
        if (m_fl == 5 || us_ksq < 0) {
            next = b;
            if (!make_move(next, m)) continue;
        } else {
            if (m_piece == KING) {
                if (m_fl != 2 && m_fl != 3 && is_square_attacked_occ(b, m_to, b.side ^ 1, b.all_occ ^ (1ULL << m_from))) continue;
            } else {
                if (double_chk) continue;
                if (chk && !(evade_mask & (1ULL << m_to))) continue;
                if ((pinned & (1ULL << m_from)) && !(LINE_BB[us_ksq][m_from] & (1ULL << m_to))) continue;
            }
            next = b;
            make_move_unchecked(next, m);
        }
        legal_moves++;
        tt_prefetch(next.hash ^ w.tt_salt);
        if (next_acc != acc_ply) {
            nnue_mark_lazy(w, next_acc, &next, m);
        } else if (w.nnue && w.nnue->loaded && w.nnue_blend_pct > 0) {
            nnue_refresh_slot(w, next_acc, next);
        }

        int score = -quiescence(w, next, -beta, -alpha, next_acc, qply + 1);
        if (time_up(w)) return 0;
        if (score > best_score) {
            best_score = score;
            if (score > alpha) {
                alpha = score;
                best_move = m;
                if (score >= beta) break;
            }
        }
    }

    if (chk && legal_moves == 0) return -MATE + acc_ply;

    if (!(tt_hit && tt_dp >= 1)) {
        int16_t store_sc = static_cast<int16_t>(std::max(-MATE, std::min(MATE, best_score)));
        if (store_sc > MATE - 100) store_sc += acc_ply;
        else if (store_sc < -MATE + 100) store_sc -= acc_ply;
        uint8_t bound = (best_score >= beta) ? TT_LOWER : ((best_score > alpha_orig) ? TT_EXACT : TT_UPPER);
        tt_store(tkey, store_sc, 0, bound, best_move);
    }
    return best_score;
}

int alpha_beta(
    SearchWorker &w, const Board &b, int depth, int alpha, int beta,
    int ply, bool allow_null, Move prev_move, Move excluded_move,
    int max_root_depth, bool cut_node, int double_exts,
    int known_in_check, int prior_r
) {
    w.nodes++;
    if (ply > w.seldepth) w.seldepth = ply;
    if (time_up(w)) return 0;
    if (!excluded_move && ply < MAX_PV_PLY) w.pv_len[ply] = 0;

    if (ply > 0) {
        if (is_insufficient_material(b)) return draw_score(w, b);
        bool rep = false;
        int max_back = static_cast<int>(b.halfmove);
        for (int p = ply - 2; p >= 0 && (ply - p) <= max_back; p -= 2) {
            if (w.path_hashes[p] == b.hash) { rep = true; break; }
        }
        if (!rep && max_back > ply) {
            int rem = max_back - ply;
            int min_j = std::max(0, w.game_hashes_n - rem);
            int hits = 0;
            for (int j = w.game_hashes_n - 1; j >= min_j; --j) {
                if (w.game_hashes[j] == b.hash && ++hits >= 2) { rep = true; break; }
            }
        }
        if (rep) return draw_score(w, b);

        int mating = MATE - ply;
        if (mating < beta) { beta = mating; if (alpha >= mating) return mating; }
        int mated = -MATE + ply;
        if (mated > alpha) { alpha = mated; if (beta <= mated) return mated; }
    }
    if (ply < 128) w.path_hashes[ply] = b.hash;

    bool survival = (w.search_mode == MODE_SURVIVAL);
    bool is_opp_turn = (b.side != w.root_side);
    bool chk = (known_in_check >= 0) ? (known_in_check != 0) : in_check(b, b.side);
    if (ply > 0 && b.halfmove >= 100) {
        if (!chk || has_any_legal_move(b)) return draw_score(w, b);
        return -MATE + ply;
    }
    int chk_ext_limit = (survival && !is_opp_turn) ? (max_root_depth + 6) : (max_root_depth + 4);
    if (chk && ply < chk_ext_limit) depth++;
    int safe_acc_ply = std::min(ply, MAX_PLY);
    if (ply > MAX_PLY) nnue_refresh_slot(w, safe_acc_ply, b);
    if (depth <= 0 || ply >= MAX_PLY) {
        return quiescence(w, b, alpha, beta, safe_acc_ply, 0, static_cast<int>(chk));
    }

    int alpha_orig = alpha;
    bool is_pv = (beta - alpha > 1);
    U64 tkey = b.hash ^ w.tt_salt;

    int tt_sc = 0, tt_dp = -1, tt_fl = 0;
    Move tt_move = 0;
    bool tt_hit = false;
    bool tt_entry_pv = false;
    if (!excluded_move) {
        tt_hit = tt_probe(tkey, tt_sc, tt_dp, tt_fl, tt_move, &tt_entry_pv);
        if (tt_hit && !is_pv && tt_dp >= depth) {
            int tts = tt_sc;
            if (tts > MATE - 100) tts -= ply;
            else if (tts < -MATE + 100) tts += ply;
            if (tt_fl == TT_EXACT) return tts;
            if (tt_fl == TT_LOWER && tts >= beta) return tts;
            if (tt_fl == TT_UPPER && tts <= alpha) return tts;
        }
    }
    bool tt_pv = is_pv || (tt_hit && tt_entry_pv);
    bool has_npm = (b.pieces[b.side][KNIGHT] | b.pieces[b.side][BISHOP] | b.pieces[b.side][ROOK] | b.pieces[b.side][QUEEN]) != 0ULL;

    int node_vol = 50;
    int raw_eval = chk ? -INF : evaluate(w, b, safe_acc_ply, is_pv ? -INF : alpha, is_pv ? INF : beta, &node_vol);
    int corr_val = chk ? 0 : get_correction(w, b, ply);
    int static_eval = chk ? -INF : (raw_eval + corr_val);
    if (ply < 128) w.eval_stack[ply] = static_eval;
    int eval = static_eval;
    if (!chk && tt_hit) {
        int tts_adj = tt_sc;
        if (tts_adj > MATE - 100) tts_adj -= ply;
        else if (tts_adj < -MATE + 100) tts_adj += ply;
        if (std::abs(tts_adj) < MATE - 200) {
            if (tt_fl == TT_EXACT || (tt_fl == TT_LOWER && tts_adj > eval) || (tt_fl == TT_UPPER && tts_adj < eval)) {
                eval = tts_adj;
            }
        }
    }
    bool vol_calm  = (!chk && node_vol < TP.vol_low_thresh);
    bool vol_sharp = (!chk && node_vol > TP.vol_high_thresh);

    bool improving = false;
    if (!chk) {
        if (ply >= 2 && w.eval_stack[ply - 2] > -INF + 1000) {
            improving = (static_eval > w.eval_stack[ply - 2]);
        } else if (ply >= 4 && w.eval_stack[ply - 4] > -INF + 1000) {
            improving = (static_eval > w.eval_stack[ply - 4]);
        }
    }

    // Hindsight LMR Adjustment
    if (!chk && !is_pv && !excluded_move && prior_r > 0 && ply >= 1 && w.eval_stack[ply - 1] > -INF + 1000) {
        int eval_sum = static_eval + w.eval_stack[ply - 1];
        if (prior_r >= 3 && eval_sum <= 0 && ply < max_root_depth * 2) {
            depth++;
        } else if (prior_r >= 2 && depth >= 2 && eval_sum > 85) {
            depth--;
        }
    }

    bool king_danger = survival && has_king_zone_threat(b, w.root_side);
    bool opp_promo_danger = survival && opp_has_promo_threat(b, w.root_side ^ 1);
    bool prev_tactical = prev_move && (move_is_capture(prev_move) || move_is_promo(prev_move));
    bool soft_threat = survival && (king_danger || opp_promo_danger || (is_opp_turn && prev_tactical));
    bool strict_threat = survival && (
        (opp_promo_danger && ply <= 6) ||
        (king_danger && ((is_opp_turn && ply <= 5) || ply <= 3)) ||
        (is_opp_turn && prev_tactical && ply <= 5)
    );

    // 1. Razoring
    if (!is_pv && !chk && !excluded_move && !strict_threat && depth <= 2 && std::abs(alpha) < MATE - 200) {
        int razor_margin = (survival && is_opp_turn ? TP.surv_razor_base : TP.razor_base) + TP.razor_depth_mul * depth;
        if (soft_threat) razor_margin += 55;
        if (tt_pv) razor_margin += 40;
        if (eval + razor_margin <= alpha) {
            int qsc = quiescence(w, b, alpha, alpha + 1, safe_acc_ply, 0, 0);
            if (qsc <= alpha) return qsc;
        }
    }

    // 2. Reverse Futility Pruning (RFP)
    int rfp_max_d = (survival && is_opp_turn) ? 2 : TP.rfp_max_depth;
    if (!is_pv && !chk && !excluded_move && !strict_threat && depth <= rfp_max_d && std::abs(beta) < MATE - 200) {
        int base_m = (survival && is_opp_turn) ? TP.surv_rfp_margin : TP.rfp_margin;
        int margin = base_m * depth - (improving ? TP.rfp_improving_sub * depth : 0);
        if (tt_pv) margin += 24 * depth;
        if (!has_npm) margin += 32;
        if (soft_threat && is_opp_turn) margin += 35;
        if (vol_calm && !soft_threat) margin = std::max(25, margin - TP.vol_rfp_bonus);
        else if (vol_sharp) margin += survival ? ((TP.vol_rfp_bonus * 3) / 2) : TP.vol_rfp_bonus;
        if (eval - margin >= beta) return eval - margin;
    }

    // 3. Null Move Pruning (NMP)
    int nmp_min_depth = (survival && is_opp_turn) ? 4 : 3;
    int nmp_beta_req = beta + ((soft_threat && is_opp_turn) ? 65 : (soft_threat ? 25 : 0));
    if (allow_null && !is_pv && !chk && !excluded_move && !strict_threat && b.halfmove < 96
        && depth >= nmp_min_depth && has_npm && eval >= nmp_beta_req) {
        Board null_b = b;
        make_null_move(null_b);
        tt_prefetch(null_b.hash ^ w.tt_salt);
        nnue_mark_lazy(w, ply + 1, &null_b, 0);
        if (ply < 128) {
            w.move_piece_stack[ply] = NONE;
            w.move_color_stack[ply] = static_cast<uint8_t>(b.side);
            w.move_to_stack[ply] = 0;
        }
        int R = TP.nmp_base_r + ((depth * 100) / TP.nmp_depth_div_x100) + std::min(3, (eval - beta) / TP.nmp_eval_div);
        if (survival && is_opp_turn) R = std::max(1, R - 1);
        int null_score = -alpha_beta(w, null_b, depth - 1 - R, -beta, -beta + 1, ply + 1, false, 0, 0, max_root_depth, !cut_node, double_exts, 0);
        if (time_up(w)) return 0;
        if (null_score >= beta) {
            if (null_score >= MATE - 200) null_score = beta;
            if (depth >= 12 && b.phase <= 6) {
                int v_sc = alpha_beta(w, b, depth - 1 - R, beta - 1, beta, ply, false, prev_move, 0, max_root_depth, false, double_exts, 0);
                if (time_up(w)) return 0;
                if (v_sc >= beta) return null_score;
            } else {
                return null_score;
            }
        }
    }

    // 4. ProbCut
    if (!is_pv && !chk && !excluded_move && !strict_threat && depth >= TP.probcut_min_depth && b.phase >= 2 && std::abs(beta) < MATE - 200) {
        int pc_beta = std::min(beta + TP.probcut_margin + (soft_threat ? 35 : 0) - (improving ? 35 : 0), MATE - 200);
        if (!(tt_hit && tt_dp >= depth - 3 && tt_fl == TT_UPPER && tt_sc < pc_beta)) {
            Move caps[128];
            int c_scores[128];
            int cap_n = generate_pseudo_moves_tpl<true>(b, caps);
            for (int i = 0; i < cap_n; ++i) {
                c_scores[i] = (caps[i] == tt_move) ? 2000000 : score_capture_inline(w, b, caps[i]);
            }
            for (int i = 0; i < cap_n; ++i) {
                pick_move(caps, c_scores, cap_n, i);
                Move m = caps[i];
                if (!see_ge(b, m, pc_beta - static_eval)) continue;
                Board next = b;
                if (!make_move(next, m)) continue;
                tt_prefetch(next.hash ^ w.tt_salt);
                nnue_mark_lazy(w, ply + 1, &next, m);
                if (ply < 128) {
                    w.move_piece_stack[ply] = static_cast<uint8_t>(b.piece_on[move_from(m)]);
                    w.move_color_stack[ply] = static_cast<uint8_t>(b.side);
                    w.move_to_stack[ply] = static_cast<uint8_t>(move_to(m));
                }
                int pc_sc = -quiescence(w, next, -pc_beta, -pc_beta + 1, ply + 1, 0);
                if (pc_sc >= pc_beta) {
                    pc_sc = -alpha_beta(w, next, depth - 4, -pc_beta, -pc_beta + 1, ply + 1, true, m, 0, max_root_depth, !cut_node, double_exts);
                }
                if (time_up(w)) return 0;
                if (pc_sc >= pc_beta) {
                    tt_store(tkey, static_cast<int16_t>(pc_sc), static_cast<int8_t>(depth - 3), TT_LOWER, m, tt_pv);
                    return pc_sc;
                }
            }
        }
    }

    // 5. Internal Iterative Reduction (IIR)
    if (ply > 0 && !chk && !excluded_move && !strict_threat && tt_move == 0 && depth >= 4) {
        depth--;
    }

    if (!excluded_move && ply + 1 < 130) w.cutoff_cnt[ply + 1] = 0;
    Move best_move = 0;
    int best_score = -INF;
    int legal_moves = 0;
    bool tt_tried_first = false;
    bool tt_is_cap = (tt_move != 0 && (move_is_capture(tt_move) || move_is_promo(tt_move)));

    if (!excluded_move && tt_move && is_pseudo_legal(b, tt_move)) {
        Board next_tt = b;
        if (make_move(next_tt, tt_move)) {
            tt_prefetch(next_tt.hash ^ w.tt_salt);
            tt_tried_first = true;
            legal_moves = 1;

            int ext = 0;
            if (depth >= TP.se_min_depth && tt_hit && tt_dp >= depth - 3 && tt_fl != TT_UPPER
                && std::abs(tt_sc) < MATE - 200 && ply < max_root_depth * 2) {
                int s_beta = std::max(-MATE + 200, tt_sc - depth * TP.se_depth_mul);
                int s_depth = (depth - 1) / 2;
                int saved_cc = (ply + 1 < 130) ? w.cutoff_cnt[ply + 1] : 0;
                int s_val = alpha_beta(w, b, s_depth, s_beta - 1, s_beta, ply, false, prev_move, tt_move, max_root_depth, cut_node, double_exts, static_cast<int>(chk));
                if (ply + 1 < 130) w.cutoff_cnt[ply + 1] = saved_cc;
                if (time_up(w)) return 0;
                if (s_val < s_beta) {
                    ext = 1;
                    if (!is_pv && s_val < s_beta - TP.se_double_margin && double_exts < TP.se_double_limit) {
                        ext = 2;
                    }
                } else if (s_beta >= beta) {
                    return s_beta;
                } else if ((tt_sc >= beta || cut_node) && !(survival && (is_opp_turn || king_danger || opp_promo_danger))) {
                    ext = -1;
                }
            }

            nnue_mark_lazy(w, ply + 1, &next_tt, tt_move);
            if (ply < 128) {
                w.move_piece_stack[ply] = static_cast<uint8_t>(b.piece_on[move_from(tt_move)]);
                w.move_color_stack[ply] = static_cast<uint8_t>(b.side);
                w.move_to_stack[ply] = static_cast<uint8_t>(move_to(tt_move));
            }
            if (ply + 1 < MAX_PV_PLY) w.pv_len[ply + 1] = 0;
            int child_dext = double_exts + (ext == 2 ? 1 : 0);
            int sc = -alpha_beta(w, next_tt, depth - 1 + ext, -beta, -alpha, ply + 1, true, tt_move, 0, max_root_depth, is_pv ? false : !cut_node, child_dext);
            if (time_up(w)) return 0;

            best_score = sc;
            best_move = tt_move;
            if (sc > alpha) {
                alpha = sc;
                if (ply < MAX_PV_PLY - 1) {
                    w.pv_table[ply][0] = tt_move;
                    int clen = std::min(w.pv_len[ply + 1], MAX_PV_PLY - 1 - ply);
                    for (int j = 0; j < clen; ++j) w.pv_table[ply][j + 1] = w.pv_table[ply + 1][j];
                    w.pv_len[ply] = 1 + clen;
                }
                if (alpha >= beta) {
                    if (!excluded_move && ply < 130) w.cutoff_cnt[ply]++;
                    int bonus = std::min(2000, std::max(64, depth * TP.hist_bonus_mul - TP.hist_bonus_sub));
                    if (!chk && static_eval <= alpha_orig) bonus = std::min(2200, bonus + depth * 50);
                    if (!move_is_capture(tt_move) && !move_is_promo(tt_move) && ply < 128) {
                        if (w.killers[ply][0] != tt_move) {
                            w.killers[ply][1] = w.killers[ply][0];
                            w.killers[ply][0] = tt_move;
                        }
                        if (prev_move) w.counter_moves[b.side][move_from(prev_move)][move_to(prev_move)] = tt_move;
                        update_history(w, b.side, move_from(tt_move), move_to(tt_move), bonus);
                        update_cont_history(w, b.piece_on[move_from(tt_move)], move_to(tt_move), ply, bonus);
                    } else if (move_is_capture(tt_move)) {
                        int victim = (move_flags(tt_move) == 5) ? PAWN : b.piece_on[move_to(tt_move)];
                        update_cap_history(w, b.side, b.piece_on[move_from(tt_move)], move_to(tt_move), victim, bonus);
                    }
                    int16_t store_sc = static_cast<int16_t>(best_score);
                    if (store_sc > MATE - 100) store_sc += ply;
                    else if (store_sc < -MATE + 100) store_sc -= ply;
                    tt_store(tkey, store_sc, static_cast<int8_t>(depth), TT_LOWER, tt_move, tt_pv);
                    if (!chk && !move_is_capture(tt_move) && !move_is_promo(tt_move)
                        && std::abs(best_score) < MATE - 200 && best_score > static_eval) {
                        update_correction(w, b, raw_eval, best_score, depth, ply);
                    }
                    return best_score;
                }
            }
        }
    }

    Move counter_m = prev_move ? w.counter_moves[b.side][move_from(prev_move)][move_to(prev_move)] : 0;

    // 6. Multi-Cut Pruning
    if (cut_node && !is_pv && !chk && !excluded_move && !strict_threat
        && depth >= TP.multicut_min_depth && b.phase >= 4
        && static_eval >= beta - 25 && std::abs(beta) < MATE - 200
        && (!tt_hit || tt_sc >= beta)) {
        Move mc_moves[256];
        int mc_scores[256];
        int mc_n = generate_pseudo_moves_tpl<false>(b, mc_moves);
        U64 mc_opp_pa = all_pawn_attacks(b.pieces[b.side ^ 1][PAWN], b.side ^ 1);
        ContHistPtrs mc_cp = resolve_cont_ptrs(w, ply);
        for (int i = 0; i < mc_n; ++i) {
            if (tt_tried_first && mc_moves[i] == tt_move) mc_scores[i] = -2000000;
            else mc_scores[i] = score_move_fast(w, b, mc_moves[i], tt_move, counter_m, ply, mc_opp_pa, &mc_cp);
        }
        int mc_tried = 0, mc_cuts = 0;
        int mc_depth = std::max(1, depth - 1 - TP.multicut_r);
        for (int i = 0; i < mc_n && mc_tried < TP.multicut_m; ++i) {
            pick_move(mc_moves, mc_scores, mc_n, i);
            if (mc_scores[i] <= -1900000) continue;
            Move m = mc_moves[i];
            Board next = b;
            if (!make_move(next, m)) continue;
            mc_tried++;
            tt_prefetch(next.hash ^ w.tt_salt);
            nnue_mark_lazy(w, ply + 1, &next, m);
            if (ply < 128) {
                w.move_piece_stack[ply] = static_cast<uint8_t>(b.piece_on[move_from(m)]);
                w.move_color_stack[ply] = static_cast<uint8_t>(b.side);
                w.move_to_stack[ply] = static_cast<uint8_t>(move_to(m));
            }
            int mc_sc = -alpha_beta(w, next, mc_depth, -beta, -beta + 1, ply + 1, true, m, 0, max_root_depth, !cut_node, double_exts);
            if (time_up(w)) return 0;
            if (mc_sc >= beta && ++mc_cuts >= TP.multicut_c) {
                return beta;
            }
        }
    }

    // Staged Move Ordering
    Move cap_moves[128], bad_caps[128], q_moves[256];
    int cap_scores[128], bad_scores[128], q_scores[256], q_hists[256];
    Move quiets_searched[256];
    Move caps_searched[128];
    int quiet_count = 0, cap_count = 0;
    int cap_n = 0, cap_idx = 0, bad_cap_n = 0, bad_idx = 0, q_n = 0, q_idx = 0;

    Move killer_cands[3] = {
        (ply < 128) ? w.killers[ply][0] : static_cast<Move>(0),
        (ply < 128) ? w.killers[ply][1] : static_cast<Move>(0),
        counter_m
    };
    static constexpr int KILLER_SC[3] = { 90000, 85000, 80000 };
    Move tried_k[3] = { 0, 0, 0 };
    int tried_k_n = 0;
    int k_idx = 0;

    U64 opp_pawn_att = 0ULL;
    bool have_quiet_ctx = false;
    ContHistPtrs ch_ptrs = { nullptr, nullptr, nullptr };
    U64 our_kzone_ab = (survival && is_opp_turn) ? get_king_zone(b, w.root_side) : 0ULL;
    int lmp_limit = (TP.lmp_base + depth * depth) / (improving ? 1 : 2);
    if (survival && (soft_threat || vol_sharp)) lmp_limit += is_opp_turn ? 3 : 1;
    int fut_margin = TP.futility_base + TP.futility_mul * depth - (!improving ? (20 + 15 * depth) : 0);
    if (soft_threat) fut_margin += is_opp_turn ? 55 : 25;
    if (vol_calm && !soft_threat) fut_margin = std::max(35, fut_margin - TP.vol_fut_bonus);
    else if (vol_sharp) fut_margin += survival ? ((TP.vol_fut_bonus * 3) / 2) : TP.vol_fut_bonus;
    bool surv_safe_skip = !survival || (!is_opp_turn && !(opp_promo_danger && ply <= 5) && !(king_danger && ply <= 3));
    bool has_promo_pawn = (b.pieces[b.side][PAWN] & ((b.side == WHITE) ? 0x00FF000000000000ULL : 0x000000000000FF00ULL)) != 0ULL;

    enum { ST_CAP_GEN = 0, ST_GOOD_CAPS = 1, ST_KILLERS = 2, ST_QUIET_GEN = 3, ST_QUIETS = 4, ST_BAD_CAPS = 5 };
    int stage = ST_CAP_GEN;

    bool have_pin_info = false;
    int us_ksq = -1;
    U64 pinned = 0ULL;
    bool double_chk = false;
    U64 evade_mask = ~0ULL;

    bool have_chk_info = false;
    int opp_ksq = -1;
    U64 dc_cands = 0ULL;
    U64 chk_sq[6] = {};

    while (true) {
        Move m = 0;
        int m_score = 0;
        int m_hist = 0;
        bool has_m_hist = false;

        if (stage == ST_CAP_GEN) {
            int raw_c = generate_pseudo_moves_tpl<true>(b, cap_moves);
            cap_n = 0;
            for (int i = 0; i < raw_c; ++i) {
                Move cm = cap_moves[i];
                if (cm == excluded_move || (tt_tried_first && cm == tt_move)) continue;
                cap_moves[cap_n] = cm;
                cap_scores[cap_n] = score_capture_inline(w, b, cm);
                cap_n++;
            }
            stage = ST_GOOD_CAPS;
        }
        if (stage == ST_GOOD_CAPS) {
            bool got = false;
            while (cap_idx < cap_n) {
                pick_move(cap_moves, cap_scores, cap_n, cap_idx);
                Move cm = cap_moves[cap_idx];
                int cs = cap_scores[cap_idx];
                cap_idx++;
                if (move_is_capture(cm)) {
                    int cf = move_from(cm), ct = move_to(cm);
                    int cp = b.piece_on[cf];
                    int cv = (move_flags(cm) == 5) ? PAWN : b.piece_on[ct];
                    if (SEE_VALUE[cp] > SEE_VALUE[cv] && !see_ge(b, cm, -15)) {
                        bad_caps[bad_cap_n] = cm;
                        bad_scores[bad_cap_n] = -50000 + (SEE_VALUE[cv] * 12 - SEE_VALUE[cp]);
                        bad_cap_n++;
                        continue;
                    }
                }
                m = cm;
                m_score = cs;
                got = true;
                break;
            }
            if (!got) stage = chk ? ST_QUIET_GEN : ST_KILLERS;
        }
        if (!m && stage == ST_KILLERS) {
            bool got = false;
            while (k_idx < 3) {
                Move km = killer_cands[k_idx];
                int ks = KILLER_SC[k_idx];
                k_idx++;
                if (!km || km == excluded_move || (tt_tried_first && km == tt_move)) continue;
                if (move_is_capture(km) || move_is_promo(km)) continue;
                bool dup = false;
                for (int t = 0; t < tried_k_n; ++t) if (tried_k[t] == km) { dup = true; break; }
                if (dup || !is_pseudo_legal(b, km)) continue;
                tried_k[tried_k_n++] = km;
                m = km;
                m_score = ks;
                got = true;
                break;
            }
            if (!got) stage = ST_QUIET_GEN;
        }
        if (!m && stage == ST_QUIET_GEN) {
            if (surv_safe_skip && !has_promo_pawn && !is_pv && ply > 1 && !chk) {
                bool skip_fut = (depth <= 4 && legal_moves >= 4 && std::abs(alpha) < MATE - 200 && static_eval + fut_margin <= alpha);
                bool skip_lmp = (depth <= 6 && best_score > -MATE + 200 && legal_moves >= lmp_limit);
                if (skip_fut || skip_lmp) stage = ST_BAD_CAPS;
            }
            if (stage == ST_QUIET_GEN) {
                int raw_q = generate_quiet_moves(b, q_moves);
                opp_pawn_att = all_pawn_attacks(b.pieces[b.side ^ 1][PAWN], b.side ^ 1);
                ch_ptrs = resolve_cont_ptrs(w, ply);
                have_quiet_ctx = true;
                q_n = 0;
                int sd = b.side;
                for (int i = 0; i < raw_q; ++i) {
                    Move qm = q_moves[i];
                    if (qm == excluded_move || (tt_tried_first && qm == tt_move)) continue;
                    bool dup = false;
                    for (int t = 0; t < tried_k_n; ++t) if (tried_k[t] == qm) { dup = true; break; }
                    if (dup) continue;
                    int qf = move_from(qm), qt = move_to(qm), qfl = move_flags(qm);
                    int qp = b.piece_on[qf];
                    int qs = 0, qh = 0;
                    if (qfl & 8) {
                        qs = 800000 + move_promo_piece(qm) * 10000;
                    } else {
                        if (qp >= KNIGHT && qp <= QUEEN) {
                            if (opp_pawn_att & (1ULL << qt)) qs -= 4500;
                            else if (opp_pawn_att & (1ULL << qf)) qs += 4000;
                        }
                        qh = get_quiet_history_ptrs(w, sd, qp, qf, qt, ch_ptrs);
                        qs += qh + (MG_PST[sd][qp][qt] - MG_PST[sd][qp][qf]) * 8;
                    }
                    q_moves[q_n] = qm;
                    q_scores[q_n] = qs;
                    q_hists[q_n] = qh;
                    q_n++;
                }
                stage = ST_QUIETS;
            }
        }
        if (!m && stage == ST_QUIETS) {
            if (q_idx >= q_n) {
                stage = ST_BAD_CAPS;
            } else {
                if (surv_safe_skip && !has_promo_pawn && !is_pv && ply > 1 && !chk) {
                    bool skip_fut = (depth <= 4 && legal_moves >= 4 && std::abs(alpha) < MATE - 200 && static_eval + fut_margin <= alpha);
                    bool skip_lmp = (depth <= 6 && best_score > -MATE + 200 && legal_moves >= lmp_limit);
                    if (skip_fut || skip_lmp) stage = ST_BAD_CAPS;
                }
                if (stage == ST_QUIETS) {
                    pick_move_with_hist(q_moves, q_scores, q_hists, q_n, q_idx);
                    m = q_moves[q_idx];
                    m_score = q_scores[q_idx];
                    m_hist = q_hists[q_idx];
                    has_m_hist = true;
                    q_idx++;
                }
            }
        }
        if (!m && stage == ST_BAD_CAPS) {
            if (bad_idx >= bad_cap_n) break;
            pick_move(bad_caps, bad_scores, bad_cap_n, bad_idx);
            m = bad_caps[bad_idx];
            m_score = bad_scores[bad_idx];
            bad_idx++;
        }
        if (!m) break;

        bool is_cap = move_is_capture(m);
        bool is_prm = move_is_promo(m);
        int m_from = move_from(m);
        int m_to = move_to(m);
        int m_piece = b.piece_on[m_from];

        bool block_quiet_prune = false;
        if (survival) {
            if ((opp_promo_danger && ply <= 5) || (king_danger && ((is_opp_turn && ply <= 5) || ply <= 3))) {
                block_quiet_prune = true;
            } else if (is_opp_turn) {
                if (our_kzone_ab & (1ULL << m_to)) block_quiet_prune = true;
                else if (m_piece == PAWN) {
                    int tr = m_to >> 3;
                    if ((b.side == WHITE && tr >= 5) || (b.side == BLACK && tr <= 2)) block_quiet_prune = true;
                }
            }
        }

        int lmr_r_est = (depth >= 3 && legal_moves >= 2) ? (LMR_TABLE[std::min(depth, 63)][std::min(legal_moves, 63)] >> 10) : 0;
        int lmr_d = std::max(0, depth - 1 - lmr_r_est);

        if (!block_quiet_prune && !is_pv && ply > 1 && !chk && !is_cap && !is_prm && depth <= 9 && lmr_d <= 6
            && legal_moves >= 4 && std::abs(alpha) < MATE - 200) {
            int lmr_fut_m = TP.futility_base + TP.futility_mul * (lmr_d + 1) - (!improving ? (20 + 15 * (lmr_d + 1)) : 0);
            if (tt_pv) lmr_fut_m += 45;
            if (soft_threat) lmr_fut_m += is_opp_turn ? 55 : 25;
            if (static_eval + lmr_fut_m <= alpha && m_score < 70000) continue;
        }
        if (!block_quiet_prune && !is_pv && ply > 1 && !chk && !is_cap && !is_prm && depth <= 6 && best_score > -MATE + 200
            && legal_moves >= lmp_limit && m_score < 70000) {
            continue;
        }
        if (!block_quiet_prune && !is_pv && ply > 1 && !chk && !is_cap && !is_prm && lmr_d <= 4 && depth <= 7
            && best_score > -MATE + 200 && legal_moves >= 3 && m_score < 70000 && has_m_hist) {
            int hist_prune_lim = -(improving ? 2400 : 1600) * (lmr_d + 1);
            if (m_hist < hist_prune_lim) continue;
        }
        bool surv_block_see = survival && is_opp_turn && (ply <= 3 || ((our_kzone_ab & (1ULL << m_to)) != 0ULL));
        if (!block_quiet_prune && !surv_block_see && !is_pv && ply > 1 && !chk && !is_prm
            && best_score > -MATE + 200 && legal_moves >= 3) {
            if (is_cap) {
                int victim = (move_flags(m) == 5) ? PAWN : b.piece_on[m_to];
                if (depth <= 7 && SEE_VALUE[m_piece] > SEE_VALUE[victim] && !see_ge(b, m, -TP.see_cap_mul * depth)) continue;
            } else if (lmr_d <= 5 && depth <= 8 && m_score < 70000 && !(m_piece == PAWN && lmr_d >= 2)) {
                int q_see_thresh = -((TP.see_quiet_mul >> 1) * (lmr_d + 1) * (lmr_d + 1));
                if ((opp_pawn_att & (1ULL << m_to)) || lmr_d <= 3) {
                    if (!see_ge(b, m, q_see_thresh)) continue;
                }
            }
        }

        if (!have_pin_info) {
            have_pin_info = true;
            U64 kbb = b.pieces[b.side][KING];
            us_ksq = kbb ? __builtin_ctzll(kbb) : -1;
            if (us_ksq >= 0) {
                pinned = slider_blockers(b, us_ksq, b.side ^ 1) & b.occ[b.side];
                if (chk) {
                    U64 checkers = checkers_to_king(b, b.side, us_ksq);
                    double_chk = (checkers & (checkers - 1)) != 0ULL;
                    evade_mask = (!double_chk && checkers) ? (BETWEEN_BB[us_ksq][__builtin_ctzll(checkers)] | checkers) : 0ULL;
                }
            }
        }

        int m_fl = move_flags(m);
        Board next;
        if (m_fl == 5 || us_ksq < 0) {
            next = b;
            if (!make_move(next, m)) continue;
        } else {
            if (m_piece == KING) {
                if (m_fl != 2 && m_fl != 3 && is_square_attacked_occ(b, m_to, b.side ^ 1, b.all_occ ^ (1ULL << m_from))) continue;
            } else {
                if (double_chk) continue;
                if (chk && !(evade_mask & (1ULL << m_to))) continue;
                if ((pinned & (1ULL << m_from)) && !(LINE_BB[us_ksq][m_from] & (1ULL << m_to))) continue;
            }
            next = b;
            make_move_unchecked(next, m);
        }
        tt_prefetch(next.hash ^ w.tt_salt);
        legal_moves++;

        if (!is_cap && !is_prm) {
            if (quiet_count < 256) quiets_searched[quiet_count++] = m;
        } else if (is_cap && cap_count < 128) {
            caps_searched[cap_count++] = m;
        }

        nnue_mark_lazy(w, ply + 1, &next, m);
        if (ply < 128) {
            w.move_piece_stack[ply] = static_cast<uint8_t>(m_piece);
            w.move_color_stack[ply] = static_cast<uint8_t>(b.side);
            w.move_to_stack[ply] = static_cast<uint8_t>(m_to);
        }

        int score;
        if (legal_moves == 1) {
            if (!excluded_move && ply + 1 < MAX_PV_PLY) w.pv_len[ply + 1] = 0;
            score = -alpha_beta(w, next, depth - 1, -beta, -alpha, ply + 1, true, m, 0, max_root_depth, is_pv ? false : !cut_node, double_exts);
        } else {
            if (!have_chk_info) {
                have_chk_info = true;
                int opp = b.side ^ 1;
                U64 okbb = b.pieces[opp][KING];
                opp_ksq = okbb ? __builtin_ctzll(okbb) : -1;
                if (opp_ksq >= 0) {
                    U64 occ = b.all_occ;
                    chk_sq[PAWN]   = PAWN_ATTACKS[opp][opp_ksq];
                    chk_sq[KNIGHT] = KNIGHT_ATTACKS[opp_ksq];
                    chk_sq[BISHOP] = bishop_attacks(opp_ksq, occ);
                    chk_sq[ROOK]   = rook_attacks(opp_ksq, occ);
                    chk_sq[QUEEN]  = chk_sq[BISHOP] | chk_sq[ROOK];
                    chk_sq[KING]   = 0ULL;
                    dc_cands = slider_blockers(b, opp_ksq, b.side) & b.occ[b.side];
                }
            }
            bool gives_chk;
            if (m_fl == 2 || m_fl == 3 || m_fl == 5 || (m_fl & 8) || opp_ksq < 0) {
                gives_chk = in_check(next, next.side);
            } else {
                gives_chk = ((chk_sq[m_piece] & (1ULL << m_to)) != 0ULL) ||
                            (((dc_cands & (1ULL << m_from)) != 0ULL) && !(LINE_BB[opp_ksq][m_from] & (1ULL << m_to)));
            }
            int R = 0;
            bool opp_king_threat = survival && is_opp_turn && ply <= 4 && move_threatens_king_zone(next, m, w.root_side);
            bool opp_tactical_branch = survival && is_opp_turn && (gives_chk || is_prm || (is_cap && (m_score >= 0 || ply <= 3)) || opp_king_threat);

            int lmr_min_moves = is_pv ? 3 : 2;
            if (!opp_tactical_branch && depth >= 3 && legal_moves >= lmr_min_moves && !chk && !gives_chk) {
                if (!is_cap && !is_prm) {
                    int r_fp = LMR_TABLE[std::min(depth, 63)][std::min(legal_moves, 63)];
                    if (tt_pv || ply <= 1) r_fp -= 1024;
                    if (!improving) r_fp += TP.lmr_not_impr_fp;
                    if (cut_node && !tt_pv) r_fp += 1024;
                    if (tt_is_cap) r_fp += TP.lmr_ttcap_fp;
                    if (ply + 1 < 130 && w.cutoff_cnt[ply + 1] > 3) r_fp += 1024;
                    if (m_score >= 75000) r_fp -= 1024;
                    if (have_quiet_ctx && m_piece >= KNIGHT && m_piece <= QUEEN && (opp_pawn_att & (1ULL << m_from))) r_fp -= 768;
                    int h_sc = has_m_hist ? m_hist : get_quiet_history_ptrs(w, b.side, m_piece, m_from, m_to, have_quiet_ctx ? ch_ptrs : resolve_cont_ptrs(w, ply));
                    r_fp -= std::max(-3072, std::min(3072, (h_sc * 1024) / TP.lmr_hist_div));
                    if (std::abs(corr_val) > 110) r_fp -= 512;
                    int safety_r_save = 0;
                    if (survival && (king_danger || opp_promo_danger)) {
                        if ((is_opp_turn && ply <= 6) || (ply <= 3 && depth >= 4)) safety_r_save = 1024;
                    }
                    if (vol_calm && !strict_threat) r_fp += 448;
                    else if (vol_sharp) safety_r_save = std::max(safety_r_save, 768);
                    r_fp -= safety_r_save;
                    R = (r_fp > 0) ? (r_fp >> 10) : 0;
                    R = std::max(0, std::min(depth - 2, R));
                } else if (is_cap && !is_prm && !is_pv && ply > 1 && !(survival && strict_threat)) {
                    int victim = (move_flags(m) == 5) ? PAWN : b.piece_on[m_to];
                    int ch_sc = (m_piece < 6 && victim < 6) ? static_cast<int>(w.cap_history[b.side][m_piece][m_to][victim]) : 0;
                    if (m_score < 0) {
                        int cr_fp = 1024 + (!improving ? 768 : 0) - std::max(-1024, std::min(1024, (ch_sc * 1024) / 5000));
                        if (std::abs(corr_val) > 110) cr_fp -= 384;
                        R = (cr_fp > 0) ? (cr_fp >> 10) : 0;
                        R = std::max(0, std::min(depth - 2, R));
                    } else if (depth >= 4 && legal_moves >= 4 && ch_sc < -2500) {
                        R = 1;
                    }
                }
            }
            int new_depth = depth - 1;
            if (!excluded_move && ply + 1 < MAX_PV_PLY) w.pv_len[ply + 1] = 0;
            score = -alpha_beta(w, next, new_depth - R, -alpha - 1, -alpha, ply + 1, true, m, 0, max_root_depth, true, double_exts, static_cast<int>(gives_chk), R);
            if (score > alpha && R > 0) {
                int re_depth = new_depth;
                if (best_score > -MATE + 200 && best_score < MATE - 200) {
                    bool do_deeper    = (score > best_score + 40 + 2 * new_depth) && (ply < max_root_depth * 2);
                    bool do_shallower = (score < best_score + new_depth);
                    re_depth += static_cast<int>(do_deeper) - static_cast<int>(do_shallower);
                }
                if (re_depth > new_depth - R) {
                    if (!excluded_move && ply + 1 < MAX_PV_PLY) w.pv_len[ply + 1] = 0;
                    score = -alpha_beta(w, next, re_depth, -alpha - 1, -alpha, ply + 1, true, m, 0, max_root_depth, !cut_node, double_exts, static_cast<int>(gives_chk));
                }
            }
            if (score > alpha && score < beta) {
                if (!excluded_move && ply + 1 < MAX_PV_PLY) w.pv_len[ply + 1] = 0;
                score = -alpha_beta(w, next, new_depth, -beta, -alpha, ply + 1, true, m, 0, max_root_depth, false, double_exts, static_cast<int>(gives_chk));
            }
        }
        if (time_up(w)) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;
        }
        if (score > alpha) {
            alpha = score;
            if (!excluded_move && ply < MAX_PV_PLY - 1) {
                w.pv_table[ply][0] = m;
                int clen = std::min(w.pv_len[ply + 1], MAX_PV_PLY - 1 - ply);
                for (int j = 0; j < clen; ++j) w.pv_table[ply][j + 1] = w.pv_table[ply + 1][j];
                w.pv_len[ply] = 1 + clen;
            }
            if (alpha >= beta) {
                if (!excluded_move && ply < 130) w.cutoff_cnt[ply]++;
                int bonus = std::min(2000, std::max(64, depth * TP.hist_bonus_mul - TP.hist_bonus_sub));
                if (!chk && static_eval <= alpha_orig) bonus = std::min(2200, bonus + depth * 50);
                if (!is_cap && !is_prm && ply < 128) {
                    if (w.killers[ply][0] != m) {
                        w.killers[ply][1] = w.killers[ply][0];
                        w.killers[ply][0] = m;
                    }
                    if (prev_move) w.counter_moves[b.side][move_from(prev_move)][move_to(prev_move)] = m;
                    update_history(w, b.side, m_from, m_to, bonus);
                    update_cont_history(w, m_piece, m_to, ply, bonus);
                    for (int q = 0; q < quiet_count - 1; ++q) {
                        Move qm = quiets_searched[q];
                        int qf = move_from(qm), qt = move_to(qm);
                        update_history(w, b.side, qf, qt, -bonus);
                        update_cont_history(w, b.piece_on[qf], qt, ply, -bonus);
                    }
                } else if (is_cap) {
                    int victim = (move_flags(m) == 5) ? PAWN : b.piece_on[m_to];
                    update_cap_history(w, b.side, m_piece, m_to, victim, bonus);
                }
                for (int ci = 0; ci < cap_count; ++ci) {
                    Move cm = caps_searched[ci];
                    if (cm == m) continue;
                    int cf = move_from(cm), ct = move_to(cm);
                    int cv = (move_flags(cm) == 5) ? PAWN : b.piece_on[ct];
                    update_cap_history(w, b.side, b.piece_on[cf], ct, cv, -bonus);
                }
                break;
            }
        }
    }

    if (legal_moves == 0) {
        if (excluded_move) return alpha;
        return chk ? (-MATE + ply) : draw_score(w, b);
    }

    if (!excluded_move) {
        int16_t store_score = static_cast<int16_t>(best_score);
        if (store_score > MATE - 100) store_score += ply;
        else if (store_score < -MATE + 100) store_score -= ply;
        uint8_t bound = (best_score <= alpha_orig) ? TT_UPPER : ((best_score >= beta) ? TT_LOWER : TT_EXACT);
        tt_store(tkey, store_score, static_cast<int8_t>(depth), bound, best_move, tt_pv);

        if (!chk && std::abs(best_score) < MATE - 200
            && (!best_move || (!move_is_capture(best_move) && !move_is_promo(best_move)))
            && !(bound == TT_LOWER && best_score <= static_eval)
            && !(bound == TT_UPPER && best_score >= static_eval)) {
            update_correction(w, b, raw_eval, best_score, depth, ply);
        }
    }

    return best_score;
}

static void emit_uci_depth_info(
    const SearchWorker *w, int depth, int score_cp,
    const Move *pv, int pv_len, const SearchControl &ctrl
) {
    if (!ctrl.io_mtx) return;
    long long tot_nodes = 0;
    int max_sd = w->seldepth;
    int nt = std::max(1, ctrl.active_threads);
    for (int t = 0; t < nt; ++t) {
        if (WORKERS[t]) {
            tot_nodes += __atomic_load_n(&WORKERS[t]->nodes, __ATOMIC_RELAXED);
            int sd = __atomic_load_n(&WORKERS[t]->seldepth, __ATOMIC_RELAXED);
            if (sd > max_sd) max_sd = sd;
        }
    }
    if (max_sd < depth) max_sd = depth;
    long long el_ms = std::max(1LL, now_ms() - ctrl.go_start_ms);
    long long nps = (tot_nodes * 1000LL) / el_ms;
    int hf = tt_hashfull();

    std::string pv_str;
    for (int i = 0; i < pv_len; ++i) {
        if (i > 0) pv_str.push_back(' ');
        pv_str += move_to_uci(pv[i]);
    }
    if (pv_str.empty() && w->root_pv_move) pv_str = move_to_uci(w->root_pv_move);

    std::lock_guard<std::mutex> lk(*ctrl.io_mtx);
    if (std::abs(score_cp) >= MATE - 200) {
        int plies = std::max(1, MATE - std::abs(score_cp));
        int m_moves = (plies + 1) / 2;
        if (score_cp < 0) m_moves = -m_moves;
        std::printf("info depth %d seldepth %d score mate %d nodes %lld nps %lld hashfull %d time %lld pv %s\n",
                    depth, max_sd, m_moves, tot_nodes, nps, hf, el_ms, pv_str.c_str());
    } else {
        std::printf("info depth %d seldepth %d score cp %d nodes %lld nps %lld hashfull %d time %lld pv %s\n",
                    depth, max_sd, score_cp, tot_nodes, nps, hf, el_ms, pv_str.c_str());
    }
    std::fflush(stdout);
}

void worker_search_loop(
    SearchWorker *w, Board root, int num_moves,
    const Move *matched_moves, int max_depth, int movetime_ms,
    const SearchControl *ctrl
) {
    w->nodes = 0;
    w->seldepth = 0;
    w->completed_depth = 0;
    w->best_idx = 0;
    w->best_total_score = -INF;
    w->best_raw_score = -INF;
    w->root_pv_move = 0;
    w->root_ponder_move = 0;
    w->root_pv_len = 0;
    w->root_phase = std::min(24, root.phase);
    w->root_queens = bit_count(root.pieces[WHITE][QUEEN] | root.pieces[BLACK][QUEEN]);
    w->root_opp_queens = bit_count(root.pieces[root.side ^ 1][QUEEN]);
    w->root_opp_rooks = bit_count(root.pieces[root.side ^ 1][ROOK]);
    w->path_hashes[0] = root.hash;
    w->eval_stack[0] = w->root_static_eval;
    for (int p = 0; p < MAX_PV_PLY; ++p) w->pv_len[p] = 0;
    for (int p = 0; p < 128; ++p) w->move_piece_stack[p] = NONE;

    nnue_refresh_slot(*w, 0, root);
    w->acc_move[0] = 0;

    for (int c = 0; c < 2; ++c)
        for (int f = 0; f < 64; ++f)
            for (int t = 0; t < 64; ++t)
                w->history[c][f][t] = (w->history[c][f][t] * 3) >> 2;
    for (int c = 0; c < 2; ++c)
        for (int p = 0; p < 6; ++p)
            for (int t = 0; t < 64; ++t)
                for (int v = 0; v < 6; ++v)
                    w->cap_history[c][p][t][v] = static_cast<int16_t>((static_cast<int>(w->cap_history[c][p][t][v]) * 3) >> 2);

    int order_idx[256];
    for (int i = 0; i < num_moves; ++i) {
        order_idx[i] = i;
        w->root_scores[i] = (w->tid > 0) ? ((i * 7 + w->tid * 3) & 3) : 0;
    }

    int prev_best_raw = 0;
    int prev_best_move_idx = -1;
    int bm_stability = 0;
    long long root_move_nodes[256] = {};
    long long total_root_nodes = 0;
    long long start_ms = now_ms();
    bool panic_extended = false;
    static constexpr double STAB_SCALE[7] = { 1.25, 1.08, 1.00, 0.93, 0.87, 0.81, 0.78 };

    for (int d = 1; d <= max_depth; ++d) {
        if (time_up(*w)) break;

        if (w->tid > 0 && d >= 4 && d < max_depth && !w->use_local_stop) {
            int cycle_mod = 2 + ((w->tid - 1) & 1);
            if ((d + w->tid) % cycle_mod == 0) continue;
        }

        for (int i = 0; i < num_moves; ++i) {
            for (int j = i + 1; j < num_moves; ++j) {
                if (w->root_scores[order_idx[j]] > w->root_scores[order_idx[i]]) {
                    std::swap(order_idx[i], order_idx[j]);
                }
            }
        }

        int iter_scores[256];
        for (int i = 0; i < num_moves; ++i) iter_scores[i] = w->root_scores[i];

        int best_total_at_d = -INF;
        int best_raw_at_d = -INF;
        int best_idx_at_d = 0;
        Move best_pv_at_d[MAX_PV_PLY];
        int  best_pv_len_at_d = 0;
        bool aborted = false;

        for (int k = 0; k < num_moves; ++k) {
            int i = order_idx[k];
            Move m = matched_moves[i];
            if (!m) { iter_scores[i] = -MATE; continue; }
            Board next = root;
            if (!make_move(next, m)) { iter_scores[i] = -MATE; continue; }
            tt_prefetch(next.hash ^ w->tt_salt);
            nnue_mark_lazy(*w, 1, &next, m);
            w->move_piece_stack[0] = static_cast<uint8_t>(root.piece_on[move_from(m)]);
            w->move_color_stack[0] = static_cast<uint8_t>(root.side);
            w->move_to_stack[0] = static_cast<uint8_t>(move_to(m));

            long long nodes_before_m = w->nodes;
            int raw_cp;
            int floor_raw = (best_total_at_d > -MATE + 500) ? best_total_at_d : -INF;
            w->pv_len[1] = 0;
            if (k == 0 || floor_raw <= -MATE + 500) {
                if (d >= 5 && std::abs(prev_best_raw) < MATE - 500) {
                    int delta = TP.asp_init_delta + (w->tid & 3) * 4;
                    int asp_a = std::max(-INF, prev_best_raw - delta);
                    int asp_b = std::min(INF, prev_best_raw + delta);
                    int fail_high_cnt = 0;
                    while (true) {
                        w->pv_len[1] = 0;
                        int asp_d = std::max(1, d - 1 - std::min(fail_high_cnt, 2));
                        raw_cp = -alpha_beta(*w, next, asp_d, -asp_b, -asp_a, 1, true, m, 0, max_depth, false, 0);
                        if (time_up(*w)) break;
                        if (raw_cp <= asp_a) {
                            asp_b = (asp_a + asp_b) / 2;
                            asp_a = (delta > 350) ? -INF : std::max(-INF, asp_a - delta);
                            fail_high_cnt = 0;
                        } else if (raw_cp >= asp_b) {
                            asp_b = (delta > 350) ? INF : std::min(INF, asp_b + delta);
                            fail_high_cnt++;
                        } else {
                            break;
                        }
                        delta += delta / 2;
                    }
                } else {
                    w->pv_len[1] = 0;
                    raw_cp = -alpha_beta(*w, next, d - 1, -INF, INF, 1, true, m, 0, max_depth, false, 0);
                }
            } else {
                w->pv_len[1] = 0;
                int root_r = (d >= 6 && k >= 4 && !move_is_capture(m) && !move_is_promo(m)) ? 1 : 0;
                raw_cp = -alpha_beta(*w, next, d - 1 - root_r, -floor_raw - 1, -floor_raw, 1, true, m, 0, max_depth, true, 0);
                if (!time_up(*w) && root_r > 0 && raw_cp > floor_raw) {
                    w->pv_len[1] = 0;
                    raw_cp = -alpha_beta(*w, next, d - 1, -floor_raw - 1, -floor_raw, 1, true, m, 0, max_depth, true, 0);
                }
                if (!time_up(*w) && raw_cp > floor_raw) {
                    w->pv_len[1] = 0;
                    raw_cp = -alpha_beta(*w, next, d - 1, -INF, -floor_raw, 1, true, m, 0, max_depth, false, 0);
                } else if (!time_up(*w) && raw_cp >= best_total_at_d) {
                    raw_cp = best_total_at_d - 1;
                }
            }
            long long nodes_spent_m = w->nodes - nodes_before_m;
            root_move_nodes[i] += nodes_spent_m;
            total_root_nodes += nodes_spent_m;

            if (time_up(*w) && w->completed_depth > 0) {
                aborted = true;
                break;
            }

            iter_scores[i] = raw_cp;
            if (raw_cp > best_total_at_d) {
                best_total_at_d = raw_cp;
                best_raw_at_d = raw_cp;
                best_idx_at_d = i;
                best_pv_at_d[0] = m;
                int clen = std::min(w->pv_len[1], MAX_PV_PLY - 1);
                for (int j = 0; j < clen; ++j) best_pv_at_d[1 + j] = w->pv_table[1][j];
                best_pv_len_at_d = 1 + clen;
            }
        }

        if (!aborted) {
            for (int i = 0; i < num_moves; ++i) w->root_scores[i] = iter_scores[i];
            w->completed_depth = d;
            w->best_idx = best_idx_at_d;
            w->best_total_score = best_total_at_d;
            w->best_raw_score = best_raw_at_d;
            w->root_pv_len = best_pv_len_at_d;
            for (int j = 0; j < best_pv_len_at_d; ++j) w->root_pv[j] = best_pv_at_d[j];
            w->root_pv_move = (best_pv_len_at_d >= 1) ? best_pv_at_d[0] : 0;
            w->root_ponder_move = (best_pv_len_at_d >= 2) ? best_pv_at_d[1] : 0;

            if (ctrl && ctrl->emit_uci_info && w->tid == 0) {
                emit_uci_depth_info(w, d, best_raw_at_d, best_pv_at_d, best_pv_len_at_d, *ctrl);
            }

            bool hold_open = (ctrl && ctrl->is_infinite) || PONDERING.load(std::memory_order_acquire);

            if (!w->use_local_stop && w->tid == 0 && !hold_open) {
                if (TM_DYNAMIC && TM_OPT_MS > 0) {
                    if (num_moves == 1 && d >= 4) {
                        GLOBAL_STOP.store(true, std::memory_order_relaxed);
                        break;
                    }
                    if (d >= 5 && prev_best_move_idx != -1) {
                        if (best_idx_at_d == prev_best_move_idx) bm_stability = std::min(bm_stability + 1, 10);
                        else bm_stability = 0;
                    } else if (d == 4) {
                        bm_stability = 0;
                    }

                    double node_scale = 1.0;
                    double stab_scale = 1.0;
                    double eval_scale = 1.0;
                    if (d >= 5) {
                        if (total_root_nodes >= 2000) {
                            double frac = static_cast<double>(root_move_nodes[best_idx_at_d]) / static_cast<double>(total_root_nodes);
                            node_scale = std::max(0.55, std::min(1.50, 1.50 - 0.95 * frac));
                        }
                        stab_scale = STAB_SCALE[std::min(bm_stability, 6)];
                        if (prev_best_move_idx != -1 && std::abs(prev_best_raw) < MATE - 500 && std::abs(best_raw_at_d) < MATE - 500) {
                            int drop = prev_best_raw - best_raw_at_d;
                            if (drop >= 60) eval_scale = 1.35;
                            else if (drop >= 25) eval_scale = 1.18;
                            else if (drop <= -40) eval_scale = 0.94;
                        }
                    }

                    long long timer_base = w->use_local_stop ? start_ms : SEARCH_TIMER_START_MS.load(std::memory_order_relaxed);
                    if (timer_base <= 0) timer_base = start_ms;
                    double tm_scale = std::max(0.45, std::min(2.10, node_scale * stab_scale * eval_scale));
                    long long max_hard_ms = (HARD_DEADLINE_MS > 0) ? std::max(2LL, HARD_DEADLINE_MS - timer_base) : static_cast<long long>(movetime_ms);
                    long long soft_ms = std::min(max_hard_ms, std::max(2LL, static_cast<long long>(TM_OPT_MS * tm_scale)));
                    long long dyn_hard_ms = std::min(max_hard_ms, std::max(soft_ms, std::max(static_cast<long long>(movetime_ms / 2), static_cast<long long>(soft_ms * 2.15))));
                    long long new_dl = timer_base + dyn_hard_ms;
                    if (HARD_DEADLINE_MS > 0 && new_dl > HARD_DEADLINE_MS) new_dl = HARD_DEADLINE_MS;
                    DEADLINE_MS = new_dl;

                    if (now_ms() - timer_base >= soft_ms || (HARD_DEADLINE_MS > 0 && now_ms() >= HARD_DEADLINE_MS)) {
                        GLOBAL_STOP.store(true, std::memory_order_relaxed);
                        break;
                    }
                } else if (!panic_extended && movetime_ms >= 50 && d >= 5 && prev_best_move_idx != -1) {
                    if (best_idx_at_d != prev_best_move_idx || best_raw_at_d < prev_best_raw - 30) {
                        long long timer_base = w->use_local_stop ? start_ms : SEARCH_TIMER_START_MS.load(std::memory_order_relaxed);
                        if (timer_base <= 0) timer_base = start_ms;
                        long long ext_dl = timer_base + static_cast<long long>(movetime_ms * 1.6);
                        if (HARD_DEADLINE_MS > 0) ext_dl = std::min(ext_dl, HARD_DEADLINE_MS);
                        if (ext_dl > DEADLINE_MS) DEADLINE_MS = ext_dl;
                        panic_extended = true;
                    }
                }
                prev_best_move_idx = best_idx_at_d;
            }
            prev_best_raw = best_raw_at_d;

            if (!hold_open) {
                if (ctrl && ctrl->mate_limit > 0 && best_raw_at_d >= MATE - 2 * ctrl->mate_limit) {
                    if (!w->use_local_stop && w->tid == 0) GLOBAL_STOP.store(true, std::memory_order_relaxed);
                    break;
                }
                if (movetime_ms > 0 && std::abs(best_raw_at_d) > MATE - 100 && d >= 5) {
                    if (!w->use_local_stop && w->tid == 0) GLOBAL_STOP.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        } else {
            break;
        }
    }
    if (!w->use_local_stop && w->tid == 0 && !(ctrl && ctrl->is_infinite) && !PONDERING.load(std::memory_order_acquire)) {
        GLOBAL_STOP.store(true, std::memory_order_relaxed);
    }
}

struct alignas(64) SMPHelperPool {
    std::mutex mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::vector<std::thread> threads;
    uint64_t gen = 0;
    int active_n = 1;
    int remaining = 0;
    bool shutdown = false;

    Board job_root;
    int job_num_moves = 0;
    const Move *job_matched_moves = nullptr;
    int job_max_depth = 0;
    int job_movetime_ms = 0;
    const SearchControl *job_ctrl = nullptr;

    void helper_entry(int tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            Board r;
            int nm = 0, md = 0, mt = 0;
            const Move *mm = nullptr;
            const SearchControl *ct = nullptr;
            bool run = false;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_start.wait(lk, [&]() { return shutdown || gen != seen_gen; });
                if (shutdown) return;
                seen_gen = gen;
                if (tid < active_n) {
                    r = job_root;
                    nm = job_num_moves;
                    mm = job_matched_moves;
                    md = job_max_depth;
                    mt = job_movetime_ms;
                    ct = job_ctrl;
                    run = true;
                }
            }
            if (run) {
                worker_search_loop(WORKERS[tid], r, nm, mm, md, mt, ct);
                std::lock_guard<std::mutex> lk(mtx);
                if (--remaining == 0) cv_done.notify_one();
            }
        }
    }

    void start_helpers(int n_threads, const Board &root, int num_moves,
                       const Move *matched_moves, int max_depth, int movetime_ms,
                       const SearchControl *ctrl) {
        if (n_threads <= 1) return;
        int need = n_threads - 1;
        {
            std::lock_guard<std::mutex> lk(mtx);
            while (static_cast<int>(threads.size()) < need) {
                int tid = static_cast<int>(threads.size()) + 1;
                threads.emplace_back(&SMPHelperPool::helper_entry, this, tid);
            }
            job_root = root;
            job_num_moves = num_moves;
            job_matched_moves = matched_moves;
            job_max_depth = max_depth;
            job_movetime_ms = movetime_ms;
            job_ctrl = ctrl;
            active_n = n_threads;
            remaining = need;
            ++gen;
        }
        cv_start.notify_all();
    }

    void wait_helpers() {
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&]() { return remaining == 0; });
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (shutdown) return;
            shutdown = true;
        }
        cv_start.notify_all();
        for (auto &th : threads) {
            if (th.joinable()) th.join();
        }
        threads.clear();
    }

    ~SMPHelperPool() { stop_pool(); }
};
static SMPHelperPool SMP_POOL;

void stop_smp_pool() {
    SMP_POOL.stop_pool();
}

long long get_last_search_nodes() {
    long long tot = 0;
    for (int i = 0; i < NUM_THREADS; ++i) {
        if (WORKERS[i]) tot += WORKERS[i]->nodes;
    }
    return tot;
}

int search_timed(
    const Board &root_in, int num_moves, const Move *legal_moves,
    int max_depth, int movetime_ms, int *out_scores_cp,
    const SearchControl *ctrl, SearchWorker **out_best_worker
) {
    init_tables();
    ensure_tt_allocated();

    Board root = root_in;
    root.halfmove = static_cast<uint8_t>(std::max(0, std::min(250, ROOT_RULE50)));

    int eff_mode = OPPONENT_TRACKER.effective_mode();
    double loss_k = OPPONENT_TRACKER.loss_penalty_k();
    static constexpr U64 MODE_TT_SALTS[3] = {
        0xA3C59AC3D71E4B11ULL,
        0x0000000000000000ULL,
        0x5F3759DF9A2B8C77ULL
    };
    U64 mode_salt = MODE_TT_SALTS[eff_mode];
    if (eff_mode == MODE_SURVIVAL) {
        mode_salt ^= static_cast<U64>(OPPONENT_TRACKER.opt_loss_penalty_k_x10) * 0x9E3779B97F4A7C15ULL;
    }

    long long g_nlim = GLOBAL_NODE_LIMIT.load(std::memory_order_relaxed);
    int n_threads = (g_nlim > 0 && g_nlim < 50000)
        ? 1
        : ((movetime_ms > 0 || max_depth >= 5 || g_nlim > 0 || (ctrl && ctrl->is_infinite) || PONDERING.load(std::memory_order_relaxed)) ? NUM_THREADS : 1);
    n_threads = std::max(1, std::min(MAX_THREADS, n_threads));
    ensure_workers(n_threads);

    int blend_now = NNUE_BLEND_PCT.load(std::memory_order_relaxed);
    SearchWorker *w0 = WORKERS[0];
    w0->nnue = ACTIVE_NNUE;
    w0->nnue_blend_pct = blend_now;
    w0->search_mode = MODE_STANDARD;
    w0->root_side = root.side;
    nnue_refresh_slot(*w0, 0, root);
    int root_ev = in_check(root, root.side) ? 0 : evaluate(*w0, root, 0);

    for (int t = 0; t < n_threads; ++t) {
        SearchWorker *wt = WORKERS[t];
        if (wt->last_search_mode != eff_mode) {
            clear_worker_corr(wt);
            wt->last_search_mode = eff_mode;
        }
        wt->tt_salt = mode_salt;
        wt->search_mode = eff_mode;
        wt->loss_penalty_k = loss_k;
        wt->nnue = ACTIVE_NNUE;
        wt->nnue_blend_pct = blend_now;
        wt->root_side = root.side;
        wt->root_static_eval = root_ev;
        wt->local_deadline_ms = 0;
        wt->use_local_stop = false;
        wt->node_limit = (t == 0 && g_nlim > 0) ? std::max(1LL, g_nlim / n_threads) : 0;
        wt->game_hashes_n = GAME_HISTORY_N;
        if (GAME_HISTORY_N > 0) std::memcpy(wt->game_hashes, GAME_HISTORY, sizeof(U64) * GAME_HISTORY_N);
    }

    if (TM_DYNAMIC && HARD_DEADLINE_MS > 0) {
        DEADLINE_MS = HARD_DEADLINE_MS;
    } else {
        DEADLINE_MS = (movetime_ms > 0) ? (now_ms() + movetime_ms) : 0;
        if (HARD_DEADLINE_MS > 0 && (DEADLINE_MS == 0 || DEADLINE_MS > HARD_DEADLINE_MS)) {
            DEADLINE_MS = HARD_DEADLINE_MS;
        }
    }

    SearchControl main_ctrl;
    if (ctrl) {
        main_ctrl = *ctrl;
        main_ctrl.active_threads = n_threads;
    }

    SearchControl helper_ctrl = main_ctrl;
    helper_ctrl.emit_uci_info = false;

    if (n_threads > 1) {
        SMP_POOL.start_helpers(n_threads, root, num_moves, legal_moves, max_depth, movetime_ms, &helper_ctrl);
    }
    worker_search_loop(WORKERS[0], root, num_moves, legal_moves, max_depth, movetime_ms, ctrl ? &main_ctrl : nullptr);
    if (n_threads > 1) {
        SMP_POOL.wait_helpers();
    }

    SearchWorker *best_w = WORKERS[0];
    if (n_threads > 1) {
        for (int t = 1; t < n_threads; ++t) {
            SearchWorker *wt = WORKERS[t];
            if (wt->completed_depth <= 0) continue;
            if (wt->best_raw_score >= MATE - 100 && wt->best_raw_score > best_w->best_raw_score) {
                best_w = wt;
            } else if (wt->completed_depth > best_w->completed_depth && best_w->best_raw_score < MATE - 100) {
                best_w = wt;
            } else if (wt->completed_depth == best_w->completed_depth && wt->best_total_score > best_w->best_total_score + 12) {
                best_w = wt;
            }
        }
    }

    for (int i = 0; i < num_moves; ++i) out_scores_cp[i] = best_w->root_scores[i];
    int best_i = (best_w->completed_depth > 0 && best_w->best_idx >= 0 && best_w->best_idx < num_moves)
                     ? best_w->best_idx
                     : 0;
    for (int i = 0; i < num_moves; ++i) if (out_scores_cp[i] > out_scores_cp[best_i]) best_i = i;

    Move best_pv0 = legal_moves[best_i];
    if (ctrl && ctrl->emit_uci_info && best_w != WORKERS[0] && best_w->completed_depth > 0 &&
        best_w->root_pv_len > 0 && best_w->root_pv[0] == best_pv0 && WORKERS[0]->root_pv_move != best_pv0) {
        emit_uci_depth_info(best_w, best_w->completed_depth, best_w->best_raw_score,
                            best_w->root_pv, best_w->root_pv_len, main_ctrl);
    }
    Move best_pv1 = (best_w->root_pv_move == best_pv0) ? best_w->root_ponder_move : 0;
    bool best_imm_draw = false;
    if (best_pv0) {
        Board after_best = root;
        if (make_move(after_best, best_pv0)) {
            if (is_insufficient_material(after_best)) {
                best_imm_draw = true;
            } else if (after_best.halfmove >= 100 && (!in_check(after_best, after_best.side) || has_any_legal_move(after_best))) {
                best_imm_draw = true;
            } else {
                int rep_hits = 0;
                for (int j = 0; j < GAME_HISTORY_N; ++j) {
                    if (GAME_HISTORY[j] == after_best.hash && ++rep_hits >= 2) { best_imm_draw = true; break; }
                }
            }
            bool pv1_ok = false;
            if (!best_imm_draw && best_pv1 && is_pseudo_legal(after_best, best_pv1)) {
                Board tmp_b = after_best;
                if (make_move(tmp_b, best_pv1)) pv1_ok = true;
            }
            if (!pv1_ok) {
                best_pv1 = 0;
                if (!best_imm_draw) {
                    int t_sc = 0, t_dp = 0, t_fl = 0;
                    Move t_mv = 0;
                    if (tt_probe(after_best.hash ^ mode_salt, t_sc, t_dp, t_fl, t_mv) && t_mv && is_pseudo_legal(after_best, t_mv)) {
                        Board tmp_b = after_best;
                        if (make_move(tmp_b, t_mv)) best_pv1 = t_mv;
                    }
                }
            }
        } else {
            best_pv1 = 0;
        }
    }
    LAST_SEARCH_PV0 = best_pv0;
    LAST_SEARCH_PV1 = best_pv1;
    LAST_SEARCH_TT_SALT = mode_salt;

    int best_sc = out_scores_cp[best_i];
    if (eff_mode == MODE_SURVIVAL && std::abs(best_sc) < KNOWN_WIN_SCORE - 500) {
        int surv_draw = (root_ev < -60) ? 25 : ((root_ev > 120) ? 15 : 20);
        if (best_imm_draw && (best_sc == surv_draw || best_sc == 24 || best_sc == 25)) {
            LAST_SEARCH_NEUTRAL_EVAL = 0;
        } else {
            LAST_SEARCH_NEUTRAL_EVAL = survival_wdl_inverse_cp(best_sc, std::min(24, root.phase), loss_k);
        }
    } else {
        LAST_SEARCH_NEUTRAL_EVAL = best_sc;
    }

    if (out_best_worker) *out_best_worker = best_w;
    return best_i;
}
