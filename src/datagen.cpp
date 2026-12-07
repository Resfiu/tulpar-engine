/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "datagen.h"
#include "search.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

enum : uint8_t {
    T8REC_HAS_MOVE     = 1U << 0,
    T8REC_HAS_STATIC   = 1U << 1,
    T8REC_SURPRISE     = 1U << 2,
    T8REC_CRITICAL_DEF = 1U << 3
};

#pragma pack(push, 1)
struct T8BinRecord {
    uint64_t occ;
    uint8_t  nibbles[16];
    uint8_t  stm;
    uint8_t  castle;
    uint8_t  ep_sq;
    uint8_t  game_wdl;
    int16_t  search_eval;
    int16_t  static_eval;
    uint16_t best_move;
    uint16_t ply;
    uint16_t weight_x100;
    uint8_t  flags;
    uint8_t  reserved;
};
#pragma pack(pop)
static_assert(sizeof(T8BinRecord) == 40, "T8BinRecord must be exactly 40 bytes");

static inline void pack_t8bin(
    const Board &b, int16_t search_w_cp, int16_t static_w_cp,
    uint8_t game_wdl, Move best_mv, uint16_t ply,
    uint16_t weight_x100, uint8_t flags, T8BinRecord &out
) {
    std::memset(&out, 0, sizeof(T8BinRecord));
    out.occ = b.all_occ;
    U64 u = b.all_occ;
    int idx = 0;
    while (u) {
        int sq = pop_lsb(u);
        uint8_t code = static_cast<uint8_t>(b.color_on[sq] * 6 + b.piece_on[sq]);
        if (idx & 1) out.nibbles[idx >> 1] |= static_cast<uint8_t>(code << 4);
        else out.nibbles[idx >> 1] = static_cast<uint8_t>(code & 15);
        idx++;
        if (idx >= 32) break;
    }
    out.stm = static_cast<uint8_t>(b.side);
    out.castle = static_cast<uint8_t>(b.castle);
    out.ep_sq = static_cast<uint8_t>(b.ep_sq);
    out.game_wdl = game_wdl;
    out.search_eval = search_w_cp;
    out.static_eval = static_w_cp;
    out.best_move = static_cast<uint16_t>(best_mv);
    out.ply = ply;
    out.weight_x100 = weight_x100;
    out.flags = flags;
    out.reserved = 0;
}

struct DatagenShared {
    FILE *fp = nullptr;
    std::mutex file_mtx;
    std::atomic<int> games_started{0};
    std::atomic<int> games_finished{0};
    std::atomic<long long> pos_written{0};
    std::atomic<long long> pos_surprise{0};
    std::atomic<long long> pos_crit_def{0};
    std::atomic<long long> pos_filtered_out{0};
    int total_games = 0;
    int nodes_per_move = 5000;
    int fixed_depth = 12;
    int open_plies = 8;
    long long max_positions = 0;
    int verbose = 1;
    long long start_ms = 0;
};

static void datagen_worker_fn(SearchWorker *w, U64 seed_init, DatagenShared *sh) {
    U64 rng = seed_init;
    std::vector<T8BinRecord> game_recs;
    game_recs.reserve(160);

    while (true) {
        if (GLOBAL_STOP.load(std::memory_order_relaxed)) break;
        if (sh->max_positions > 0 && sh->pos_written.load(std::memory_order_relaxed) >= sh->max_positions) break;
        int g = sh->games_started.fetch_add(1, std::memory_order_relaxed);
        if (g >= sh->total_games) break;

        Board b;
        int halfmove_cnt = 0;
        w->game_hashes_n = 0;
        for (int attempt = 0; attempt < 4; ++attempt) {
            setup_startpos(b);
            halfmove_cnt = 0;
            w->game_hashes_n = 0;
            bool ok_open = true;
            for (int op = 0; op < sh->open_plies; ++op) {
                Move pseudo[256], leg[256];
                int pc = generate_pseudo_moves(b, pseudo, false);
                int lc = 0;
                for (int i = 0; i < pc; ++i) {
                    Board nb = b;
                    if (make_move(nb, pseudo[i])) leg[lc++] = pseudo[i];
                }
                if (lc == 0) { ok_open = false; break; }
                Move chosen = leg[xorshift64(rng) % static_cast<U64>(lc)];
                if (b.piece_on[move_from(chosen)] == PAWN || move_is_capture(chosen)) {
                    halfmove_cnt = 0;
                    w->game_hashes_n = 0;
                } else {
                    halfmove_cnt++;
                    if (w->game_hashes_n < 512) w->game_hashes[w->game_hashes_n++] = b.hash;
                }
                make_move(b, chosen);
            }
            if (ok_open && !in_check(b, b.side) && std::abs(evaluate_hce(*w, b)) <= 350) break;
        }

        w->nnue = ACTIVE_NNUE;
        w->nnue_blend_pct = (ACTIVE_NNUE && ACTIVE_NNUE->loaded) ? NNUE_BLEND_PCT.load(std::memory_order_relaxed) : 0;
        w->search_mode = MODE_STANDARD;
        w->last_search_mode = MODE_STANDARD;
        w->loss_penalty_k = 3.5;
        w->tt_salt = 0xD47A6E40ULL ^ (static_cast<U64>(w->tid + 1) * 0x9E3779B97F4A7C15ULL) ^ (static_cast<U64>(g + 1) * 0xBF58476D1CE4E5B9ULL);
        w->use_local_stop = true;
        w->node_limit = (sh->nodes_per_move > 0) ? static_cast<long long>(sh->nodes_per_move) : 0LL;
        std::memset(w->killers, 0, sizeof(w->killers));
        std::memset(w->counter_moves, 0, sizeof(w->counter_moves));
        std::memset(w->cont_hist, 0, sizeof(w->cont_hist));
        std::memset(w->cap_history, 0, sizeof(w->cap_history));
        clear_worker_corr(w);

        game_recs.clear();
        uint8_t white_wdl = 1;
        int decisive_streak = 0, last_decisive_sign = 0;
        int draw_streak = 0;
        long long local_surp = 0, local_cdef = 0, local_filt = 0;
        int search_d = (sh->fixed_depth > 0) ? sh->fixed_depth : 14;

        for (int ply = sh->open_plies; ply < 240; ++ply) {
            if (GLOBAL_STOP.load(std::memory_order_relaxed)) break;

            Move pseudo[256], legal[256];
            int pcnt = generate_pseudo_moves(b, pseudo, false);
            int lcnt = 0;
            for (int i = 0; i < pcnt; ++i) {
                Board nb = b;
                if (make_move(nb, pseudo[i])) legal[lcnt++] = pseudo[i];
            }
            if (lcnt == 0) {
                if (in_check(b, b.side)) white_wdl = (b.side == WHITE) ? 0 : 2;
                else white_wdl = 1;
                break;
            }
            if (is_insufficient_material(b) || halfmove_cnt >= 100) {
                white_wdl = 1;
                break;
            }
            int rep_cnt = 0;
            for (int j = 0; j < w->game_hashes_n; ++j) if (w->game_hashes[j] == b.hash) rep_cnt++;
            if (rep_cnt >= 2) { white_wdl = 1; break; }

            int piece_cnt = bit_count(b.all_occ);
            if (piece_cnt == 3 && b.phase == 0 && (b.pieces[WHITE][PAWN] | b.pieces[BLACK][PAWN])) {
                int wk = __builtin_ctzll(b.pieces[WHITE][KING]);
                int bk = __builtin_ctzll(b.pieces[BLACK][KING]);
                if (b.pieces[WHITE][PAWN]) {
                    bool ww = probe_kpk_win(wk, __builtin_ctzll(b.pieces[WHITE][PAWN]), bk, b.side, WHITE);
                    white_wdl = ww ? 2 : 1;
                    break;
                } else if (b.pieces[BLACK][PAWN]) {
                    bool bw = probe_kpk_win(wk, __builtin_ctzll(b.pieces[BLACK][PAWN]), bk, b.side, BLACK);
                    white_wdl = bw ? 0 : 1;
                    break;
                }
            }

            bool is_chk = in_check(b, b.side);
            w->local_stop = false;
            w->root_side = b.side;
            nnue_refresh_slot(*w, 0, b);
            int static_stm = is_chk ? 0 : evaluate(*w, b, 0);
            w->root_static_eval = static_stm;

            worker_search_loop(w, b, lcnt, legal, search_d, 0, nullptr);
            Move chosen = legal[w->best_idx];
            int sc_stm = w->best_raw_score;
            int sc_w = (b.side == WHITE) ? sc_stm : -sc_stm;
            int static_w = (b.side == WHITE) ? static_stm : -static_stm;

            bool quiet_best = (!is_chk && !move_is_capture(chosen) && !move_is_promo(chosen));
            if (quiet_best && std::abs(sc_w) <= 1500 && std::abs(sc_w) < MATE - 500) {
                int surprise = std::abs(sc_w - static_w);
                bool low_mat = (piece_cnt <= 10);
                bool crit_def = (std::abs(sc_stm) >= 120 && std::abs(sc_stm) <= 450 && has_king_zone_threat(b, b.side))
                             || (sc_stm <= -120 && sc_stm >= -450 && piece_cnt <= 14);

                bool keep = false;
                uint16_t wt = 100;
                uint8_t rflags = T8REC_HAS_MOVE | T8REC_HAS_STATIC;
                if (surprise >= 80) {
                    keep = true;
                    wt = static_cast<uint16_t>(std::min(300, 150 + (surprise - 80) / 2));
                    rflags |= T8REC_SURPRISE;
                    local_surp++;
                } else if (crit_def || low_mat) {
                    keep = true;
                    wt = crit_def ? 180 : 140;
                    rflags |= T8REC_CRITICAL_DEF;
                    local_cdef++;
                } else if (surprise >= 35) {
                    keep = ((xorshift64(rng) % 10ULL) < 7ULL);
                    wt = 120;
                } else {
                    keep = ((xorshift64(rng) % 100ULL) < 35ULL);
                    wt = 100;
                }

                if (keep) {
                    T8BinRecord rec;
                    int16_t cl_search = static_cast<int16_t>(std::max(-15000, std::min(15000, sc_w)));
                    int16_t cl_static = static_cast<int16_t>(std::max(-15000, std::min(15000, static_w)));
                    pack_t8bin(b, cl_search, cl_static, 1, chosen, static_cast<uint16_t>(ply), wt, rflags, rec);
                    game_recs.push_back(rec);
                } else {
                    local_filt++;
                }
            } else {
                local_filt++;
            }

            if (std::abs(sc_w) >= 1000) {
                int sgn = (sc_w > 0) ? 1 : -1;
                decisive_streak = (sgn == last_decisive_sign) ? (decisive_streak + 1) : 1;
                last_decisive_sign = sgn;
                draw_streak = 0;
                if (decisive_streak >= 5 || std::abs(sc_w) > MATE - 200) {
                    white_wdl = (sgn > 0) ? 2 : 0;
                    break;
                }
            } else {
                decisive_streak = 0;
                if (ply >= 80 && std::abs(sc_w) <= 12) {
                    if (++draw_streak >= 12) { white_wdl = 1; break; }
                } else {
                    draw_streak = 0;
                }
            }

            if (b.piece_on[move_from(chosen)] == PAWN || move_is_capture(chosen)) {
                halfmove_cnt = 0;
                w->game_hashes_n = 0;
            } else {
                halfmove_cnt++;
                if (w->game_hashes_n < 512) w->game_hashes[w->game_hashes_n++] = b.hash;
            }
            make_move(b, chosen);
        }

        for (size_t i = 0; i < game_recs.size(); ++i) game_recs[i].game_wdl = white_wdl;
        sh->pos_surprise.fetch_add(local_surp, std::memory_order_relaxed);
        sh->pos_crit_def.fetch_add(local_cdef, std::memory_order_relaxed);
        sh->pos_filtered_out.fetch_add(local_filt, std::memory_order_relaxed);

        if (!game_recs.empty()) {
            std::lock_guard<std::mutex> lk(sh->file_mtx);
            long long cur = sh->pos_written.load(std::memory_order_relaxed);
            size_t to_write = game_recs.size();
            if (sh->max_positions > 0) {
                if (cur >= sh->max_positions) to_write = 0;
                else if (cur + static_cast<long long>(to_write) > sh->max_positions) to_write = static_cast<size_t>(sh->max_positions - cur);
            }
            if (to_write > 0 && sh->fp) {
                size_t wr = std::fwrite(game_recs.data(), sizeof(T8BinRecord), to_write, sh->fp);
                sh->pos_written.fetch_add(static_cast<long long>(wr), std::memory_order_relaxed);
            }
        }

        int done_g = sh->games_finished.fetch_add(1, std::memory_order_relaxed) + 1;
        if (sh->verbose && (done_g % 25 == 0 || done_g == sh->total_games)) {
            long long el_ms = std::max(1LL, now_ms() - sh->start_ms);
            long long pw = sh->pos_written.load(std::memory_order_relaxed);
            long long pps = (pw * 1000LL) / el_ms;
            std::lock_guard<std::mutex> lk(sh->file_mtx);
            std::printf(
                "info string datagen games=%d/%d positions=%lld surprise=%lld crit_def=%lld filtered=%lld pos_per_sec=%lld\n",
                done_g, sh->total_games, pw,
                sh->pos_surprise.load(std::memory_order_relaxed),
                sh->pos_crit_def.load(std::memory_order_relaxed),
                sh->pos_filtered_out.load(std::memory_order_relaxed),
                pps
            );
            std::fflush(stdout);
        }
    }
}

long long run_datagen(
    const char *out_path, int num_games, int threads,
    int nodes_per_move, int fixed_depth, int open_plies,
    uint64_t seed, long long max_positions, int verbose
) {
    init_tables();
    ensure_tt_allocated();
    if (!out_path || !out_path[0] || num_games <= 0) return -1;

    FILE *fp = fopen_utf8(out_path, "wb");
    if (!fp) return -1;

    int n_threads = (threads > 0) ? std::max(1, std::min(MAX_THREADS, threads))
                                  : std::max(1, std::min(MAX_THREADS, NUM_THREADS));
    ensure_workers(n_threads);

    if (nodes_per_move <= 0 && fixed_depth <= 0) {
        nodes_per_move = 5000;
        fixed_depth = 12;
    } else if (nodes_per_move > 0 && fixed_depth <= 0) {
        fixed_depth = 14;
    }

    DatagenShared sh;
    sh.fp = fp;
    sh.total_games = num_games;
    sh.nodes_per_move = std::max(0, nodes_per_move);
    sh.fixed_depth = std::max(1, std::min(20, fixed_depth));
    sh.open_plies = std::max(0, std::min(24, open_plies));
    sh.max_positions = std::max(0LL, max_positions);
    sh.verbose = verbose;
    sh.start_ms = now_ms();

    bool saved_stop = GLOBAL_STOP.load(std::memory_order_relaxed);
    GLOBAL_STOP.store(false, std::memory_order_relaxed);
    TT_AGE.fetch_add(1, std::memory_order_relaxed);

    uint64_t base_seed = (seed != 0ULL) ? seed : 0x54554C50415238ULL;
    std::vector<std::thread> pool;
    if (n_threads > 1) {
        pool.reserve(static_cast<size_t>(n_threads - 1));
        for (int t = 1; t < n_threads; ++t) {
            pool.emplace_back(
                datagen_worker_fn, WORKERS[t],
                base_seed ^ (static_cast<U64>(t + 1) * 0xBF58476D1CE4E5B9ULL), &sh
            );
        }
    }
    datagen_worker_fn(WORKERS[0], base_seed ^ 0x94D049BB133111EBULL, &sh);
    for (auto &th : pool) if (th.joinable()) th.join();

    std::fflush(fp);
    std::fclose(fp);
    GLOBAL_STOP.store(saved_stop, std::memory_order_relaxed);

    long long total_pos = sh.pos_written.load(std::memory_order_relaxed);
    if (verbose) {
        long long el_ms = std::max(1LL, now_ms() - sh.start_ms);
        long long pps = (total_pos * 1000LL) / el_ms;
        std::printf(
            "info string datagen done file=%s games=%d positions=%lld bytes=%lld surprise=%lld crit_def=%lld time_ms=%lld pos_per_sec=%lld\n",
            out_path, sh.games_finished.load(std::memory_order_relaxed),
            total_pos, total_pos * static_cast<long long>(sizeof(T8BinRecord)),
            sh.pos_surprise.load(std::memory_order_relaxed),
            sh.pos_crit_def.load(std::memory_order_relaxed),
            el_ms, pps
        );
        std::fflush(stdout);
    }
    return total_pos;
}
