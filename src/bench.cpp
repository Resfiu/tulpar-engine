/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "bench.h"
#include "search.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

static constexpr int BENCH_POS_COUNT = 18;
static const char *BENCH_FENS[BENCH_POS_COUNT] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 b kq - 0 6",
    "r2q1rk1/ppp2ppp/2n1bn2/2bpp3/4P3/2PP1N2/PPB2PPP/RNBQR1K1 w - - 0 8",
    "r1b2rk1/pp1nqppp/2p1pn2/3p4/2PP4/2NBPN2/PPQ2PPP/R3K2R w KQ - 0 9",
    "r2qr1k1/1b1nbppp/p2ppn2/1p4B1/3NP3/1BN2Q2/PPP2PPP/3RR1K1 w - - 0 13",
    "2rq1rk1/pb1nbppp/1p2pn2/3p4/2PP4/1PN1PN2/PB2BPPP/2RQ1RK1 w - - 0 11",
    "r4rk1/ppp2ppp/2n5/3q2B1/3P4/2P2N2/P4PPP/R2QR1K1 b - - 0 13",
    "r3r1k1/ppp2ppp/2n5/3p2q1/3P2b1/2P2NP1/PP2PPBP/R1BQ1RK1 w - - 0 13",
    "4r1k1/1p3pp1/p1n4p/2p1p3/4P3/2P2N1P/PP3PP1/2KR3R w - - 0 18",
    "8/5pk1/6p1/3P3p/2R4P/6P1/5PK1/r7 w - - 0 38",
    "8/2p2k2/1p1p1p2/p2P1P2/P1P1K3/8/8/8 w - - 0 42",
    "2r3k1/5ppp/p3p3/1p1n4/3P4/1P3N2/P4PPP/2R3K1 w - - 0 25",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 7"
};

long long run_bench(int depth) {
    init_tables();
    ensure_tt_allocated();
    ensure_workers(1);

    int use_depth = std::max(1, std::min(32, depth));
    int use_nn = (ACTIVE_NNUE && ACTIVE_NNUE->loaded) ? 1 : 0;

    int saved_blend = NNUE_BLEND_PCT.load(std::memory_order_relaxed);
    bool saved_stop = GLOBAL_STOP.load(std::memory_order_relaxed);
    bool saved_ponder = PONDERING.load(std::memory_order_relaxed);
    long long saved_deadline = DEADLINE_MS;

    clear_tt();

    SearchWorker *w = WORKERS[0];
    std::memset(w->killers, 0, sizeof(w->killers));
    std::memset(w->counter_moves, 0, sizeof(w->counter_moves));
    std::memset(w->history, 0, sizeof(w->history));
    std::memset(w->cont_hist, 0, sizeof(w->cont_hist));
    std::memset(w->cap_history, 0, sizeof(w->cap_history));
    clear_worker_corr(w);
    std::memset(w->eval_tt, 0, sizeof(w->eval_tt));
    if (w->pawn_tt) std::memset(w->pawn_tt, 0, sizeof(PawnHashEntry) * PAWN_TT_SIZE);

    w->tt_salt = 0ULL;
    w->search_mode = MODE_STANDARD;
    w->last_search_mode = MODE_STANDARD;
    w->loss_penalty_k = 3.5;
    w->nnue = ACTIVE_NNUE;
    w->nnue_blend_pct = use_nn ? 100 : 0;
    w->use_local_stop = true;
    w->local_stop = false;
    w->node_limit = 0;
    w->game_hashes_n = 0;
    GLOBAL_STOP.store(false, std::memory_order_relaxed);
    PONDERING.store(false, std::memory_order_relaxed);
    DEADLINE_MS = 0;

    long long total_nodes = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int p = 0; p < BENCH_POS_COUNT; ++p) {
        Board root;
        setup_fen(root, BENCH_FENS[p]);
        Move pseudo[256], legal[256];
        int pcnt = generate_pseudo_moves(root, pseudo, false);
        int lcnt = 0;
        for (int i = 0; i < pcnt; ++i) {
            Board nb = root;
            if (make_move(nb, pseudo[i])) legal[lcnt++] = pseudo[i];
        }
        if (lcnt == 0) continue;
        w->root_side = root.side;
        w->local_stop = false;
        w->local_deadline_ms = 0;
        nnue_refresh_slot(*w, 0, root);
        w->root_static_eval = in_check(root, root.side) ? 0 : evaluate(*w, root, 0);
        worker_search_loop(w, root, lcnt, legal, use_depth, 0, nullptr);
        total_nodes += w->nodes;
    }
    auto t1 = std::chrono::steady_clock::now();
    long long us = std::max(1LL, static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()));
    long long nps = (total_nodes * 1000000LL) / us;

    std::printf(
        "info string bench depth=%d nnue=%s nodes=%lld time_ms=%.1f nps=%lld large_pages=%d\n",
        use_depth, use_nn ? "on" : "hce", total_nodes, static_cast<double>(us) / 1000.0, nps, TT_USING_LARGE_PAGES ? 1 : 0
    );
    std::printf("%lld nodes %lld nps\n", total_nodes, nps);
    std::fflush(stdout);

    NNUE_BLEND_PCT.store(saved_blend, std::memory_order_relaxed);
    GLOBAL_STOP.store(saved_stop, std::memory_order_relaxed);
    PONDERING.store(saved_ponder, std::memory_order_relaxed);
    DEADLINE_MS = saved_deadline;
    return total_nodes;
}
