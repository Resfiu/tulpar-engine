/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "uci.h"
#include "bench.h"
#include "datagen.h"
#include "search.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static std::string uci_lower(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::string uci_trim(std::string s) {
    if (s.size() >= 3 &&
        static_cast<unsigned char>(s[0]) == 0xEF &&
        static_cast<unsigned char>(s[1]) == 0xBB &&
        static_cast<unsigned char>(s[2]) == 0xBF) {
        s.erase(0, 3);
    }
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

static void uci_parse_and_run_datagen(const std::vector<std::string> &args) {
    auto print_usage = []() {
        std::printf("Usage: tulpar datagen output=<file.t8bin> [games=100] [threads=1] [nodes=5000] [depth=0] [open_plies=8] [seed=...] [max_positions=0] [eval=<path.nnue>]\n");
        std::fflush(stdout);
    };
    if (args.empty()) {
        print_usage();
        return;
    }
    for (const std::string &a : args) {
        std::string al = uci_lower(a);
        if (al == "--help" || al == "-h" || al == "help") {
            print_usage();
            return;
        }
    }

    std::string out_file = "tulpar_datagen.t8bin";
    int games = 100;
    int threads = NUM_THREADS;
    int nodes = 5000;
    int depth = 0;
    int open_plies = 8;
    uint64_t seed = 0x54554C50415238ULL;
    long long max_pos = 0;
    bool nodes_explicit = false;
    bool depth_explicit = false;

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string &a = args[i];
        size_t eq = a.find('=');
        if (eq == std::string::npos) continue;
        std::string k = uci_lower(a.substr(0, eq));
        std::string v = a.substr(eq + 1);
        if (k == "output" || k == "out" || k == "file") out_file = v;
        else if (k == "games") games = std::max(1, std::atoi(v.c_str()));
        else if (k == "threads") threads = std::max(1, std::min(MAX_THREADS, std::atoi(v.c_str())));
        else if (k == "nodes") { nodes = std::max(0, std::atoi(v.c_str())); nodes_explicit = true; }
        else if (k == "depth") { depth = std::max(0, std::atoi(v.c_str())); depth_explicit = true; }
        else if (k == "open_plies" || k == "random_plies") open_plies = std::max(0, std::atoi(v.c_str()));
        else if (k == "seed") seed = static_cast<uint64_t>(std::strtoull(v.c_str(), nullptr, 10));
        else if (k == "max_positions" || k == "max_pos") max_pos = std::strtoll(v.c_str(), nullptr, 10);
        else if (k == "eval" || k == "evalfile" || k == "nnue") {
            if (load_nnue_file(v.c_str())) {
                std::printf("info string loaded NNUE %s\n", v.c_str());
            } else {
                std::printf("info string warning: failed to load NNUE %s\n", v.c_str());
            }
            std::fflush(stdout);
        }
    }
    if (depth_explicit && !nodes_explicit) nodes = 0;
    long long n_pos = run_datagen(out_file.c_str(), games, threads, nodes, depth, open_plies, seed, max_pos, 1);
    if (n_pos < 0) {
        std::printf("info string datagen error: failed to open %s\n", out_file.c_str());
        std::fflush(stdout);
    }
}

struct UciState {
    Board cur_board;
    U64 prev_hash = 0ULL;
    Move last_move = 0;
    bool has_last_move = false;
    int rule50 = 0;
    std::string eval_file_opt;
    bool opt_ponder = false;
    std::thread search_thread;
    std::atomic<bool> searching{false};
    std::mutex io_mtx;
    std::mutex wait_mtx;
    std::condition_variable wait_cv;

    bool go_is_infinite = false;
    bool go_is_ponder = false;
    bool go_is_bounded_cli = false;

    long long ponder_hard_ms = 0;
    long long ponder_opt_ms = 0;
    bool ponder_tm_dynamic = false;

    UciState() {
        setup_startpos(cur_board);
    }

    void join_search() {
        if (search_thread.joinable()) search_thread.join();
        searching.store(false, std::memory_order_relaxed);
    }

    void wait_bounded_or_stop(bool only_on_eof = false) {
        if (searching.load(std::memory_order_acquire) && go_is_bounded_cli &&
            (!only_on_eof || std::cin.peek() == std::char_traits<char>::eof())) {
            std::unique_lock<std::mutex> lk(wait_mtx);
            wait_cv.wait_for(lk, std::chrono::milliseconds(5000), [&]() {
                return !searching.load(std::memory_order_acquire);
            });
        }
        GLOBAL_STOP.store(true, std::memory_order_release);
        PONDERING.store(false, std::memory_order_release);
        wait_cv.notify_all();
        join_search();
    }
};

static void uci_do_go(UciState &st, const std::vector<std::string> &toks, long long go_start_ms) {
    int max_depth = MAX_PLY;
    int movetime_ms = 0;
    long long nodes_lim = 0;
    int mate_lim = 0;
    int wtime = 0, btime = 0, winc = 0, binc = 0, movestogo = 0;
    bool has_wtime = false, has_btime = false;
    bool infinite = false;
    bool ponder = false;
    bool has_depth = false;
    std::vector<std::string> searchmoves_toks;

    for (size_t i = 1; i < toks.size(); ++i) {
        const std::string &t = uci_lower(toks[i]);
        if (t == "depth" && i + 1 < toks.size()) {
            max_depth = std::max(1, std::min(MAX_PLY, std::atoi(toks[++i].c_str())));
            has_depth = true;
        } else if (t == "movetime" && i + 1 < toks.size()) {
            movetime_ms = std::max(1, std::atoi(toks[++i].c_str()));
        } else if (t == "nodes" && i + 1 < toks.size()) {
            nodes_lim = std::max(1LL, std::strtoll(toks[++i].c_str(), nullptr, 10));
        } else if (t == "mate" && i + 1 < toks.size()) {
            mate_lim = std::max(1, std::min(50, std::atoi(toks[++i].c_str())));
        } else if (t == "wtime" && i + 1 < toks.size()) {
            wtime = std::atoi(toks[++i].c_str());
            has_wtime = true;
        } else if (t == "btime" && i + 1 < toks.size()) {
            btime = std::atoi(toks[++i].c_str());
            has_btime = true;
        } else if (t == "winc" && i + 1 < toks.size()) {
            winc = std::max(0, std::atoi(toks[++i].c_str()));
        } else if (t == "binc" && i + 1 < toks.size()) {
            binc = std::max(0, std::atoi(toks[++i].c_str()));
        } else if (t == "movestogo" && i + 1 < toks.size()) {
            movestogo = std::max(1, std::atoi(toks[++i].c_str()));
        } else if (t == "infinite") {
            infinite = true;
        } else if (t == "ponder") {
            ponder = true;
        } else if (t == "searchmoves") {
            while (i + 1 < toks.size()) {
                std::string nxt = uci_lower(toks[i + 1]);
                if (nxt == "ponder" || nxt == "wtime" || nxt == "btime" || nxt == "winc" ||
                    nxt == "binc" || nxt == "movestogo" || nxt == "depth" || nxt == "nodes" ||
                    nxt == "mate" || nxt == "movetime" || nxt == "infinite") {
                    break;
                }
                searchmoves_toks.push_back(toks[++i]);
            }
        }
    }

    ensure_tt_allocated();
    ensure_workers(NUM_THREADS);

    Board b = st.cur_board;
    int rule50_now = st.rule50;
    b.halfmove = static_cast<uint8_t>(std::max(0, std::min(250, rule50_now)));
    U64 prev_h = st.prev_hash;
    Move last_m = st.last_move;
    bool has_last = st.has_last_move;

    long long hard_limit_ms = 0;
    long long opt_limit_ms = 0;
    bool tm_dyn = false;
    bool has_clock = (b.side == WHITE) ? has_wtime : has_btime;

    if (movetime_ms > 0) {
        hard_limit_ms = std::max(2, movetime_ms - 8);
        movetime_ms = static_cast<int>(hard_limit_ms);
    } else if (!infinite && nodes_lim == 0 && !has_depth && mate_lim == 0) {
        int my_time = (b.side == WHITE) ? wtime : btime;
        int my_inc  = (b.side == WHITE) ? winc  : binc;
        if (has_clock) {
            if (my_time <= 0) {
                movetime_ms = 2;
                hard_limit_ms = 2;
            } else {
                int avail = std::max(2, my_time - MOVE_OVERHEAD_MS);
                int div = (movestogo > 0) ? std::max(2, movestogo + 1) : 26;
                bool low_time = (my_time < 500) || (my_time < 3 * my_inc);
                int inc_pct = low_time ? 50 : 65;
                int alloc = (avail / div) + (my_inc * inc_pct) / 100;
                int hard_cap = std::max(2, my_time - MOVE_OVERHEAD_MS - 40);
                int max_safe = low_time
                    ? std::max(2, (hard_cap * 30) / 100)
                    : std::min(hard_cap, std::max(2, (avail * 45) / 100));
                int base_ms = std::max(2, std::min(alloc, max_safe));
                movetime_ms = base_ms;
                tm_dyn = true;
                long long hard_mult = low_time ? 200LL : 260LL;
                long long opt_mult  = low_time ? 100LL : 120LL;
                hard_limit_ms = std::min(static_cast<long long>(hard_cap),
                                         std::max(static_cast<long long>(base_ms), std::min((static_cast<long long>(base_ms) * hard_mult) / 100LL, static_cast<long long>(max_safe))));
                opt_limit_ms = std::min(hard_limit_ms, std::max(2LL, (static_cast<long long>(base_ms) * opt_mult) / 100LL));
            }
        } else if (!ponder) {
            max_depth = 8;
        }
    }

    if (ponder) {
        st.ponder_hard_ms = hard_limit_ms;
        st.ponder_opt_ms = opt_limit_ms;
        st.ponder_tm_dynamic = tm_dyn;
        TM_DYNAMIC = false;
        TM_OPT_MS = 0;
        HARD_DEADLINE_MS = 0;
        DEADLINE_MS = 0;
        SEARCH_TIMER_START_MS.store(go_start_ms, std::memory_order_relaxed);
    } else {
        TM_DYNAMIC = tm_dyn;
        TM_OPT_MS = opt_limit_ms;
        HARD_DEADLINE_MS = (hard_limit_ms > 0 && !infinite) ? (go_start_ms + hard_limit_ms) : 0;
        SEARCH_TIMER_START_MS.store(go_start_ms, std::memory_order_relaxed);
    }

    // Observe opponent reply only when AdaptiveMode is enabled
    if (OPPONENT_TRACKER.opt_adaptive_mode && has_last && last_m && !GLOBAL_STOP.load(std::memory_order_relaxed)) {
        int cur_ev = 0;
        SearchWorker *w0 = WORKERS[0];
        if (w0) {
            w0->nnue = ACTIVE_NNUE;
            w0->nnue_blend_pct = (ACTIVE_NNUE && ACTIVE_NNUE->loaded) ? NNUE_BLEND_PCT.load(std::memory_order_relaxed) : 0;
            w0->search_mode = MODE_STANDARD;
            w0->tt_salt = 0ULL;
            w0->root_side = b.side;
            w0->nodes = 0;
            w0->use_local_stop = true;
            w0->local_stop = false;
            w0->node_limit = 3000;
            long long probe_cap = (movetime_ms > 0) ? std::max(2LL, std::min(15LL, static_cast<long long>(movetime_ms) / 6)) : 15LL;
            long long probe_dl = now_ms() + probe_cap;
            if (HARD_DEADLINE_MS > 0 && probe_dl > HARD_DEADLINE_MS) probe_dl = HARD_DEADLINE_MS;
            w0->local_deadline_ms = probe_dl;
            nnue_refresh_slot(*w0, 0, b);
            w0->root_static_eval = in_check(b, b.side) ? 0 : evaluate(*w0, b, 0);
            if (!ponder && (movetime_ms == 0 || movetime_ms >= 45) && (HARD_DEADLINE_MS == 0 || now_ms() < HARD_DEADLINE_MS)) {
                cur_ev = alpha_beta(*w0, b, 3, -INF, INF, 0, true, 0, 0, 3, false, 0);
                if (w0->local_stop || std::abs(cur_ev) >= INF - 100) cur_ev = w0->root_static_eval;
            } else {
                cur_ev = w0->root_static_eval;
            }
            w0->local_deadline_ms = 0;
            w0->node_limit = 0;
            w0->local_stop = false;
        }
        int opp_pr = move_is_promo(last_m) ? move_promo_piece(last_m) : 0;
        OPPONENT_TRACKER.observe_opponent(prev_h, move_from(last_m), move_to(last_m), opp_pr, cur_ev, true);
    }

    if (OPPONENT_TRACKER.opt_adaptive_mode || OPPONENT_TRACKER.opt_survival_mode || OPPONENT_TRACKER.opt_predator_mode) {
        char tel[256];
        OPPONENT_TRACKER.format_telemetry(tel, static_cast<int>(sizeof(tel)));
        std::lock_guard<std::mutex> lk(st.io_mtx);
        std::printf("info string %s\n", tel);
        std::fflush(stdout);
    }

    Move pseudo[256], legal[256];
    int pcnt = generate_pseudo_moves(b, pseudo, false);
    int lcnt = 0;
    for (int i = 0; i < pcnt; ++i) {
        Board nb = b;
        if (make_move(nb, pseudo[i])) legal[lcnt++] = pseudo[i];
    }

    if (!searchmoves_toks.empty() && lcnt > 0) {
        Move filtered[256];
        int fcnt = 0;
        for (const std::string &sm : searchmoves_toks) {
            Move parsed = parse_uci_move(b, sm);
            if (!parsed) continue;
            bool already = false;
            for (int j = 0; j < fcnt; ++j) if (filtered[j] == parsed) { already = true; break; }
            if (!already) filtered[fcnt++] = parsed;
        }
        if (fcnt > 0) {
            for (int j = 0; j < fcnt; ++j) legal[j] = filtered[j];
            lcnt = fcnt;
        }
    }

    if (lcnt == 0) {
        if (infinite || PONDERING.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(st.wait_mtx);
            st.wait_cv.wait(lk, [&]() {
                return GLOBAL_STOP.load(std::memory_order_acquire) ||
                       (!infinite && !PONDERING.load(std::memory_order_acquire));
            });
        }
        std::lock_guard<std::mutex> lk(st.io_mtx);
        std::printf("bestmove 0000\n");
        std::fflush(stdout);
        st.searching.store(false, std::memory_order_release);
        st.wait_cv.notify_all();
        return;
    }

    ROOT_RULE50 = rule50_now;
    GLOBAL_NODE_LIMIT.store((nodes_lim > 0) ? nodes_lim : 0LL, std::memory_order_relaxed);

    SearchControl ctrl;
    ctrl.emit_uci_info = true;
    ctrl.go_start_ms = go_start_ms;
    ctrl.io_mtx = &st.io_mtx;
    ctrl.mate_limit = mate_lim;
    ctrl.is_infinite = infinite;

    int scores[256] = {};
    SearchWorker *best_w = nullptr;
    int best_i = search_timed(
        b, lcnt, legal,
        infinite ? MAX_PLY : max_depth,
        (infinite || ponder) ? 0 : movetime_ms,
        scores, &ctrl, &best_w
    );

    if (infinite || PONDERING.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lk(st.wait_mtx);
        st.wait_cv.wait(lk, [&]() {
            return GLOBAL_STOP.load(std::memory_order_acquire) ||
                   (!infinite && !PONDERING.load(std::memory_order_acquire));
        });
    }

    GLOBAL_NODE_LIMIT.store(0, std::memory_order_relaxed);
    HARD_DEADLINE_MS = 0;
    TM_DYNAMIC = false;
    TM_OPT_MS = 0;
    PONDERING.store(false, std::memory_order_relaxed);

    if (best_i < 0 || best_i >= lcnt) best_i = 0;
    Move best_mv = legal[best_i];
    Move pv1 = (LAST_SEARCH_PV0 == best_mv) ? LAST_SEARCH_PV1 : 0;
    if (pv1) {
        Board after = b;
        if (!make_move(after, best_mv) || !is_pseudo_legal(after, pv1)) pv1 = 0;
        else {
            Board after2 = after;
            if (!make_move(after2, pv1)) pv1 = 0;
        }
    }

    if (OPPONENT_TRACKER.opt_adaptive_mode) {
        if (has_last && last_m) OPPONENT_TRACKER.refine_post_search_eval(LAST_SEARCH_NEUTRAL_EVAL);
        Board after = b;
        U64 post_h = make_move(after, best_mv) ? after.hash : 0ULL;
        OPPONENT_TRACKER.commit_our_search(post_h, b.side, best_mv, pv1, LAST_SEARCH_NEUTRAL_EVAL);
    }

    std::string bm_str = move_to_uci(best_mv);
    std::string pv1_str = pv1 ? move_to_uci(pv1) : "";

    {
        std::lock_guard<std::mutex> lk(st.io_mtx);
        if (st.opt_ponder && !pv1_str.empty()) {
            std::printf("bestmove %s ponder %s\n", bm_str.c_str(), pv1_str.c_str());
        } else {
            std::printf("bestmove %s\n", bm_str.c_str());
        }
        std::fflush(stdout);
    }
    st.searching.store(false, std::memory_order_release);
    st.wait_cv.notify_all();
}

int uci_main(int argc, char **argv) {
    init_tables();
    set_threads(1);
    try_autoload_default_nnue((argc > 0) ? argv[0] : nullptr);

    if (argc >= 2) {
        std::string cmd = uci_lower(argv[1]);
        if (cmd == "bench") {
            int d = (argc >= 3) ? std::max(1, std::min(32, std::atoi(argv[2]))) : 10;
            if (argc >= 4) load_nnue_file(argv[3]);
            run_bench(d);
            free_workers();
            free_tt();
            free_nnue_object();
            return 0;
        }
        if (cmd == "datagen") {
            std::vector<std::string> dargs;
            for (int i = 2; i < argc; ++i) dargs.emplace_back(argv[i]);
            uci_parse_and_run_datagen(dargs);
            free_workers();
            free_tt();
            free_nnue_object();
            return 0;
        }
    }

    UciState st;
    std::string line;
    while (std::getline(std::cin, line)) {
        line = uci_trim(line);
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::vector<std::string> toks;
        std::string tk;
        while (iss >> tk) toks.push_back(tk);
        if (toks.empty()) continue;

        std::string cmd = uci_lower(toks[0]);

        if (cmd == "uci") {
            std::lock_guard<std::mutex> lk(st.io_mtx);
            std::printf("id name Tulpar 1.0\n");
            std::printf("id author Seref Gul\n");
            std::printf("option name Threads type spin default 1 min 1 max %d\n", MAX_THREADS);
            std::printf("option name Hash type spin default 32 min 1 max 4096\n");
            std::printf("option name Clear Hash type button\n");
            std::printf("option name Ponder type check default false\n");
            std::printf("option name Move Overhead type spin default 20 min 0 max 500\n");
#if defined(TULPAR_EMBED_NNUE)
            std::printf("option name EvalFile type string default <embedded>\n");
#else
            std::printf("option name EvalFile type string default <empty>\n");
#endif
            std::printf("option name NNUEBlend type spin default 100 min 0 max 100\n");
            std::printf("option name AdaptiveMode type check default false\n");
            std::printf("option name SurvivalMode type check default false\n");
            std::printf("option name PredatorMode type check default false\n");
            std::printf("option name LossPenaltyK type spin default 35 min 10 max 100\n");
#ifdef TUNE
            for (int i = 0; i < tune_count(); ++i) {
                char nbuf[128] = {};
                int dv = 0, mnv = 0, mxv = 0;
                if (tune_get_meta(i, nbuf, sizeof(nbuf), &dv, &mnv, &mxv)) {
                    std::printf("option name %s type spin default %d min %d max %d\n", nbuf, dv, mnv, mxv);
                }
            }
#endif
            std::printf("uciok\n");
            std::fflush(stdout);
        } else if (cmd == "isready") {
            ensure_tt_allocated();
            ensure_workers(NUM_THREADS);
            std::lock_guard<std::mutex> lk(st.io_mtx);
            std::printf("readyok\n");
            std::fflush(stdout);
        } else if (cmd == "stop") {
            GLOBAL_STOP.store(true, std::memory_order_release);
            PONDERING.store(false, std::memory_order_release);
            st.wait_cv.notify_all();
            st.join_search();
        } else if (cmd == "ponderhit") {
            long long now = now_ms();
            SEARCH_TIMER_START_MS.store(now, std::memory_order_relaxed);
            TM_DYNAMIC = st.ponder_tm_dynamic;
            TM_OPT_MS = st.ponder_opt_ms;
            HARD_DEADLINE_MS = (st.ponder_hard_ms > 0) ? (now + st.ponder_hard_ms) : 0;
            DEADLINE_MS = HARD_DEADLINE_MS;
            st.go_is_ponder = false;
            PONDERING.store(false, std::memory_order_release);
            st.wait_cv.notify_all();
        } else if (cmd == "quit") {
            st.wait_bounded_or_stop(true);
            break;
        } else if (cmd == "ucinewgame") {
            st.wait_bounded_or_stop();
            ensure_tt_allocated();
            clear_search_caches();
            clear_tt();
            setup_startpos(st.cur_board);
            st.prev_hash = 0ULL;
            st.last_move = 0;
            st.has_last_move = false;
            st.rule50 = 0;
        } else if (cmd == "setoption") {
            st.wait_bounded_or_stop();

            std::string opt_name, opt_val;
            bool in_name = false, in_val = false;
            for (size_t i = 1; i < toks.size(); ++i) {
                std::string tl = uci_lower(toks[i]);
                if (tl == "name" && !in_val) { in_name = true; continue; }
                if (tl == "value" && in_name) { in_name = false; in_val = true; continue; }
                if (in_name) { if (!opt_name.empty()) opt_name += " "; opt_name += toks[i]; }
                else if (in_val) { if (!opt_val.empty()) opt_val += " "; opt_val += toks[i]; }
            }
            std::string nl = uci_lower(opt_name);
            std::string vl = uci_lower(opt_val);
            bool bval = (vl == "true" || vl == "1" || vl == "on");

            if (nl == "threads") {
                set_threads(std::atoi(opt_val.c_str()));
            } else if (nl == "hash") {
                set_hash_mb(std::atoi(opt_val.c_str()));
            } else if (nl == "clear hash") {
                clear_search_caches();
                clear_tt();
            } else if (nl == "ponder") {
                st.opt_ponder = bval;
            } else if (nl == "move overhead") {
                MOVE_OVERHEAD_MS = std::max(0, std::min(500, std::atoi(opt_val.c_str())));
            } else if (nl == "evalfile") {
                if (opt_val.empty() || vl == "<empty>" || vl == "<embedded>" || vl == "default") {
#if defined(TULPAR_EMBED_NNUE)
                    load_embedded_nnue();
#else
                    unload_nnue();
#endif
                    st.eval_file_opt.clear();
                } else if (vl == "none") {
                    unload_nnue();
                    st.eval_file_opt.clear();
                } else {
                    if (load_nnue_file(opt_val.c_str())) {
                        st.eval_file_opt = opt_val;
                        std::printf("info string loaded EvalFile=%s\n", opt_val.c_str());
                    } else {
                        std::printf("info string error: could not load EvalFile=%s\n", opt_val.c_str());
                    }
                    std::fflush(stdout);
                }
                TT_AGE.fetch_add(1, std::memory_order_relaxed);
                for (int i = 0; i < MAX_THREADS; ++i) if (WORKERS[i]) std::memset(WORKERS[i]->eval_tt, 0, sizeof(WORKERS[i]->eval_tt));
            } else if (nl == "nnueblend") {
                set_nnue_blend(std::atoi(opt_val.c_str()));
                for (int i = 0; i < MAX_THREADS; ++i) if (WORKERS[i]) std::memset(WORKERS[i]->eval_tt, 0, sizeof(WORKERS[i]->eval_tt));
            } else if (nl == "adaptivemode") {
                OPPONENT_TRACKER.opt_adaptive_mode = bval;
            } else if (nl == "survivalmode") {
                OPPONENT_TRACKER.opt_survival_mode = bval;
            } else if (nl == "predatormode") {
                OPPONENT_TRACKER.opt_predator_mode = bval;
            } else if (nl == "losspenaltyk") {
                OPPONENT_TRACKER.opt_loss_penalty_k_x10 = std::max(10, std::min(100, std::atoi(opt_val.c_str())));
            }
#ifdef TUNE
            else {
                tune_set(opt_name.c_str(), std::atoi(opt_val.c_str()));
            }
#endif
        } else if (cmd == "position") {
            st.wait_bounded_or_stop();

            Board b;
            setup_startpos(b);
            int r50 = 0;
            size_t idx = 1;
            if (idx < toks.size() && uci_lower(toks[idx]) == "startpos") {
                idx++;
            } else if (idx < toks.size() && uci_lower(toks[idx]) == "fen") {
                idx++;
                std::string fen;
                int fparts = 0;
                while (idx < toks.size() && uci_lower(toks[idx]) != "moves") {
                    if (!fen.empty()) fen += " ";
                    fen += toks[idx];
                    if (fparts == 4) r50 = std::max(0, std::atoi(toks[idx].c_str()));
                    fparts++;
                    idx++;
                }
                if (!fen.empty()) setup_fen(b, fen.c_str());
            }

            U64 hist[512];
            int hist_n = 0;
            U64 prev_h = 0ULL;
            Move last_m = 0;
            bool has_last = false;

            if (idx < toks.size() && uci_lower(toks[idx]) == "moves") {
                idx++;
                for (; idx < toks.size(); ++idx) {
                    Move m = parse_uci_move(b, toks[idx]);
                    if (!m) break;
                    prev_h = b.hash;
                    last_m = m;
                    has_last = true;
                    if (b.piece_on[move_from(m)] == PAWN || move_is_capture(m)) {
                        r50 = 0;
                        hist_n = 0;
                    } else {
                        r50++;
                        if (hist_n < 512) hist[hist_n++] = b.hash;
                    }
                    make_move(b, m);
                }
            }
            set_game_history(hist, hist_n);
            st.cur_board = b;
            st.prev_hash = prev_h;
            st.last_move = last_m;
            st.has_last_move = has_last;
            st.rule50 = r50;
        } else if (cmd == "go") {
            long long go_start_ms = now_ms();
            st.wait_bounded_or_stop();

            bool is_inf = false, is_pon = false, has_d = false, has_n = false, has_clk = false;
            int mt_ms = 0;
            for (size_t i = 1; i < toks.size(); ++i) {
                std::string tl = uci_lower(toks[i]);
                if (tl == "infinite") is_inf = true;
                else if (tl == "ponder") is_pon = true;
                else if (tl == "depth") has_d = true;
                else if (tl == "nodes") has_n = true;
                else if (tl == "wtime" || tl == "btime") has_clk = true;
                else if (tl == "movetime" && i + 1 < toks.size()) mt_ms = std::atoi(toks[++i].c_str());
            }
            st.go_is_infinite = is_inf;
            st.go_is_ponder = is_pon;
            st.go_is_bounded_cli = !is_inf && !is_pon && !has_clk && (has_d || has_n || (mt_ms > 0 && mt_ms <= 2000));

            GLOBAL_STOP.store(false, std::memory_order_release);
            PONDERING.store(is_pon, std::memory_order_release);
            st.searching.store(true, std::memory_order_release);
            st.search_thread = std::thread(uci_do_go, std::ref(st), toks, go_start_ms);
        } else if (cmd == "bench") {
            st.wait_bounded_or_stop();
            int d = (toks.size() >= 2) ? std::max(1, std::min(32, std::atoi(toks[1].c_str()))) : 10;
            run_bench(d);
        } else if (cmd == "datagen") {
            st.wait_bounded_or_stop();
            std::vector<std::string> dargs(toks.begin() + 1, toks.end());
            uci_parse_and_run_datagen(dargs);
        }
    }

    if (st.searching.load(std::memory_order_acquire) && (st.go_is_infinite || st.go_is_ponder)) {
        GLOBAL_STOP.store(true, std::memory_order_release);
        PONDERING.store(false, std::memory_order_release);
        st.wait_cv.notify_all();
    }
    st.join_search();
    stop_smp_pool();
    free_workers();
    free_tt();
    free_nnue_object();
    return 0;
}
