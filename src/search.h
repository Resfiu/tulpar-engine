/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef TULPAR_SEARCH_H
#define TULPAR_SEARCH_H

#include "eval.h"
#include "tt.h"
#include <atomic>
#include <mutex>

struct alignas(64) SearchWorker {
    int tid;
    long long nodes;
    int seldepth;
    long long node_limit;
    long long local_deadline_ms;
    int completed_depth;
    int best_idx;
    int best_total_score;
    int best_raw_score;
    int root_side;
    int root_static_eval;
    int search_mode;
    int last_search_mode;
    double loss_penalty_k;
    int root_phase;
    int root_queens;
    int root_opp_queens;
    int root_opp_rooks;
    Move root_pv_move;
    Move root_ponder_move;
    Move root_pv[MAX_PV_PLY];
    int  root_pv_len;
    U64 tt_salt;
    const NNUEWeights *nnue;
    int nnue_blend_pct;
    bool use_local_stop;
    bool local_stop;
    int root_scores[256];
    Move pv_table[MAX_PV_PLY][MAX_PV_PLY];
    int  pv_len[MAX_PV_PLY];
    Move killers[128][2];
    Move counter_moves[2][64][64];
    int history[2][64][64];
    int16_t cont_hist[12][64][6][64];
    int16_t cap_history[2][6][64][6];
    int16_t pawn_corr[2][CORR_SIZE];
    int16_t nonpawn_corr[2][2][CORR_SIZE];
    int16_t minor_corr[2][CORR_SIZE];
    int16_t major_corr[2][CORR_SIZE];
    int16_t cont_corr[2][12][64];
    uint8_t move_piece_stack[128];
    uint8_t move_color_stack[128];
    uint8_t move_to_stack[128];
    U64 path_hashes[128];
    int eval_stack[128];
    int cutoff_cnt[132];
    U64 game_hashes[512];
    int game_hashes_n;
    PawnHashEntry *pawn_tt;
    EvalHashEntry eval_tt[EVAL_TT_SIZE];
    NNUEAcc acc_stack[128];
    const Board *acc_board_ptr[128];
    Move acc_move[128];
    bool acc_computed[128];
    FinnyEntry finny[2][NNUE_MAX_KING_BUCKETS][2];
};

struct SearchControl {
    bool emit_uci_info = false;
    long long go_start_ms = 0;
    std::mutex *io_mtx = nullptr;
    int mate_limit = 0;
    bool is_infinite = false;
    int active_threads = 1;
};

extern SearchWorker *WORKERS[MAX_THREADS];
extern std::atomic<bool> GLOBAL_STOP;
extern std::atomic<bool> PONDERING;
extern long long DEADLINE_MS;
extern long long HARD_DEADLINE_MS;
extern long long TM_OPT_MS;
extern std::atomic<long long> SEARCH_TIMER_START_MS;
extern bool      TM_DYNAMIC;
extern int       MOVE_OVERHEAD_MS;
extern U64       GAME_HISTORY[512];
extern int       GAME_HISTORY_N;
extern int       NUM_THREADS;
extern int       ROOT_RULE50;
extern std::atomic<long long> GLOBAL_NODE_LIMIT;

extern Move LAST_SEARCH_PV0;
extern Move LAST_SEARCH_PV1;
extern int  LAST_SEARCH_NEUTRAL_EVAL;
extern U64  LAST_SEARCH_TT_SALT;

void ensure_workers(int count);
void free_workers();
void clear_worker_corr(SearchWorker *w);
void clear_search_caches();
void set_threads(int n);
void set_game_history(const uint64_t *hashes, int n);

void nnue_mark_lazy(SearchWorker &w, int child_ply, const Board *child_b, Move m);
void nnue_refresh_slot(SearchWorker &w, int acc_ply, const Board &b);
void nnue_ensure_acc(SearchWorker &w, int acc_ply);

int alpha_beta(
    SearchWorker &w, const Board &b, int depth, int alpha, int beta,
    int ply, bool allow_null, Move prev_move, Move excluded_move,
    int max_root_depth, bool cut_node, int double_exts,
    int known_in_check = -1, int prior_r = 0
);

void worker_search_loop(
    SearchWorker *w, Board root, int num_moves,
    const Move *matched_moves, int max_depth, int movetime_ms,
    const SearchControl *ctrl = nullptr
);

int search_timed(
    const Board &root, int num_moves, const Move *legal_moves,
    int max_depth, int movetime_ms, int *out_scores_cp,
    const SearchControl *ctrl = nullptr, SearchWorker **out_best_worker = nullptr
);

void stop_smp_pool();
long long get_last_search_nodes();
bool has_king_zone_threat(const Board &b, int our_side);

#endif // TULPAR_SEARCH_H
