/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef TULPAR_EVAL_H
#define TULPAR_EVAL_H

#include "nnue.h"

struct SearchWorker;

struct PawnHashEntry {
    U64 wp;
    U64 bp;
    U64 w_att;
    U64 b_att;
    int16_t mg_diff;
    int16_t eg_diff;
    bool valid;
};

struct EvalHashEntry {
    U64 key;
    int16_t score;
    uint8_t vol;
    uint8_t wdl_win;
    uint8_t wdl_loss;
    uint8_t has_wdl;
};
static_assert(sizeof(EvalHashEntry) == 16, "EvalHashEntry must remain 16 bytes");

struct OpponentTracker {
    bool opt_adaptive_mode;
    bool opt_survival_mode;
    bool opt_predator_mode;
    int  opt_loss_penalty_k_x10;

    bool has_prev_search;
    Move last_our_move;
    Move expected_opp_move;
    U64  expected_pre_opp_hash;
    int  prev_eval_cp;
    int  tracked_side;

    double pv_match_ema;
    double depth_shock_ema;
    double threat_index;
    int    adaptive_mode;

    bool pv_observed_turn;
    bool shock_observed_turn;
    int  observations;
    int  last_pv_matched;
    int  last_eval_drop_cp;
    int  last_shock_hit;
    int  shock_streak;

    OpponentTracker() {
        opt_adaptive_mode = false; // Neutral deterministic tournament default
        opt_survival_mode = false;
        opt_predator_mode = false;
        opt_loss_penalty_k_x10 = 35;
        reset();
    }

    void reset();
    int effective_mode() const;
    double loss_penalty_k() const { return static_cast<double>(opt_loss_penalty_k_x10) * 0.1; }
    int active_contempt_cp() const;
    void recompute_threat_and_mode();
    int observe_opponent(U64 pre_opp_hash, int opp_from, int opp_to, int opp_promo, int current_eval_cp, bool has_eval);
    void refine_post_search_eval(int post_search_neutral_cp);
    void commit_our_search(U64 post_our_move_hash, int our_side, Move our_best_move, Move expected_reply_pv1, int neutral_eval_cp);
    int format_telemetry(char *buf, int buf_size) const;
};

extern OpponentTracker OPPONENT_TRACKER;

int evaluate_hce(SearchWorker &w, const Board &b);
int draw_score(const SearchWorker &w, const Board &b);
int compute_material_score(const Board &b);
int apply_mode_eval_adjustment(
    const SearchWorker &w, const Board &b, int base_eval,
    bool has_direct_wdl = false, double pw_stm = 0.0, double pd_stm = 1.0, double pl_stm = 0.0
);
int apply_material_scale(const Board &b, int eval);
int apply_rule50_dampening(const Board &b, int eval);
int evaluate(SearchWorker &w, const Board &b, int acc_ply, int alpha = -INF, int beta = INF, int *out_vol = nullptr);

#endif // TULPAR_EVAL_H
