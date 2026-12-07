/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef TULPAR_TT_H
#define TULPAR_TT_H

#include "types.h"
#include <atomic>

enum TTBound : int {
    TT_EXACT = 0,
    TT_LOWER = 1,
    TT_UPPER = 2
};

struct TTEntry {
    U64 key_xor_data;
    U64 data;
};

struct alignas(64) TTBucket {
    TTEntry slots[4];
};
static_assert(sizeof(TTBucket) == 64, "TTBucket must match 64-byte cache line");

extern TTBucket *TT;
extern size_t TT_BUCKET_COUNT;
extern size_t TT_BUCKET_MASK;
extern std::atomic<uint8_t> TT_AGE;
extern bool TT_USING_LARGE_PAGES;
extern int TT_CONFIGURED_MB;

void ensure_tt_allocated();
void set_hash_mb(int hash_mb);
void clear_tt();
void free_tt();
int  tt_hashfull();

inline void tt_prefetch(U64 tkey) {
    __builtin_prefetch(&TT[tkey & TT_BUCKET_MASK], 0, 3);
}

inline U64 pack_tt_data(int16_t score, int8_t depth, uint8_t flag, uint8_t age, Move best_move, bool tt_pv = false) {
    return static_cast<uint64_t>(static_cast<uint16_t>(score))
         | (static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 16)
         | (static_cast<uint64_t>(flag & 3) << 24)
         | (static_cast<uint64_t>(age) << 26)
         | (static_cast<uint64_t>(best_move) << 34)
         | (static_cast<uint64_t>(tt_pv ? 1ULL : 0ULL) << 50);
}

inline int     tt_score(U64 d)   { return static_cast<int>(static_cast<int16_t>(d & 0xFFFFULL)); }
inline int     tt_depth(U64 d)   { return static_cast<int>(static_cast<int8_t>((d >> 16) & 0xFFULL)); }
inline int     tt_flag(U64 d)    { return static_cast<int>((d >> 24) & 3ULL); }
inline uint8_t tt_age(U64 d)     { return static_cast<uint8_t>((d >> 26) & 0xFFULL); }
inline Move    tt_move_of(U64 d) { return static_cast<Move>((d >> 34) & 0xFFFFULL); }
inline bool    tt_was_pv(U64 d)  { return ((d >> 50) & 1ULL) != 0ULL; }

inline bool tt_probe(U64 hash, int &out_score, int &out_depth, int &out_flag, Move &out_move, bool *out_pv = nullptr) {
    const TTBucket &bucket = TT[hash & TT_BUCKET_MASK];
    for (int s = 0; s < 4; ++s) {
        U64 d  = __atomic_load_n(&bucket.slots[s].data, __ATOMIC_RELAXED);
        U64 kx = __atomic_load_n(&bucket.slots[s].key_xor_data, __ATOMIC_RELAXED);
        if ((kx ^ d) == hash) {
            out_score = tt_score(d);
            out_depth = tt_depth(d);
            out_flag  = tt_flag(d);
            out_move  = tt_move_of(d);
            if (out_pv) *out_pv = tt_was_pv(d);
            return true;
        }
    }
    if (out_pv) *out_pv = false;
    return false;
}

inline void tt_store(U64 hash, int16_t score, int8_t depth, uint8_t flag, Move best_move, bool tt_pv = false) {
    uint8_t age = TT_AGE.load(std::memory_order_relaxed);
    TTBucket &bucket = TT[hash & TT_BUCKET_MASK];
    int rep_idx = 0;
    int worst_prio = 100000;
    U64 existing_d = 0;
    bool same_key = false;

    for (int s = 0; s < 4; ++s) {
        U64 d  = __atomic_load_n(&bucket.slots[s].data, __ATOMIC_RELAXED);
        U64 kx = __atomic_load_n(&bucket.slots[s].key_xor_data, __ATOMIC_RELAXED);
        U64 k = kx ^ d;
        if (k == hash) {
            rep_idx = s;
            existing_d = d;
            same_key = true;
            break;
        }
        if (kx == 0ULL && d == 0ULL) {
            rep_idx = s;
            break;
        }
        int prio = tt_depth(d) + (tt_was_pv(d) ? 2 : 0) - (tt_age(d) != age ? 16 : 0);
        if (prio < worst_prio) {
            worst_prio = prio;
            rep_idx = s;
        }
    }

    if (!same_key || flag == TT_EXACT || depth >= tt_depth(existing_d) - 1 || tt_age(existing_d) != age) {
        Move keep_move = best_move ? best_move : (same_key ? tt_move_of(existing_d) : 0);
        bool keep_pv = tt_pv || (same_key && tt_was_pv(existing_d));
        U64 new_d = pack_tt_data(score, depth, flag, age, keep_move, keep_pv);
        if (!same_key || new_d != existing_d) {
            __atomic_store_n(&bucket.slots[rep_idx].key_xor_data, hash ^ new_d, __ATOMIC_RELAXED);
            __atomic_store_n(&bucket.slots[rep_idx].data, new_d, __ATOMIC_RELAXED);
        }
    }
}

#endif // TULPAR_TT_H
