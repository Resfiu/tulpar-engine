/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef TULPAR_DATAGEN_H
#define TULPAR_DATAGEN_H

#include <cstdint>

long long run_datagen(
    const char *out_path, int num_games, int threads,
    int nodes_per_move, int fixed_depth, int open_plies,
    uint64_t seed, long long max_positions, int verbose
);

#endif // TULPAR_DATAGEN_H
