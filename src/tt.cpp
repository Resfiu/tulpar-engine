/*
 * Tulpar — UCI Chess Engine
 * Copyright (C) 2026 Seref Gul
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "tt.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32) || defined(_WIN64)
#include <malloc.h>
#elif defined(__linux__)
#include <sys/mman.h>
#endif

TTBucket *TT = nullptr;
size_t TT_BUCKET_COUNT = 0;
size_t TT_BUCKET_MASK = 0;
alignas(64) std::atomic<uint8_t> TT_AGE{1};
bool TT_USING_LARGE_PAGES = false;
int TT_CONFIGURED_MB = 32;

static int TT_ALLOC_KIND = 0;
static size_t TT_ALLOC_BYTES = 0;

static void free_tt_huge_pages() {
    if (!TT) return;
#if defined(_WIN32) || defined(_WIN64)
    if (TT_ALLOC_KIND == 1) VirtualFree(TT, 0, MEM_RELEASE);
    else if (TT_ALLOC_KIND == 2) _aligned_free(TT);
    else if (TT_ALLOC_KIND == 5) delete[] TT;
#elif defined(__linux__)
    if (TT_ALLOC_KIND == 3) munmap(TT, TT_ALLOC_BYTES);
    else if (TT_ALLOC_KIND == 4) std::free(TT);
    else if (TT_ALLOC_KIND == 5) delete[] TT;
#else
    if (TT_ALLOC_KIND == 4) std::free(TT);
    else if (TT_ALLOC_KIND == 5) delete[] TT;
#endif
    TT = nullptr;
    TT_ALLOC_KIND = 0;
    TT_ALLOC_BYTES = 0;
    TT_USING_LARGE_PAGES = false;
}

static TTBucket *alloc_tt_huge_pages(size_t bucket_count, bool &used_large_pages) {
    used_large_pages = false;
    const size_t bytes = bucket_count * sizeof(TTBucket);
    const size_t align_2mb = 2ULL * 1024ULL * 1024ULL;
    void *mem = nullptr;

#if defined(_WIN32) || defined(_WIN64)
    SIZE_T lp_min = GetLargePageMinimum();
    if (lp_min > 0 && bytes >= align_2mb) {
        size_t lp_bytes = ((bytes + static_cast<size_t>(lp_min) - 1) / static_cast<size_t>(lp_min)) * static_cast<size_t>(lp_min);
        mem = VirtualAlloc(nullptr, lp_bytes, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
        if (mem) {
            used_large_pages = true;
            TT_ALLOC_KIND = 1;
            TT_ALLOC_BYTES = lp_bytes;
            return static_cast<TTBucket *>(mem);
        }
    }
    mem = _aligned_malloc(bytes, align_2mb);
    if (mem) {
        std::memset(mem, 0, bytes);
        TT_ALLOC_KIND = 2;
        TT_ALLOC_BYTES = bytes;
        return static_cast<TTBucket *>(mem);
    }
#elif defined(__linux__)
    #ifdef MAP_HUGETLB
    if (bytes >= align_2mb) {
        mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
        if (mem && mem != MAP_FAILED) {
            used_large_pages = true;
            TT_ALLOC_KIND = 3;
            TT_ALLOC_BYTES = bytes;
            return static_cast<TTBucket *>(mem);
        }
        mem = nullptr;
    }
    #endif
    if (posix_memalign(&mem, align_2mb, bytes) == 0 && mem) {
        #ifdef MADV_HUGEPAGE
        if (madvise(mem, bytes, MADV_HUGEPAGE) == 0) used_large_pages = true;
        #endif
        std::memset(mem, 0, bytes);
        TT_ALLOC_KIND = 4;
        TT_ALLOC_BYTES = bytes;
        return static_cast<TTBucket *>(mem);
    }
#else
    if (posix_memalign(&mem, 64, bytes) == 0 && mem) {
        std::memset(mem, 0, bytes);
        TT_ALLOC_KIND = 4;
        TT_ALLOC_BYTES = bytes;
        return static_cast<TTBucket *>(mem);
    }
#endif
    TT_ALLOC_KIND = 5;
    TT_ALLOC_BYTES = bytes;
    return new TTBucket[bucket_count]();
}

static size_t compute_buckets_for_mb(int hash_mb) {
    int clamped_mb = std::max(1, std::min(4096, hash_mb));
    size_t max_buckets = (static_cast<size_t>(clamped_mb) * 1024ULL * 1024ULL) / sizeof(TTBucket);
    size_t nb = 1ULL << 14; // 16384 buckets = 1 MB
    while ((nb << 1) <= max_buckets) nb <<= 1;
    return nb;
}

void ensure_tt_allocated() {
    size_t nb = compute_buckets_for_mb(TT_CONFIGURED_MB);
    if (TT && nb == TT_BUCKET_COUNT) return;
    free_tt_huge_pages();
    TT_BUCKET_COUNT = nb;
    TT_BUCKET_MASK = nb - 1;
    TT = alloc_tt_huge_pages(TT_BUCKET_COUNT, TT_USING_LARGE_PAGES);
    TT_AGE.store(1, std::memory_order_relaxed);
}

void set_hash_mb(int hash_mb) {
    TT_CONFIGURED_MB = std::max(1, std::min(4096, hash_mb));
    if (TT != nullptr) {
        ensure_tt_allocated();
    }
}

void clear_tt() {
    ensure_tt_allocated();
    if (TT) {
        std::memset(TT, 0, TT_BUCKET_COUNT * sizeof(TTBucket));
    }
    TT_AGE.store(1, std::memory_order_relaxed);
}

void free_tt() {
    free_tt_huge_pages();
    TT_BUCKET_COUNT = 0;
    TT_BUCKET_MASK = 0;
}

int tt_hashfull() {
    if (!TT || TT_BUCKET_COUNT == 0) return 0;
    uint8_t age = TT_AGE.load(std::memory_order_relaxed);
    size_t check_buckets = std::min<size_t>(250, TT_BUCKET_COUNT);
    int used = 0;
    for (size_t i = 0; i < check_buckets; ++i) {
        const TTBucket &b = TT[i];
        for (int s = 0; s < 4; ++s) {
            U64 d  = __atomic_load_n(&b.slots[s].data, __ATOMIC_RELAXED);
            U64 kx = __atomic_load_n(&b.slots[s].key_xor_data, __ATOMIC_RELAXED);
            if ((kx != 0ULL || d != 0ULL) && tt_age(d) == age) {
                ++used;
            }
        }
    }
    if (check_buckets < 250) {
        used = static_cast<int>((used * 250ULL) / check_buckets);
    }
    return std::max(0, std::min(1000, used));
}
