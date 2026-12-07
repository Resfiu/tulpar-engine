#!/usr/bin/env python3
# Tulpar — Gen-3 (TULP3) NNUE Trainer & Exporter
# Copyright (C) 2026 Seref Gul
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
"""
TULPAR Gen-3 (TULP3) PyTorch 2.x High-Speed CUDA Trainer & Exact Binary Exporter
================================================================================
Target Architecture (3500+ CCRL):
  - 32 Symmetric King Buckets (horizontal mirroring: 8 ranks x 4 mirrored files = 32;
    32 * 768 = 24,576 sparse inputs) + Virtual 768 Factorization (`ft_virt`, `psqt_virt`),
    folded cleanly into the 32 buckets on export (0 runtime overhead).
  - L1 = 1024 (per perspective) int16 accumulator (QA = 255) -> Pairwise Clipped ReLU
    `clamp(a, 0, 255) * clamp(b, 0, 255) >> 9` -> 512 x 2 = 1024 uint8 in [0, 127]
    (optimal L1d/L2 cache & AVX2 `_mm256_maddubs_epi16` zero-saturation balance).
  - 8 Output Buckets, each with dedicated deep dense head:
      L2 (1024 -> 16, int8 Q=64, CReLU u8) -> L3 (16 -> 32, int8 Q=64, CReLU u8) -> 1
    + PSQT skip connection (32x768 -> 8 buckets)
    + Lightweight 1 KB WDL + Volatility head off L3(32) for SurvivalMode / telemetry
  - Inference-time material scaling in C++ `evaluate()`:
      `eval * (720 + material / 32) / 1024`
      where `material = 100*P + 450*(N+B) + 650*R + 1250*Q`.

Gen-3 Training Loss:
  - Power-law eval loss: `|p - y|^2.5` (Sharper focus on critical mid-eval errors)
  - Phase-dynamic `wdl_lambda` in `[0.35, 0.45]` (0.45 endgame -> 0.35 opening)
  - Reduced auxiliary weights (`w_wdl=0.05`, `w_vol=0.03`, no Tier-1 penalty) to maximize
    `cp_full` evaluation accuracy.
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Exact C++ TULP3 constants
G3_KING_BUCKETS = 32
G3_FEAT_DIM = G3_KING_BUCKETS * 768  # 24,576
G3_L1_DEFAULT = 1024
G3_L2_SIZE = 16
G3_L3_SIZE = 32
G3_OUT_BUCKETS = 8
G3_QA = 255
G3_Q_W = 64
G3_U_MAX = 127
G3_SCALE = 400.0

# Unified non-overlapping flags (match C++ Tulpar3Flags exactly)
T3_FLAG_WDL_VOL = 1 << 2
T3_FLAG_PSQT = 1 << 3
T3_FLAG_MAT_SCALE = 1 << 4

T8REC_HAS_MOVE = 1 << 0
T8REC_HAS_STATIC = 1 << 1

# Exact 40-byte T8BinRecord NumPy dtype (shared with existing .t8bin shards)
T8BIN_DTYPE = np.dtype(
    [
        ("occ", "<u8"),
        ("nibbles", "u1", (16,)),
        ("stm", "u1"),
        ("castle", "u1"),
        ("ep_sq", "u1"),
        ("game_wdl", "u1"),
        ("search_eval", "<i2"),
        ("static_eval", "<i2"),
        ("best_move", "<u2"),
        ("ply", "<u2"),
        ("weight_x100", "<u2"),
        ("flags", "u1"),
        ("reserved", "u1"),
    ],
    align=False,
)
assert T8BIN_DTYPE.itemsize == 40

# Exact C++ 32-king-bucket LUT: (perspective_color: 0/1, ksq: 0..63) -> (bucket: 0..31, flip: 0 or 7)
KB32_BUCKET_LUT = np.zeros((2, 64), dtype=np.int32)
KB32_FLIP_LUT = np.zeros((2, 64), dtype=np.int32)
for _c in (0, 1):
    for _ksq in range(64):
        _rksq = _ksq if _c == 0 else (_ksq ^ 56)
        _r = _rksq >> 3
        _f = _rksq & 7
        _flip = 7 if _f >= 4 else 0
        _mf = _f ^ _flip  # 0..3
        KB32_BUCKET_LUT[_c, _ksq] = (_r << 2) | _mf  # 0..31
        KB32_FLIP_LUT[_c, _ksq] = _flip


def decode_t8bin_batch_gen3(recs: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Vectorized NumPy decoder for 40-byte T8BinRecord structs ->
    exact sparse TULP3 (32 symmetric king buckets) EmbeddingBag inputs & targets.
    """
    B = len(recs)
    occ = recs["occ"]
    nib_bytes = recs["nibbles"]
    stm = recs["stm"].astype(np.int32)
    opp = stm ^ 1

    codes = np.empty((B, 32), dtype=np.int32)
    codes[:, 0::2] = nib_bytes & 0x0F
    codes[:, 1::2] = (nib_bytes >> 4) & 0x0F

    occ_u8 = np.ascontiguousarray(occ, dtype="<u8").view(np.uint8).reshape(B, 8)
    bits64 = np.unpackbits(occ_u8, axis=1, bitorder="little")
    piece_counts = bits64.sum(axis=1, dtype=np.int32)
    row_idx, sq_flat = np.nonzero(bits64)

    offsets = np.zeros(B + 1, dtype=np.int64)
    np.cumsum(piece_counts, out=offsets[1:])
    pos_in_row = np.arange(len(row_idx), dtype=np.int64) - offsets[row_idx]
    valid_mask = pos_in_row < 32
    if not np.all(valid_mask):
        row_idx = row_idx[valid_mask]
        sq_flat = sq_flat[valid_mask]
        pos_in_row = pos_in_row[valid_mask]
        piece_counts = np.minimum(piece_counts, 32)
        offsets[0] = 0
        np.cumsum(piece_counts, out=offsets[1:])

    pc_flat = codes[row_idx, pos_in_row]  # 0..11
    pcol_flat = pc_flat // 6
    pt_flat = pc_flat % 6

    wk_sq = np.full(B, 4, dtype=np.int32)
    bk_sq = np.full(B, 60, dtype=np.int32)
    wk_m = pc_flat == 5
    bk_m = pc_flat == 11
    wk_sq[row_idx[wk_m]] = sq_flat[wk_m]
    bk_sq[row_idx[bk_m]] = sq_flat[bk_m]

    us_ksq = np.where(stm == 0, wk_sq, bk_sq)
    th_ksq = np.where(opp == 0, wk_sq, bk_sq)
    us_kb = KB32_BUCKET_LUT[stm, us_ksq]
    us_fl = KB32_FLIP_LUT[stm, us_ksq]
    th_kb = KB32_BUCKET_LUT[opp, th_ksq]
    th_fl = KB32_FLIP_LUT[opp, th_ksq]

    stm_f = stm[row_idx]
    opp_f = opp[row_idx]
    us_kb_f = us_kb[row_idx]
    us_fl_f = us_fl[row_idx]
    th_kb_f = th_kb[row_idx]
    th_fl_f = th_fl[row_idx]

    us_rel_c = (pcol_flat != stm_f).astype(np.int32)
    us_rsq = np.where(stm_f == 0, sq_flat, sq_flat ^ 56) ^ us_fl_f
    us_base = (us_rel_c * 6 + pt_flat) * 64 + us_rsq
    us_feat = us_kb_f * 768 + us_base

    th_rel_c = (pcol_flat != opp_f).astype(np.int32)
    th_rsq = np.where(opp_f == 0, sq_flat, sq_flat ^ 56) ^ th_fl_f
    th_base = (th_rel_c * 6 + pt_flat) * 64 + th_rsq
    th_feat = th_kb_f * 768 + th_base

    out_buckets = np.clip((piece_counts - 2) // 4, 0, G3_OUT_BUCKETS - 1).astype(np.int64)

    sign_stm = np.where(stm == 0, 1.0, -1.0).astype(np.float32)
    search_w = recs["search_eval"].astype(np.float32)
    static_w = recs["static_eval"].astype(np.float32)
    search_stm = search_w * sign_stm

    gwdl = recs["game_wdl"].astype(np.int64)
    wdl_class = np.where(stm == 0, 2 - gwdl, gwdl)  # 0=W, 1=D, 2=L
    wdl_scalar = np.where(wdl_class == 0, 1.0, np.where(wdl_class == 1, 0.5, 0.0)).astype(np.float32)

    vol_target = np.clip(np.abs(search_w - static_w) / 200.0, 0.0, 1.0).astype(np.float32)

    rflags = recs["flags"]
    has_static = ((rflags & T8REC_HAS_STATIC) != 0).astype(np.float32)
    sample_weight = np.maximum(0.1, recs["weight_x100"].astype(np.float32) / 100.0)

    return {
        "us_feat": us_feat.astype(np.int64),
        "us_base": us_base.astype(np.int64),
        "th_feat": th_feat.astype(np.int64),
        "th_base": th_base.astype(np.int64),
        "offsets": offsets[:-1],
        "out_buckets": out_buckets,
        "search_stm": search_stm,
        "wdl_scalar": wdl_scalar,
        "wdl_class": wdl_class,
        "vol_target": vol_target,
        "has_static": has_static,
        "sample_weight": sample_weight,
    }


class T8BinGen3BatchDataset(Dataset):
    """Zero-copy np.memmap chunked batch dataset for Gen-3 (32 King Buckets)."""

    def __init__(
        self,
        paths: Sequence[Path],
        batch_size: int = 16384,
        indices: Optional[np.ndarray] = None,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.paths = [Path(p) for p in paths]
        self.mmaps: List[np.memmap] = []
        self.cum_sizes: List[int] = [0]
        for p in self.paths:
            sz = p.stat().st_size
            if sz % 40 != 0:
                raise ValueError(f"{p}: boyut 40 baytın katı değil ({sz})")
            n = sz // 40
            if n > 0:
                self.mmaps.append(np.memmap(p, dtype=T8BIN_DTYPE, mode="r", shape=(n,)))
                self.cum_sizes.append(self.cum_sizes[-1] + n)
        self.total_records = self.cum_sizes[-1]
        if self.total_records == 0:
            raise ValueError("Hiç geçerli .t8bin kaydı bulunamadı!")

        idx_dtype = np.int32 if self.total_records < (1 << 31) else np.int64
        self.indices = (
            np.arange(self.total_records, dtype=idx_dtype)
            if indices is None
            else np.asarray(indices, dtype=idx_dtype)
        )
        self.batch_size = max(1, min(batch_size, len(self.indices)))
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._perm = self.indices.copy() if self.shuffle else self.indices
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        if self.shuffle:
            rng = np.random.default_rng(self.seed + epoch * 1000003)
            np.copyto(self._perm, self.indices)
            rng.shuffle(self._perm)
        else:
            self._perm = self.indices

    def __len__(self) -> int:
        return (len(self._perm) + self.batch_size - 1) // self.batch_size

    def _gather(self, idx: np.ndarray) -> np.ndarray:
        if len(self.mmaps) == 1:
            return np.array(self.mmaps[0][idx], copy=True)
        out = np.empty(len(idx), dtype=T8BIN_DTYPE)
        for s_i, mm in enumerate(self.mmaps):
            lo, hi = self.cum_sizes[s_i], self.cum_sizes[s_i + 1]
            m = (idx >= lo) & (idx < hi)
            if np.any(m):
                out[m] = mm[idx[m] - lo]
        return out

    def __getitem__(self, batch_idx: int) -> Dict[str, torch.Tensor]:
        s = batch_idx * self.batch_size
        e = min(s + self.batch_size, len(self._perm))
        recs = self._gather(self._perm[s:e])
        decoded = decode_t8bin_batch_gen3(recs)
        return {k: torch.from_numpy(v) for k, v in decoded.items()}


class T8BinGen3ChunkDataset(Dataset):
    """
    Billion-scale (2B+ positions / 80+ GB) sequential-slice dataset for pre-shuffled .t8bin shards.
    Avoids allocating multi-GB global index arrays and avoids random 4KB SSD page faults by reading
    contiguous `batch_size` slices (1.3 MB..2.6 MB) at full NVMe sequential bandwidth, with per-epoch
    chunk-order shuffling, boundary jitter, and intra-batch permutation.
    """

    def __init__(
        self,
        paths: Sequence[Path],
        batch_size: int = 32768,
        val_Holdout_per_shard: Optional[List[Tuple[int, int]]] = None,
        is_val: bool = False,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.paths = [Path(p) for p in paths]
        self.mmaps: List[np.memmap] = []
        self.ranges: List[Tuple[int, int]] = []  # (lo, hi) active range per shard
        self.total_records = 0

        for i, p in enumerate(self.paths):
            sz = p.stat().st_size
            if sz % 40 != 0:
                raise ValueError(f"{p}: boyut 40 baytın katı değil ({sz})")
            n = sz // 40
            if n <= 0:
                continue
            self.mmaps.append(np.memmap(p, dtype=T8BIN_DTYPE, mode="r", shape=(n,)))
            if val_Holdout_per_shard is not None:
                v_cnt = val_Holdout_per_shard[i][1]
                lo, hi = (n - v_cnt, n) if is_val else (0, n - v_cnt)
            else:
                lo, hi = (0, n)
            lo = max(0, min(n, lo))
            hi = max(lo, min(n, hi))
            self.ranges.append((lo, hi))
            self.total_records += (hi - lo)

        if self.total_records == 0:
            raise ValueError("Hiç geçerli .t8bin kaydı bulunamadı!")

        self.batch_size = max(1, min(batch_size, self.total_records))
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.chunks: List[Tuple[int, int, int]] = []  # (shard_idx, start, end)
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        rng = np.random.default_rng(self.seed + epoch * 1000003)
        chunks: List[Tuple[int, int, int]] = []
        bs = self.batch_size
        for s_i, (lo, hi) in enumerate(self.ranges):
            span = hi - lo
            if span <= 0:
                continue
            # Shift chunk boundaries each epoch when shuffling so batches never repeat identically
            jitter = int(rng.integers(0, min(bs, span))) if (self.shuffle and span > bs and epoch > 0) else 0
            cur = lo + jitter
            if jitter >= bs // 4:
                chunks.append((s_i, lo, cur))
            while cur < hi:
                nxt = min(cur + bs, hi)
                if nxt - cur >= max(1, bs // 4) or not self.shuffle:
                    chunks.append((s_i, cur, nxt))
                cur = nxt
        if self.shuffle and len(chunks) > 1:
            order = rng.permutation(len(chunks))
            chunks = [chunks[int(k)] for k in order]
        self.chunks = chunks

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, batch_idx: int) -> Dict[str, torch.Tensor]:
        s_i, st, en = self.chunks[batch_idx]
        recs = np.array(self.mmaps[s_i][st:en], copy=True)
        if self.shuffle and len(recs) > 1:
            rng = np.random.default_rng(self.seed ^ (self.epoch * 1315423911 + batch_idx * 2654435761))
            rng.shuffle(recs)
        decoded = decode_t8bin_batch_gen3(recs)
        return {k: torch.from_numpy(v) for k, v in decoded.items()}


def _ste_int_quant(w: torch.Tensor, scale: float, max_int: int) -> torch.Tensor:
    """Quantization-Aware Training (QAT) STE matching C++ integer grid."""
    q = torch.clamp(torch.round(w * scale), -max_int, max_int) / scale
    return w + (q - w).detach()


def compute_material_py(board: chess.Board) -> int:
    """Exact mirror of C++ compute_material_score(b)."""
    p = len(board.pieces(chess.PAWN, chess.WHITE)) + len(board.pieces(chess.PAWN, chess.BLACK))
    n = len(board.pieces(chess.KNIGHT, chess.WHITE)) + len(board.pieces(chess.KNIGHT, chess.BLACK))
    bi = len(board.pieces(chess.BISHOP, chess.WHITE)) + len(board.pieces(chess.BISHOP, chess.BLACK))
    r = len(board.pieces(chess.ROOK, chess.WHITE)) + len(board.pieces(chess.ROOK, chess.BLACK))
    q = len(board.pieces(chess.QUEEN, chess.WHITE)) + len(board.pieces(chess.QUEEN, chess.BLACK))
    return 100 * p + 450 * (n + bi) + 650 * r + 1250 * q


def apply_material_scale_py(board: chess.Board, eval_cp: int) -> int:
    """Exact mirror of C++ apply_material_scale(b, eval) (truncation toward zero)."""
    if abs(eval_cp) >= 19800:
        return eval_cp
    mat = compute_material_py(board)
    return int((eval_cp * (720 + mat // 32)) / 1024)


class TulparGen3Net(nn.Module):
    """
    TULPAR Gen-3 (TULP3) NNUE Architecture:
      32 Symmetric King Buckets (24,576) + Virtual 768 -> L1 (1024) x 2 (QA=255)
      -> Pairwise Clipped ReLU (512 x 2 = 1024 u8 in [0, 127])
      -> 8 Output Buckets x [L2(16) -> L3(32) -> 1] (int8 Q=64, CReLU u8)
      + PSQT Skip Connection (32x768 -> 8)
      + Lightweight WDL/Volatility Head (L3(32) -> 4)
    """

    def __init__(
        self,
        l1_size: int = G3_L1_DEFAULT,
        l2_size: int = G3_L2_SIZE,
        l3_size: int = G3_L3_SIZE,
        out_buckets: int = G3_OUT_BUCKETS,
        use_psqt: bool = True,
        use_wdl_vol: bool = True,
        use_mat_scale: bool = True,
    ) -> None:
        super().__init__()
        assert l1_size % 128 == 0 and l1_size <= 3072
        assert l2_size in (16, 32) and l3_size == G3_L3_SIZE
        self.king_buckets = G3_KING_BUCKETS
        self.feat_dim = G3_FEAT_DIM
        self.l1_size = l1_size
        self.l2_size = l2_size
        self.l3_size = l3_size
        self.out_buckets = out_buckets
        self.use_psqt = bool(use_psqt)
        self.use_wdl_vol = bool(use_wdl_vol)
        self.use_mat_scale = bool(use_mat_scale)

        # Factorized Feature Transformer: 32x768 main + 768 virtual (folded on export)
        self.ft_bucket = nn.EmbeddingBag(self.feat_dim, l1_size, mode="sum")
        self.ft_virt = nn.EmbeddingBag(768, l1_size, mode="sum")
        self.ft_bias = nn.Parameter(torch.zeros(l1_size))

        # Factorized PSQT skip connection (cp units; exported * 32 as int32)
        self.psqt_bucket = nn.EmbeddingBag(self.feat_dim, out_buckets, mode="sum")
        self.psqt_virt = nn.EmbeddingBag(768, out_buckets, mode="sum")

        # Per-output-bucket multi-layer dense head: L2(1024 -> 16) -> L3(16 -> 32) -> 1
        self.l2_w = nn.Parameter(torch.empty(out_buckets, l2_size, l1_size))
        self.l2_b = nn.Parameter(torch.zeros(out_buckets, l2_size))

        self.l3_w = nn.Parameter(torch.empty(out_buckets, l3_size, l2_size))
        self.l3_b = nn.Parameter(torch.zeros(out_buckets, l3_size))

        self.out_w = nn.Parameter(torch.empty(out_buckets, l3_size))
        self.out_b = nn.Parameter(torch.zeros(out_buckets))

        # Lightweight 1 KB WDL + Volatility head off L3(32)
        self.wdl_vol_w = nn.Parameter(torch.empty(out_buckets, 4, l3_size))
        self.wdl_vol_b = nn.Parameter(torch.zeros(out_buckets, 4))

        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.ft_bucket.weight, mean=0.0, std=0.05)
            nn.init.normal_(self.ft_virt.weight, mean=0.0, std=0.10)
            nn.init.zeros_(self.ft_bias)

            nn.init.zeros_(self.psqt_bucket.weight)
            nn.init.zeros_(self.psqt_virt.weight)
            piece_val = [85.0, 320.0, 335.0, 500.0, 960.0, 0.0]
            for pt in range(6):
                self.psqt_virt.weight[pt * 64 : (pt + 1) * 64].fill_(piece_val[pt] * 0.5)
                self.psqt_virt.weight[(6 + pt) * 64 : (7 + pt) * 64].fill_(-piece_val[pt] * 0.5)

            nn.init.normal_(self.l2_w, mean=0.0, std=1.0 / math.sqrt(self.l1_size))
            nn.init.constant_(self.l2_b, 0.15)
            nn.init.normal_(self.l3_w, mean=0.0, std=1.0 / math.sqrt(self.l2_size))
            nn.init.constant_(self.l3_b, 0.15)
            nn.init.normal_(self.out_w, mean=0.0, std=1.0 / math.sqrt(self.l3_size))
            nn.init.zeros_(self.out_b)

            nn.init.normal_(self.wdl_vol_w, mean=0.0, std=1.0 / math.sqrt(self.l3_size))
            nn.init.zeros_(self.wdl_vol_b)

    @torch.no_grad()
    def clamp_quant_safe_(self) -> None:
        """
        Keep FT weights inside safe int16 accumulation range (QA=255) and dense weights
        inside exact int8 range [-127/64, +127/64] so C++ AVX2 `_mm256_maddubs_epi16`
        NEVER saturates or overflows!
        """
        max_dw = 127.0 / float(G3_Q_W)  # 1.984375
        self.l2_w.clamp_(-max_dw, max_dw)
        self.l3_w.clamp_(-max_dw, max_dw)
        self.out_w.clamp_(-max_dw, max_dw)
        self.wdl_vol_w.clamp_(-max_dw, max_dw)
        self.ft_bucket.weight.clamp_(-1.80, 1.80)
        self.ft_virt.weight.clamp_(-1.80, 1.80)
        self.ft_bias.clamp_(-2.50, 2.50)

    def forward(
        self,
        us_feat: torch.Tensor,
        us_base: torch.Tensor,
        th_feat: torch.Tensor,
        th_base: torch.Tensor,
        offsets: torch.Tensor,
        out_buckets: torch.Tensor,
        quant_exact: bool = True,
    ) -> Dict[str, torch.Tensor]:
        half = self.l1_size // 2
        q_bias = float(G3_U_MAX * G3_Q_W)  # 127 * 64 = 8128.0

        # 1. Feature Transformer (true weight-level QAT matching C++ folded int16 QA=255 weights!)
        if quant_exact:
            ft_merged = (
                self.ft_bucket.weight.view(self.king_buckets, 768, self.l1_size)
                + self.ft_virt.weight.unsqueeze(0)
            ).reshape(self.feat_dim, self.l1_size)
            ft_w_q = _ste_int_quant(ft_merged, float(G3_QA), 32000)
            ft_b_q = _ste_int_quant(self.ft_bias, float(G3_QA), 32000)
            us_q = F.embedding_bag(us_feat, ft_w_q, offsets, mode="sum") + ft_b_q
            th_q = F.embedding_bag(th_feat, ft_w_q, offsets, mode="sum") + ft_b_q
        else:
            us_q = self.ft_bucket(us_feat, offsets) + self.ft_virt(us_base, offsets) + self.ft_bias
            th_q = self.ft_bucket(th_feat, offsets) + self.ft_virt(th_base, offsets) + self.ft_bias

        b_idx = torch.arange(out_buckets.shape[0], device=out_buckets.device)
        if self.use_psqt:
            if quant_exact:
                psqt_merged = (
                    self.psqt_bucket.weight.view(self.king_buckets, 768, self.out_buckets)
                    + self.psqt_virt.weight.unsqueeze(0)
                ).reshape(self.feat_dim, self.out_buckets)
                psqt_w_q = _ste_int_quant(psqt_merged, 32.0, 2_000_000_000)
                psqt_us = F.embedding_bag(us_feat, psqt_w_q, offsets, mode="sum")
                psqt_th = F.embedding_bag(th_feat, psqt_w_q, offsets, mode="sum")
            else:
                psqt_us = self.psqt_bucket(us_feat, offsets) + self.psqt_virt(us_base, offsets)
                psqt_th = self.psqt_bucket(th_feat, offsets) + self.psqt_virt(th_base, offsets)
            psqt_cp = psqt_us[b_idx, out_buckets] - psqt_th[b_idx, out_buckets]
        else:
            psqt_cp = torch.zeros(out_buckets.shape[0], device=out_buckets.device, dtype=us_q.dtype)

        # 2. Pairwise Clipped ReLU: clamp(a, 0, QA) * clamp(b, 0, QA) >> 9 -> u in [0, 127] / 127
        us_c = torch.clamp(us_q, 0.0, 1.0)
        th_c = torch.clamp(th_q, 0.0, 1.0)

        u_f = torch.cat([us_c[:, :half] * us_c[:, half:], th_c[:, :half] * th_c[:, half:]], dim=-1)
        if quant_exact:
            a_us_i = torch.round(us_c[:, :half] * float(G3_QA))
            b_us_i = torch.round(us_c[:, half:] * float(G3_QA))
            a_th_i = torch.round(th_c[:, :half] * float(G3_QA))
            b_th_i = torch.round(th_c[:, half:] * float(G3_QA))
            u_ex = torch.cat(
                [torch.floor((a_us_i * b_us_i) / 512.0), torch.floor((a_th_i * b_th_i) / 512.0)],
                dim=-1,
            ) / float(G3_U_MAX)
            u = u_f + (u_ex - u_f).detach()
        else:
            u = u_f

        # 3. Layer 2 (L1 -> 16, Tensor-Core F.linear across all 8 buckets + gather: 256x less HBM!)
        w2 = _ste_int_quant(self.l2_w, float(G3_Q_W), 127) if quant_exact else self.l2_w
        b2 = _ste_int_quant(self.l2_b, q_bias, 2_000_000_000) if quant_exact else self.l2_b
        y2_all = F.linear(
            u,
            w2.reshape(self.out_buckets * self.l2_size, self.l1_size),
            b2.reshape(self.out_buckets * self.l2_size),
        ).view(-1, self.out_buckets, self.l2_size)
        y2 = y2_all[b_idx, out_buckets]
        h2_f = torch.clamp(y2, 0.0, 1.0)
        if quant_exact:
            acc2_i = torch.round(y2.float() * q_bias)
            h2_ex = (torch.clamp(torch.floor((acc2_i + 32.0) / 64.0), 0.0, float(G3_U_MAX)) / float(G3_U_MAX)).to(h2_f.dtype)
            h2 = h2_f + (h2_ex - h2_f).detach()
        else:
            h2 = h2_f

        # 4. Layer 3 (16 -> 32, Tensor-Core F.linear + gather)
        w3 = _ste_int_quant(self.l3_w, float(G3_Q_W), 127) if quant_exact else self.l3_w
        b3 = _ste_int_quant(self.l3_b, q_bias, 2_000_000_000) if quant_exact else self.l3_b
        y3_all = F.linear(
            h2,
            w3.reshape(self.out_buckets * self.l3_size, self.l2_size),
            b3.reshape(self.out_buckets * self.l3_size),
        ).view(-1, self.out_buckets, self.l3_size)
        y3 = y3_all[b_idx, out_buckets]
        h3_f = torch.clamp(y3, 0.0, 1.0)
        if quant_exact:
            acc3_i = torch.round(y3.float() * q_bias)
            h3_ex = (torch.clamp(torch.floor((acc3_i + 32.0) / 64.0), 0.0, float(G3_U_MAX)) / float(G3_U_MAX)).to(h3_f.dtype)
            h3 = h3_f + (h3_ex - h3_f).detach()
        else:
            h3 = h3_f

        # 5. Output Layer (32 -> 1, per output bucket) + PSQT skip
        wo = _ste_int_quant(self.out_w, float(G3_Q_W), 127) if quant_exact else self.out_w
        bo = _ste_int_quant(self.out_b, q_bias, 2_000_000_000) if quant_exact else self.out_b
        y_out = (h3 * wo[out_buckets]).sum(dim=-1) + bo[out_buckets]
        cp_full = G3_SCALE * y_out + psqt_cp

        # 6. Optional WDL + Volatility Head off h3 (omitted when use_wdl_vol=False)
        if self.use_wdl_vol:
            ww = _ste_int_quant(self.wdl_vol_w, float(G3_Q_W), 127) if quant_exact else self.wdl_vol_w
            wb = _ste_int_quant(self.wdl_vol_b, q_bias, 2_000_000_000) if quant_exact else self.wdl_vol_b
            wdl_vol_logits = F.linear(
                h3,
                ww.reshape(self.out_buckets * 4, self.l3_size),
                wb.reshape(self.out_buckets * 4),
            ).view(-1, self.out_buckets, 4)[b_idx, out_buckets]
            return {
                "cp_full": cp_full,
                "wdl_logits": wdl_vol_logits[:, :3],
                "vol_logit": wdl_vol_logits[:, 3],
            }

        return {
            "cp_full": cp_full,
            "wdl_logits": None,
            "vol_logit": None,
        }


def compute_gen3_loss(
    preds: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    wdl_lambda_min: float = 0.35,
    wdl_lambda_max: float = 0.45,
    loss_power: float = 2.5,
    w_full: float = 1.00,
    w_wdl: float = 0.05,
    w_vol: float = 0.03,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Gen-3 Loss:
      - Phase-dynamic wdl_lambda: endgame (ob=0) -> wdl_lambda_max (0.45),
        opening (ob=7) -> wdl_lambda_min (0.35).
      - Power-law eval loss: |p - y|^2.5 (smooth via ((p-y)^2 + 1e-12)^(p/2)).
      - Reduced auxiliary weights (w_wdl=0.05, w_vol=0.03) so main cp_full stays razor-sharp.
    """
    sw = batch["sample_weight"]
    sw_norm = sw / sw.mean().clamp_min(1e-6)

    # Phase-dynamic wdl_lambda across output buckets 0..7
    ob_norm = batch["out_buckets"].float() / float(G3_OUT_BUCKETS - 1)
    wdl_lam = wdl_lambda_max - (wdl_lambda_max - wdl_lambda_min) * ob_norm

    y_eval = torch.sigmoid(batch["search_stm"] / G3_SCALE)
    y_target = (1.0 - wdl_lam) * y_eval + wdl_lam * batch["wdl_scalar"]

    p_full = torch.sigmoid(preds["cp_full"] / G3_SCALE)
    diff = p_full - y_target
    l_full = ((diff * diff + 1e-12).pow(0.5 * loss_power) * sw_norm).mean()

    if preds["wdl_logits"] is not None and preds["vol_logit"] is not None:
        l_wdl_t = (F.cross_entropy(preds["wdl_logits"], batch["wdl_class"], reduction="none") * sw_norm).mean()
        st_mask = batch["has_static"]
        st_count = st_mask.sum()
        vol_err = F.huber_loss(torch.sigmoid(preds["vol_logit"]), batch["vol_target"], reduction="none", delta=0.1)
        l_vol_t = (vol_err * st_mask * sw_norm).sum() / st_count.clamp_min(1.0)
        total = w_full * l_full + w_wdl * l_wdl_t + w_vol * l_vol_t
        l_wdl_val = float(l_wdl_t.detach().item())
        l_vol_val = float(l_vol_t.detach().item())
    else:
        total = w_full * l_full
        l_wdl_val = 0.0
        l_vol_val = 0.0

    metrics = {
        "loss": float(total.detach().item()),
        "l_full": float(l_full.detach().item()),
        "l_wdl": l_wdl_val,
        "l_vol": l_vol_val,
    }
    return total, metrics


@torch.no_grad()
def export_tulpar_gen3_nnue(model: TulparGen3Net, out_path: str | Path) -> Path:
    """
    Exact quantization-aware binary exporter to C++ 48-byte `TULP3` format.
    Folds virtual 768 weights (`ft_virt`, `psqt_virt`) into all 32 king buckets.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kb = model.king_buckets
    l1 = model.l1_size
    l2 = model.l2_size
    l3 = model.l3_size
    ob = model.out_buckets
    qa = G3_QA
    q_w = G3_Q_W
    q_bias = float(G3_U_MAX * q_w)  # 8128.0

    flags = 0
    if model.use_psqt:
        flags |= T3_FLAG_PSQT
    if model.use_wdl_vol:
        flags |= T3_FLAG_WDL_VOL
    if model.use_mat_scale:
        flags |= T3_FLAG_MAT_SCALE

    # Fold virtual 768 into all 32 king buckets
    ft_b_np = model.ft_bucket.weight.detach().float().cpu().numpy().reshape(kb, 768, l1)
    ft_v_np = model.ft_virt.weight.detach().float().cpu().numpy().reshape(1, 768, l1)
    l1_w_i16 = np.clip(np.rint((ft_b_np + ft_v_np).reshape(kb * 768, l1) * qa), -32000, 32000).astype("<i2")
    l1_b_i16 = np.clip(np.rint(model.ft_bias.detach().float().cpu().numpy() * qa), -32000, 32000).astype("<i2")

    psqt_b_np = model.psqt_bucket.weight.detach().float().cpu().numpy().reshape(kb, 768, ob)
    psqt_v_np = model.psqt_virt.weight.detach().float().cpu().numpy().reshape(1, 768, ob)
    psqt_i32 = np.rint((psqt_b_np + psqt_v_np).reshape(kb * 768, ob) * 32.0).astype("<i4")

    l2_w_i8 = np.clip(np.rint(model.l2_w.detach().float().cpu().numpy() * q_w), -127, 127).astype("<i1")
    l2_b_i32 = np.rint(model.l2_b.detach().float().cpu().numpy() * q_bias).astype("<i4")

    l3_w_i8 = np.clip(np.rint(model.l3_w.detach().float().cpu().numpy() * q_w), -127, 127).astype("<i1")
    l3_b_i32 = np.rint(model.l3_b.detach().float().cpu().numpy() * q_bias).astype("<i4")

    out_w_i8 = np.clip(np.rint(model.out_w.detach().float().cpu().numpy() * q_w), -127, 127).astype("<i1")
    out_b_i32 = np.rint(model.out_b.detach().float().cpu().numpy() * q_bias).astype("<i4")

    wdl_w_i8 = np.clip(np.rint(model.wdl_vol_w.detach().float().cpu().numpy() * q_w), -127, 127).astype("<i1")
    wdl_b_i32 = np.rint(model.wdl_vol_b.detach().float().cpu().numpy() * q_bias).astype("<i4")

    header = struct.pack(
        "<8s10I",
        b"TULP3\x00\x00\x00",
        1,              # version
        kb,             # 32
        l1,             # 1024
        l2,             # 16
        l3,             # 32
        ob,             # 8
        flags,          # flags bitmask
        qa,             # 255
        q_w,            # 64
        int(G3_SCALE),  # 400
    )
    assert len(header) == 48

    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with open(tmp_path, "wb") as fp:
        fp.write(header)
        fp.write(l1_w_i16.tobytes())
        fp.write(l1_b_i16.tobytes())
        if model.use_psqt:
            fp.write(psqt_i32.tobytes())
        fp.write(l2_w_i8.tobytes())
        fp.write(l2_b_i32.tobytes())
        fp.write(l3_w_i8.tobytes())
        fp.write(l3_b_i32.tobytes())
        fp.write(out_w_i8.tobytes())
        fp.write(out_b_i32.tobytes())
        if model.use_wdl_vol:
            fp.write(wdl_w_i8.tobytes())
            fp.write(wdl_b_i32.tobytes())
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp_path, out_path)
    return out_path


@torch.no_grad()

def _pack_board_to_t8bin_bytes(board: chess.Board) -> bytes:
    """Self-contained 40-byte T8BinRecord packer for PyTorch evaluation parity."""
    piece_to_code = {
        (chess.WHITE, chess.PAWN): 0,   (chess.WHITE, chess.KNIGHT): 1,
        (chess.WHITE, chess.BISHOP): 2, (chess.WHITE, chess.ROOK): 3,
        (chess.WHITE, chess.QUEEN): 4,  (chess.WHITE, chess.KING): 5,
        (chess.BLACK, chess.PAWN): 6,   (chess.BLACK, chess.KNIGHT): 7,
        (chess.BLACK, chess.BISHOP): 8, (chess.BLACK, chess.ROOK): 9,
        (chess.BLACK, chess.QUEEN): 10, (chess.BLACK, chess.KING): 11,
    }
    occ = int(board.occupied)
    nibbles = bytearray(16)
    u = occ
    idx = 0
    pm = board.piece_map()
    while u and idx < 32:
        lsb = u & -u
        sq = lsb.bit_length() - 1
        u ^= lsb
        pc = pm[sq]
        code = piece_to_code[(pc.color, pc.piece_type)]
        if idx & 1:
            nibbles[idx >> 1] |= (code << 4)
        else:
            nibbles[idx >> 1] = code & 0x0F
        idx += 1
    stm = 0 if board.turn == chess.WHITE else 1
    castle = (
        (1 if board.has_kingside_castling_rights(chess.WHITE) else 0)
        | (2 if board.has_queenside_castling_rights(chess.WHITE) else 0)
        | (4 if board.has_kingside_castling_rights(chess.BLACK) else 0)
        | (8 if board.has_queenside_castling_rights(chess.BLACK) else 0)
    )
    ep_sq = board.ep_square if board.ep_square is not None else 64
    return struct.pack("<Q16sBBBBhhHHHBB", occ, bytes(nibbles), stm, castle, ep_sq, 1, 0, 0, 0, 0, 100, 0, 0)


def eval_boards_gen3_pytorch(
    model: TulparGen3Net,
    boards: Sequence[chess.Board],
    quant_exact: bool = True,
) -> List[Dict[str, float]]:
    """
    Evaluate `chess.Board` positions in PyTorch (float32) and return:
      - raw_cp: unscaled NNUE eval (matches C++ `cpp_eval_board_raw`)
      - scaled_cp: material-scaled eval (matches C++ `cpp_eval_board_full` / `evaluate()`)
      - p_win, p_draw, p_loss, volatility
    """

    model.eval()
    device = next(model.parameters()).device
    raw = bytearray()
    for bd in boards:
        raw.extend(_pack_board_to_t8bin_bytes(bd))
    recs = np.frombuffer(bytes(raw), dtype=T8BIN_DTYPE)
    dec = decode_t8bin_batch_gen3(recs)
    t_dec = {k: torch.from_numpy(v).to(device) for k, v in dec.items()}

    out = model(
        t_dec["us_feat"],
        t_dec["us_base"],
        t_dec["th_feat"],
        t_dec["th_base"],
        t_dec["offsets"],
        t_dec["out_buckets"],
        quant_exact=quant_exact,
    )
    cp_raw = out["cp_full"].float().cpu().numpy()
    if out["wdl_logits"] is not None and out["vol_logit"] is not None:
        wdl_p = torch.softmax(out["wdl_logits"].float(), dim=-1).cpu().numpy()
        vol_p = (100.0 * torch.sigmoid(out["vol_logit"].float())).cpu().numpy()
    else:
        wdl_p = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(boards), 1))
        vol_p = np.full((len(boards),), 50.0, dtype=np.float32)

    results: List[Dict[str, float]] = []
    for i, bd in enumerate(boards):
        r_cp = float(np.clip(cp_raw[i], -25000.0, 25000.0))
        r_int = int(round(r_cp))
        s_cp = float(apply_material_scale_py(bd, r_int)) if model.use_mat_scale else float(r_int)
        results.append(
            {
                "raw_cp": r_cp,
                "scaled_cp": s_cp,
                "p_win": float(wdl_p[i, 0]),
                "p_draw": float(wdl_p[i, 1]),
                "p_loss": float(wdl_p[i, 2]),
                "volatility": float(vol_p[i]),
            }
        )
    return results


def strip_orig_mod_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = OrderedDict()
    for k, v in state_dict.items():
        nk = k
        while nk.startswith("_orig_mod."):
            nk = nk[len("_orig_mod.") :]
        nk = nk.replace("._orig_mod.", ".")
        cleaned[nk] = v
    return cleaned


@torch.no_grad()
def warm_widen_gen3_model_(
    dst_model: TulparGen3Net,
    src_ckpt_path: Union[str, Path],
    device: torch.device,
    noise_ft: float = 0.008,
    noise_l2: float = 0.015,
    seed: int = 202612,
) -> None:
    """
    Net2Net function-preserving + anti-symmetric noise widening (e.g. L1=1024 -> L1=2048).
    Starts training at the 3500+ 2B network's loss while breaking pairwise neuron symmetry!
    """
    ckpt = torch.load(src_ckpt_path, map_location=device, weights_only=False)
    sd = strip_orig_mod_prefix(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    src_l1 = int(sd["ft_bias"].shape[0])
    dst_l1 = int(dst_model.l1_size)
    src_l2 = int(sd["l2_b"].shape[1])
    dst_l2 = int(dst_model.l2_size)

    if dst_l1 == src_l1 and dst_l2 == src_l2:
        dst_model.load_state_dict(sd, strict=False)
        print(f"[GEN-3 WARM INIT] Aynı boyut L1={dst_l1} L2={dst_l2} doğrudan yüklendi ({src_ckpt_path})", flush=True)
        return
    if dst_l1 % src_l1 != 0 or dst_l2 % src_l2 != 0:
        raise ValueError(
            f"warm_widen_gen3_model_: dst (L1={dst_l1}, L2={dst_l2}) src (L1={src_l1}, L2={src_l2}) tam katı olmalıdır."
        )

    k_rep = dst_l1 // src_l1
    k_l2 = dst_l2 // src_l2
    sh = src_l1 // 2
    dh = dst_l1 // 2
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Copy exact 1-to-1 layers (PSQT + L3 bias + Output + optional WDL/Vol)
    dst_model.psqt_bucket.weight.copy_(sd["psqt_bucket.weight"].to(device))
    dst_model.psqt_virt.weight.copy_(sd["psqt_virt.weight"].to(device))
    dst_model.l3_b.copy_(sd["l3_b"].to(device))
    dst_model.out_w.copy_(sd["out_w"].to(device))
    dst_model.out_b.copy_(sd["out_b"].to(device))
    if "wdl_vol_w" in sd and sd["wdl_vol_w"].shape == dst_model.wdl_vol_w.shape:
        dst_model.wdl_vol_w.copy_(sd["wdl_vol_w"].to(device))
    if "wdl_vol_b" in sd and sd["wdl_vol_b"].shape == dst_model.wdl_vol_b.shape:
        dst_model.wdl_vol_b.copy_(sd["wdl_vol_b"].to(device))

    # Widen or copy FT (split by pairwise halves [0..sh) and [sh..2*sh), zero-sum noise across replicas!)
    if k_rep == 1:
        dst_model.ft_bucket.weight.copy_(sd["ft_bucket.weight"].to(device))
        dst_model.ft_virt.weight.copy_(sd["ft_virt.weight"].to(device))
        dst_model.ft_bias.copy_(sd["ft_bias"].to(device))
    else:
        for key, dst_param in (
            ("ft_bucket.weight", dst_model.ft_bucket.weight),
            ("ft_virt.weight", dst_model.ft_virt.weight),
        ):
            src_w = sd[key].to(device)  # [N, src_l1]
            a_rep = src_w[:, :sh].repeat(1, k_rep)   # [N, dh]
            b_rep = src_w[:, sh:].repeat(1, k_rep)   # [N, dh]
            if noise_ft > 0.0:
                na = torch.randn((src_w.shape[0], k_rep, sh), generator=gen, device=device, dtype=src_w.dtype) * noise_ft
                nb = torch.randn((src_w.shape[0], k_rep, sh), generator=gen, device=device, dtype=src_w.dtype) * noise_ft
                na = na - na.mean(dim=1, keepdim=True)
                nb = nb - nb.mean(dim=1, keepdim=True)
                a_rep = a_rep + na.reshape(src_w.shape[0], dh)
                b_rep = b_rep + nb.reshape(src_w.shape[0], dh)
            dst_param.copy_(torch.cat([a_rep, b_rep], dim=-1))
        src_b = sd["ft_bias"].to(device)
        dst_model.ft_bias.copy_(torch.cat([src_b[:sh].repeat(k_rep), src_b[sh:].repeat(k_rep)], dim=0))

    # Step A: Widen L2 input dimension (src_l1 -> dst_l1) if needed
    src_l2_w = sd["l2_w"].to(device)  # [ob, src_l2, src_l1]
    if k_rep > 1:
        scale = 1.0 / float(k_rep)
        w_us = src_l2_w[:, :, :sh].repeat(1, 1, k_rep) * scale
        w_th = src_l2_w[:, :, sh:].repeat(1, 1, k_rep) * scale
        if noise_l2 > 0.0:
            ob_n, l2_n = src_l2_w.shape[0], src_l2_w.shape[1]
            nus = torch.randn((ob_n, l2_n, k_rep, sh), generator=gen, device=device, dtype=src_l2_w.dtype) * noise_l2
            nth = torch.randn((ob_n, l2_n, k_rep, sh), generator=gen, device=device, dtype=src_l2_w.dtype) * noise_l2
            nus = nus - nus.mean(dim=2, keepdim=True)
            nth = nth - nth.mean(dim=2, keepdim=True)
            w_us = w_us + nus.reshape(ob_n, l2_n, dh)
            w_th = w_th + nth.reshape(ob_n, l2_n, dh)
        l2_w_cur = torch.cat([w_us, w_th], dim=-1)  # [ob, src_l2, dst_l1]
    else:
        l2_w_cur = src_l2_w

    # Step B: Widen L2 output dimension (src_l2 -> dst_l2) + L3 input dimension (Net2WiderNet exact function-preserving!)
    src_l2_b = sd["l2_b"].to(device)  # [ob, src_l2]
    src_l3_w = sd["l3_w"].to(device)  # [ob, l3, src_l2]
    if k_l2 == 1:
        dst_model.l2_w.copy_(l2_w_cur)
        dst_model.l2_b.copy_(src_l2_b)
        dst_model.l3_w.copy_(src_l3_w)
    else:
        ob_n = l2_w_cur.shape[0]
        l3_n = src_l3_w.shape[1]
        # Tile L2 neurons k_l2 times with zero-sum antisymmetric symmetry-breaking noise
        l2_w_rep = l2_w_cur.repeat(1, k_l2, 1)  # [ob, dst_l2, dst_l1]
        l2_b_rep = src_l2_b.repeat(1, k_l2)     # [ob, dst_l2]
        if noise_l2 > 0.0:
            nl2 = torch.randn((ob_n, k_l2, src_l2, dst_l1), generator=gen, device=device, dtype=l2_w_cur.dtype) * noise_l2
            nl2 = nl2 - nl2.mean(dim=1, keepdim=True)
            l2_w_rep = l2_w_rep + nl2.reshape(ob_n, dst_l2, dst_l1)
        # Scale L3 input weights by 1/k_l2 so L3(h2_wide) == L3(h2_old) at step 0!
        l3_w_rep = src_l3_w.repeat(1, 1, k_l2) * (1.0 / float(k_l2))  # [ob, l3, dst_l2]
        if noise_l2 > 0.0:
            nl3 = torch.randn((ob_n, l3_n, k_l2, src_l2), generator=gen, device=device, dtype=src_l3_w.dtype) * (0.5 * noise_l2)
            nl3 = nl3 - nl3.mean(dim=2, keepdim=True)
            l3_w_rep = l3_w_rep + nl3.reshape(ob_n, l3_n, dst_l2)
        dst_model.l2_w.copy_(l2_w_rep)
        dst_model.l2_b.copy_(l2_b_rep)
        dst_model.l3_w.copy_(l3_w_rep)

    dst_model.clamp_quant_safe_()
    print(f"[GEN-3 NET2NET WIDEN OK] {src_ckpt_path}: L1={src_l1}->{dst_l1} (k={k_rep}x) | L2={src_l2}->{dst_l2} (k={k_l2}x)", flush=True)


def atomic_torch_save(payload: Dict[str, Any], path: Union[str, Path]) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with open(tmp, "wb") as fp:
        torch.save(payload, fp)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, dst)
    return dst


def detect_gpu_profile(profile_override: str = "auto", phase: str = "bootstrap") -> Dict[str, Any]:
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)) if has_cuda else 0.0

    prof = profile_override
    if prof == "auto":
        uname = gpu_name.upper()
        if has_cuda and ("A100" in uname or vram_gb >= 36.0):
            prof = "A100_80GB" if vram_gb >= 65.0 else "A100_40GB"
        elif has_cuda:
            prof = "L4_24GB"
        else:
            prof = "CPU_FALLBACK"

    is_ft = (phase == "finetune")
    if prof == "A100_80GB":
        return dict(profile="A100_80GB", gpu_name=gpu_name, vram_gb=round(vram_gb, 2), is_gpu=has_cuda,
                    amp_dtype="bfloat16", tf32=True, batch_size=32768, use_compile=has_cuda,
                    fused_adamw=has_cuda, lr=3.5e-4 if is_ft else 1.2e-3, num_workers=6 if has_cuda else 0)
    if prof == "A100_40GB":
        return dict(profile="A100_40GB", gpu_name=gpu_name, vram_gb=round(vram_gb, 2), is_gpu=has_cuda,
                    amp_dtype="bfloat16", tf32=True, batch_size=32768, use_compile=has_cuda,
                    fused_adamw=has_cuda, lr=3.5e-4 if is_ft else 1.2e-3, num_workers=6 if has_cuda else 0)
    if prof in ("L4_24GB", "L4"):
        return dict(profile="L4_24GB", gpu_name=gpu_name, vram_gb=round(vram_gb, 2), is_gpu=has_cuda,
                    amp_dtype="bfloat16", tf32=True, batch_size=16384, use_compile=has_cuda,
                    fused_adamw=has_cuda, lr=2.5e-4 if is_ft else 1.0e-3, num_workers=4 if has_cuda else 0)
    return dict(profile="CPU_FALLBACK", gpu_name=gpu_name, vram_gb=round(vram_gb, 2), is_gpu=False,
                amp_dtype="float32", tf32=False, batch_size=512, use_compile=False,
                fused_adamw=False, lr=3.0e-4 if is_ft else 1.0e-3, num_workers=0)


def train_tulpar_gen3(
    data_paths: Sequence[Path],
    out_nnue: Path,
    checkpoint_path: Optional[Path] = None,
    resume_path: Optional[Path] = None,
    save_dir: Optional[Path] = None,
    epochs: int = 12,
    batch_size: int = 0,
    lr: float = 0.0,
    min_lr: float = 5e-5,
    weight_decay: float = 1e-4,
    wdl_lambda_min: float = 0.35,
    wdl_lambda_max: float = 0.45,
    loss_power: float = 2.5,
    w_full: float = 1.00,
    w_wdl: float = 0.05,
    w_vol: float = 0.03,
    l1_size: int = G3_L1_DEFAULT,
    l2_size: int = G3_L2_SIZE,
    use_wdl_vol: bool = True,
    warm_widen_from: Optional[Union[str, Path]] = None,
    val_split: float = 0.05,
    num_workers: int = -1,
    use_compile: Optional[bool] = None,
    gpu_profile: str = "auto",
    phase: str = "bootstrap",
    auto_resume: bool = True,
    override_lr: bool = False,
    save_every_steps: int = 500,
    require_gpu: bool = False,
    seed: int = 42,
    device_str: str = "auto",
    max_seconds: int = 0,
) -> Tuple[TulparGen3Net, Dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    prof = detect_gpu_profile(gpu_profile, phase=phase)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str)
    if require_gpu and device.type != "cuda":
        raise RuntimeError("CUDA GPU not detected! Run on a CUDA-capable GPU or omit --require-gpu.")

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16
    use_scaler = False
    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        cc_major = torch.cuda.get_device_capability(0)[0]
        if cc_major < 8:
            # Turing (Tesla T4 SM75): native FP16 Tensor Cores + GradScaler (BF16 is slow emulated on SM75!)
            amp_dtype = torch.float16
            use_scaler = True
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    eff_batch = int(batch_size) if batch_size > 0 else int(prof["batch_size"])
    eff_lr = float(lr) if lr > 0.0 else float(prof["lr"])
    eff_workers = int(num_workers) if num_workers >= 0 else int(prof["num_workers"])
    eff_compile = bool(prof["use_compile"]) if use_compile is None else bool(use_compile)

    save_dir_p = Path(save_dir) if save_dir is not None else None
    if save_dir_p is not None:
        save_dir_p.mkdir(parents=True, exist_ok=True)
        if resume_path is None and auto_resume:
            cand = save_dir_p / "tulpar_gen3_latest.pt"
            if cand.exists():
                resume_path = cand

    total_n = 0
    shard_counts: List[int] = []
    for p in data_paths:
        sz = Path(p).stat().st_size
        assert sz % 40 == 0, f"{p}: boyut 40'ın katı değil ({sz})"
        cnt = sz // 40
        shard_counts.append(cnt)
        total_n += cnt
    if total_n < 2:
        raise ValueError(f"Eğitim için yetersiz veri: {total_n}")

    use_chunk_ds = total_n >= 20_000_000
    if use_chunk_ds:
        # Billion-scale contiguous chunk mode (<5 MB RAM, sequential NVMe reads, capped fast val)
        val_target = min(int(round(total_n * val_split)), 2_097_152) if (val_split > 0.0 and total_n >= 1000) else 0
        holdouts: List[Tuple[int, int]] = []
        val_n = 0
        for cnt in shard_counts:
            vc = int(round(val_target * (cnt / float(total_n)))) if val_target > 0 else 0
            vc = min(vc, max(0, cnt // 10))
            holdouts.append((cnt, vc))
            val_n += vc
        train_n_eff = total_n - val_n
        train_ds: Dataset = T8BinGen3ChunkDataset(
            data_paths, batch_size=eff_batch, val_Holdout_per_shard=holdouts, is_val=False, shuffle=True, seed=seed
        )
        val_ds: Optional[Dataset] = (
            T8BinGen3ChunkDataset(
                data_paths, batch_size=eff_batch, val_Holdout_per_shard=holdouts, is_val=True, shuffle=False, seed=seed
            )
            if val_n > 0
            else None
        )
    else:
        rng = np.random.default_rng(seed)
        idx_dtype = np.int32 if total_n < (1 << 31) else np.int64
        all_idx = np.arange(total_n, dtype=idx_dtype)
        rng.shuffle(all_idx)
        val_n = int(round(total_n * val_split)) if (val_split > 0.0 and total_n >= 40) else 0
        val_idx = all_idx[:val_n].copy() if val_n > 0 else None
        train_idx = all_idx[val_n:]
        train_n_eff = len(train_idx)

        train_ds = T8BinGen3BatchDataset(data_paths, batch_size=eff_batch, indices=train_idx, shuffle=True, seed=seed)
        val_ds = (
            T8BinGen3BatchDataset(data_paths, batch_size=eff_batch, indices=val_idx, shuffle=False, seed=seed)
            if val_idx is not None and len(val_idx) > 0
            else None
        )

    loader_kw = dict(batch_size=None, num_workers=eff_workers, pin_memory=use_amp, persistent_workers=False)
    train_loader = DataLoader(train_ds, **loader_kw)
    val_loader = DataLoader(val_ds, **loader_kw) if val_ds is not None else None

    model = TulparGen3Net(l1_size=l1_size, l2_size=l2_size, use_wdl_vol=use_wdl_vol).to(device)
    if (resume_path is None or not Path(resume_path).exists()) and warm_widen_from is not None and Path(warm_widen_from).exists():
        warm_widen_gen3_model_(model, warm_widen_from, device=device)
    adam_kw: Dict[str, Any] = dict(lr=eff_lr, weight_decay=weight_decay)
    if use_amp:
        adam_kw["fused"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **adam_kw)

    total_steps = max(1, epochs * len(train_ds))
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return (min_lr / eff_lr) + (1.0 - min_lr / eff_lr) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    resume_pos_in_epoch = 0
    global_step = 0
    total_positions_seen = 0
    best_val_loss = float("inf")
    last_metrics: Dict[str, float] = {}

    if resume_path is not None and Path(resume_path).exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        raw_sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(strip_orig_mod_prefix(raw_sd), strict=True)

        is_fresh_ft = bool(override_lr) or (phase == "finetune" and not auto_resume)
        if is_fresh_ft:
            start_epoch = 0
            resume_pos_in_epoch = 0
            global_step = 0
            best_val_loss = float("inf")
            total_positions_seen = int(ckpt.get("total_positions", 0)) if isinstance(ckpt, dict) else 0
            print(f"[GEN-3 FINETUNE INIT] {resume_path} yüklendi | yeni_lr={eff_lr:.2e}")
        elif isinstance(ckpt, dict):
            for key, obj in (("optimizer", optimizer), ("scheduler", scheduler)):
                if key in ckpt:
                    try:
                        obj.load_state_dict(ckpt[key])
                    except Exception as exc:
                        print(f"[resume] {key} atlandı ({exc})")
            global_step = int(ckpt.get("global_step", 0))
            total_positions_seen = int(ckpt.get("total_positions", 0))
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            last_metrics = dict(ckpt.get("metrics", {}))
            saved_ep = int(ckpt.get("epoch", 0))
            if bool(ckpt.get("completed_epoch", True)):
                start_epoch = saved_ep + 1
            else:
                start_epoch = saved_ep
                resume_pos_in_epoch = int(ckpt.get("pos_in_epoch", 0))
            print(f"[GEN-3 RESUME OK] {resume_path} | start_epoch={start_epoch+1}/{epochs} best_val={best_val_loss:.5f}")

    train_model: nn.Module = torch.compile(model, mode="default") if (eff_compile and hasattr(torch, "compile")) else model

    def save_snapshots(ep_idx: int, b_idx: int, pos_in_ep: int, completed_ep: bool, is_best: bool = False) -> None:
        payload = {
            "arch": "TULP3",
            "model": strip_orig_mod_prefix(model.state_dict()),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": int(ep_idx),
            "batch_in_epoch": int(b_idx),
            "pos_in_epoch": int(pos_in_ep),
            "completed_epoch": bool(completed_ep),
            "global_step": int(global_step),
            "total_positions": int(total_positions_seen),
            "best_val_loss": float(best_val_loss),
            "gpu_profile": str(prof["profile"]),
            "phase": str(phase),
            "config": {
                "king_buckets": model.king_buckets,
                "l1_size": model.l1_size,
                "l2_size": model.l2_size,
                "l3_size": model.l3_size,
                "out_buckets": model.out_buckets,
                "qa": G3_QA,
                "q_w": G3_Q_W,
            },
            "metrics": dict(last_metrics),
        }
        if checkpoint_path is not None:
            atomic_torch_save(payload, checkpoint_path)
        if save_dir_p is not None:
            atomic_torch_save(payload, save_dir_p / "tulpar_gen3_latest.pt")
            if completed_ep:
                export_tulpar_gen3_nnue(model, save_dir_p / f"tulpar_gen3_ep{ep_idx + 1:02d}.nnue")
            if is_best:
                atomic_torch_save(payload, save_dir_p / "tulpar_gen3_best.pt")
                export_tulpar_gen3_nnue(model, save_dir_p / "tulpar_gen3_best.nnue")

    print(
        f"[TULP3 GEN-3] profile={prof['profile']} ({prof['gpu_name']}, {prof['vram_gb']}GB) | "
        f"arch=32x768->{l1_size}x2(PW)->8x[{l2_size}->32->1] | loss=|p-y|^{loss_power} wdl_lam={wdl_lambda_min}..{wdl_lambda_max} | "
        f"mode={'chunk_seq' if use_chunk_ds else 'idx_mmap'} train={train_n_eff:,} val={val_n:,} batch={eff_batch} epochs={epochs} lr={eff_lr:.2e}",
        flush=True,
    )

    t_start = time.perf_counter()
    cur_ep, cur_b, cur_pos = start_epoch, 0, 0
    time_limit_hit = False
    try:
        for ep in range(start_epoch, epochs):
            if max_seconds > 0 and (time.perf_counter() - t_start) >= max_seconds:
                print(f"[TIME-LIMIT] Ep {ep+1} başlamadan sert süre limiti ({max_seconds}s) doldu.", flush=True)
                break
            cur_ep = ep
            train_ds.set_epoch(ep)
            train_model.train()
            ep_t0 = time.perf_counter()
            acc = {"loss": 0.0, "l_full": 0.0, "l_wdl": 0.0, "l_vol": 0.0}
            n_batches = 0
            skip_b = (resume_pos_in_epoch // train_ds.batch_size) if (ep == start_epoch and resume_pos_in_epoch > 0) else 0
            resume_pos_in_epoch = 0

            for b_idx, batch in enumerate(train_loader):
                if b_idx < skip_b:
                    continue
                cur_b = b_idx
                bs_now = int(batch["out_buckets"].shape[0])
                cur_pos = b_idx * train_ds.batch_size + bs_now

                b_dev = {k: v.to(device, non_blocking=use_amp) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    preds = train_model(
                        b_dev["us_feat"], b_dev["us_base"],
                        b_dev["th_feat"], b_dev["th_base"],
                        b_dev["offsets"], b_dev["out_buckets"],
                    )
                    loss, m = compute_gen3_loss(
                        preds, b_dev,
                        wdl_lambda_min=wdl_lambda_min, wdl_lambda_max=wdl_lambda_max,
                        loss_power=loss_power, w_full=w_full, w_wdl=w_wdl, w_vol=w_vol,
                    )
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                scheduler.step()
                model.clamp_quant_safe_()

                for k in acc:
                    acc[k] += m[k]
                n_batches += 1
                global_step += 1
                total_positions_seen += bs_now

                if save_every_steps > 0 and (global_step % save_every_steps == 0):
                    last_metrics = {k: acc[k] / max(1, n_batches) for k in acc}
                    save_snapshots(ep, b_idx + 1, cur_pos, completed_ep=False, is_best=False)

                if max_seconds > 0 and (global_step % 32 == 0) and (time.perf_counter() - t_start) >= max_seconds:
                    print(
                        f"\n[TIME-LIMIT] Sert süre limiti ({max_seconds}s) doldu (step={global_step:,}, pos={total_positions_seen:,}) — "
                        f"val + atomik kayıt + .nnue export yapılıyor...",
                        flush=True,
                    )
                    time_limit_hit = True
                    break

            for k in acc:
                acc[k] /= max(1, n_batches)

            val_loss = float("nan")
            if val_loader is not None:
                model.eval()
                v_sum, v_cnt = 0.0, 0
                with torch.no_grad():
                    for batch in val_loader:
                        b_dev = {k: v.to(device, non_blocking=use_amp) for k, v in batch.items()}
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                            preds = model(
                                b_dev["us_feat"], b_dev["us_base"],
                                b_dev["th_feat"], b_dev["th_base"],
                                b_dev["offsets"], b_dev["out_buckets"],
                            )
                            v_l, _ = compute_gen3_loss(
                                preds, b_dev,
                                wdl_lambda_min=wdl_lambda_min, wdl_lambda_max=wdl_lambda_max,
                                loss_power=loss_power, w_full=w_full, w_wdl=w_wdl, w_vol=w_vol,
                            )
                        v_sum += float(v_l.item())
                        v_cnt += 1
                val_loss = v_sum / max(1, v_cnt)

            ep_dt = max(1e-6, time.perf_counter() - ep_t0)
            pos_s = (n_batches * train_ds.batch_size) / ep_dt
            cur_lr = scheduler.get_last_lr()[0]
            vram_gb = (torch.cuda.max_memory_allocated(0) / (1024.0 ** 3)) if use_amp else 0.0
            eval_metric = val_loss if not math.isnan(val_loss) else acc["loss"]
            is_best = eval_metric <= best_val_loss
            if is_best:
                best_val_loss = eval_metric
            last_metrics = {**acc, "val_loss": val_loss, "best_val_loss": best_val_loss}
            save_snapshots(ep, len(train_ds), train_n_eff, completed_ep=True, is_best=is_best)

            print(
                f"  [Gen-3 Ep {ep+1:02d}/{epochs:02d}] loss={acc['loss']:.5f} (full={acc['l_full']:.5f} "
                f"wdl={acc['l_wdl']:.4f} vol={acc['l_vol']:.5f}) | val={val_loss:.5f}{'*' if is_best else ''} | "
                f"lr={cur_lr:.2e} | {pos_s:,.0f} pos/s | vram={vram_gb:.2f}GB | ({ep_dt:.1f}s)",
                flush=True,
            )
            if time_limit_hit:
                break
    except KeyboardInterrupt:
        print("\n[INTERRUPT] Gen-3 eğitimi durduruldu — atomik kayıt yapılıyor...", flush=True)
        save_snapshots(cur_ep, cur_b, cur_pos, completed_ep=False, is_best=False)
        export_tulpar_gen3_nnue(model, out_nnue)
        return model, last_metrics

    exported = export_tulpar_gen3_nnue(model, out_nnue)
    sz_mb = exported.stat().st_size / (1024.0 * 1024.0)
    print(f"[GEN-3 EXPORT OK] {exported} ({sz_mb:.2f} MB) | toplam süre={time.perf_counter() - t_start:.1f}s")
    return model, last_metrics


def create_dummy_gen3_model(seed: int = 2026, l1_size: int = G3_L1_DEFAULT, l2_size: int = G3_L2_SIZE, use_wdl_vol: bool = True) -> TulparGen3Net:
    """Create a realistic random-weighted Gen-3 model (active pairwise + dense layers) for parity/NPS tests."""
    torch.manual_seed(seed)
    model = TulparGen3Net(l1_size=l1_size, l2_size=l2_size, use_wdl_vol=use_wdl_vol)
    with torch.no_grad():
        nn.init.normal_(model.ft_bucket.weight, mean=0.0, std=0.09)
        nn.init.normal_(model.ft_virt.weight, mean=0.0, std=0.14)
        nn.init.normal_(model.ft_bias, mean=0.08, std=0.12)
        nn.init.normal_(model.psqt_bucket.weight, mean=0.0, std=12.0)
        nn.init.normal_(model.l2_w, mean=0.0, std=0.22)
        nn.init.normal_(model.l2_b, mean=0.15, std=0.15)
        nn.init.normal_(model.l3_w, mean=0.0, std=0.35)
        nn.init.normal_(model.l3_b, mean=0.15, std=0.15)
        nn.init.normal_(model.out_w, mean=0.0, std=0.40)
        nn.init.normal_(model.out_b, mean=0.0, std=0.10)
        nn.init.normal_(model.wdl_vol_w, mean=0.0, std=0.35)
        nn.init.normal_(model.wdl_vol_b, mean=0.0, std=0.20)
        model.clamp_quant_safe_()
    return model


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="TULPAR Gen-3 (TULP3) PyTorch 2.x Trainer & Exporter")
    ap.add_argument("--data", nargs="+", type=Path, default=None, help="Girdi .t8bin dosyaları")
    ap.add_argument("--out", type=Path, required=True, help="Çıktı TULP3 .nnue dosya yolu")
    ap.add_argument("--export-dummy", action="store_true", help="Parite/NPS doğrulaması için rastgele ağırlıklı Gen-3 .nnue ihraç et")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--save-dir", type=Path, default=None)
    ap.add_argument("--gpu-profile", default="auto", choices=["auto", "A100_80GB", "A100_40GB", "L4_24GB", "CPU_FALLBACK"])
    ap.add_argument("--phase", default="bootstrap", choices=["bootstrap", "finetune"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--wdl-lambda-min", type=float, default=0.35)
    ap.add_argument("--wdl-lambda-max", type=float, default=0.45)
    ap.add_argument("--loss-power", type=float, default=2.5)
    ap.add_argument("--w-full", type=float, default=1.00)
    ap.add_argument("--w-wdl", type=float, default=0.05)
    ap.add_argument("--w-vol", type=float, default=0.03)
    ap.add_argument("--l1-size", type=int, default=G3_L1_DEFAULT)
    ap.add_argument("--l2-size", type=int, default=G3_L2_SIZE, choices=[16, 32])
    ap.add_argument("--no-wdl-vol", action="store_true", help="Ölü WDL/Volatility yan kafasını tamamen devre dışı bırak")
    ap.add_argument("--warm-widen-from", type=Path, default=None, help="Net2Net L1=1024 -> L1=2048 sıcak genişletme kaynak .pt")
    ap.add_argument("--val-split", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-auto-resume", action="store_true")
    ap.add_argument("--override-lr", action="store_true")
    ap.add_argument("--save-every-steps", type=int, default=500)
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--max-seconds", type=int, default=0, help="Sert çalışma süresi limiti (sn); dolunca val + kayıt + .nnue export ile temiz çıkış")
    args = ap.parse_args(argv)

    if args.export_dummy:
        model = create_dummy_gen3_model(seed=args.seed, l1_size=args.l1_size, l2_size=args.l2_size, use_wdl_vol=not args.no_wdl_vol)
        out_p = export_tulpar_gen3_nnue(model, args.out)
        if args.checkpoint is not None:
            atomic_torch_save({"arch": "TULP3", "model": model.state_dict()}, args.checkpoint)
        print(f"[DUMMY GEN-3 EXPORTED] {out_p} ({out_p.stat().st_size / (1024*1024):.2f} MB)")
        return 0

    if not args.data:
        ap.error("--data gereklidir (--export-dummy kullanılmadığında).")

    use_comp: Optional[bool] = True if args.compile else (False if args.no_compile else None)
    train_tulpar_gen3(
        data_paths=args.data,
        out_nnue=args.out,
        checkpoint_path=args.checkpoint,
        resume_path=args.resume,
        save_dir=args.save_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        wdl_lambda_min=args.wdl_lambda_min,
        wdl_lambda_max=args.wdl_lambda_max,
        loss_power=args.loss_power,
        w_full=args.w_full,
        w_wdl=args.w_wdl,
        w_vol=args.w_vol,
        l1_size=args.l1_size,
        l2_size=args.l2_size,
        use_wdl_vol=not args.no_wdl_vol,
        warm_widen_from=args.warm_widen_from,
        val_split=args.val_split,
        num_workers=args.workers,
        use_compile=use_comp,
        gpu_profile=args.gpu_profile,
        phase=args.phase,
        auto_resume=not args.no_auto_resume,
        override_lr=args.override_lr,
        save_every_steps=args.save_every_steps,
        require_gpu=args.require_gpu,
        seed=args.seed,
        device_str=args.device,
        max_seconds=args.max_seconds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
