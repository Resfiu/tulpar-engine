# TalkChess Release Announcement Draft — Tulpar 1.0

**Title:** `Tulpar 1.0 released (standalone C++17 UCI engine with embedded Gen-3 NNUE; ~3470 Ordo in 10+0.1 STC gauntlet anchored to CCRL Blitz)`

---

Hello everyone,

I am pleased to announce the first public release of **Tulpar 1.0**, an original standalone C++17 UCI chess engine developed by Seref Gul.

- **License:** GPLv3 ([LICENSE](../LICENSE))
- **Protocol:** UCI (single standalone binary with zero-copy embedded NNUE)

### Highlights
- **Single-file standalone distribution:** The Gen-3 (`TULP3`) NNUE network is embedded directly inside `.rdata`/`.rodata` (via `.incbin` with 64-byte alignment for zero-copy inference), so no external `.nnue` file is needed. External networks can still be loaded via `EvalFile`.
- **Gen-3 (`TULP3`) NNUE Architecture:**
  - `32 × 768 → 2048` per-perspective symmetric king buckets (`QA=255` int16 accumulator with Finny Tables)
  - Pairwise clipped-ReLU (`1024 + 1024 → 2048` uint8) with bit-exact **NNZ neuron permutation**
  - `8` output buckets × `[L2=16 → L3=32 → 1]` + PSQT skip connection + WDL/Volatility head
  - Self-contained PyTorch trainer included (`trainer/train_tulpar_gen3.py`) along with `./tulpar datagen`; network trained on ~8.6B clean deep positions (`test80` BT4 distribution)
  - SIMD kernels for **AVX-VNNI**, **AVX2**, and bit-exact **POPCNT/scalar** fallback
- **Search Features:**
  - Fancy Magic Bitboards (hardware BMI2 `PEXT` enabled on `bmi2`/`avxvnni`; Magic multiplication on `avx2` for full speed on AMD Zen 1/Zen 2)
  - Staged move ordering with TT-move fast path and early quiet-skip
  - Lockless 4-way XOR Lazy SMP (`1–256` threads, lazy `Hash` `1–4096 MB` with 2 MB large pages)
  - Fractional LMR with Hindsight LMR adjustment, `cutoffCnt` LMR, and deeper/shallower LMR re-searches
  - Singular / Double / Multi-Cut / Negative Extensions, NMP with endgame Zugzwang verification, ProbCut, RFP, Razoring, IIR, LMR-depth Futility/History/SEE pruning, QSearch Quiet-Evasion Pruning
  - Butterfly + 1/2/4-ply Continuation + Capture History, plus 6-table Correction History
  - Full UCI compliance: live per-depth `info depth` with `seldepth`/`hashfull`/full PV, `go ponder`/`ponderhit`, `go infinite`, `go searchmoves`, FIDE legal en passant Zobrist hashing, and 3-fold repetition handling.
  - **Neutral Default (`AdaptiveMode=false`):** Standard tournament evaluation by default (`AdaptiveMode`, `SurvivalMode`, `PredatorMode`, and `LossPenaltyK` available as optional UCI options).

### Estimated Strength (10+0.1 STC Reference Gauntlet)
Tested locally with `fastchess` + **Ordo 1.0** (anchored to four CCRL reference engines, `10+0.1` STC, 1 thread, 64 MB hash, `UHO_Lichess_4852_v1.epd`, `-repeat`, **0 time forfeits, 0 illegal moves**):

- **Tulpar 1.0 (`AdaptiveMode=false`, default):** `90.5 / 240 (37.7%)` → **`3465.7 ± 39.7` Ordo (CCRL Blitz anchors)** / **`3373.4 ± 39.4` Ordo (CCRL 40/15 anchors)**
- **Tulpar 1.0 (`AdaptiveMode=true`):** `92.5 / 240 (38.5%)` → **`3473.7 ± 37.9` Ordo (CCRL Blitz anchors)** / **`3380.1 ± 37.8` Ordo (CCRL 40/15 anchors)**
  - vs Weiss 2.0 (`3319`): `42.5 / 60 (70.8%)` (`+33 =19 -8`)
  - vs Berserk 8.5.1 (`3576`): `22.5 / 60 (37.5%)` (`+13 =19 -28`)
  - vs Caissa 1.14.1 (`3646`): `18.5 / 60 (30.8%)` (`+5 =27 -28`)
  - vs Obsidian 13.0 (`3718`): `9.0 / 60 (15.0%)` (`+0 =18 -42`)

### CCRL Readiness & Verification
- **Defaults:** `Threads = 1` (`1..256`), `Hash = 32` (`1..4096`), `Ponder = false`, `Move Overhead = 20`, `AdaptiveMode = false`, `EvalFile = <embedded>`
- **Bench Signature (`bench` / depth 10):** `654307` nodes (verified bit-exact identical across standalone `avxvnni`, `bmi2`, `avx2`, and `popcnt` builds)
- **Verified:** Startup RAM `< 50 MB`, full UCI protocol suite (`info depth`/full PV, `go infinite`, `go ponder`/`ponderhit`, `go searchmoves`, piped BOM+`quit`), `Threads=4 / Hash=1024 / tc=40/60` repeating-clock stress test, and 200-game regression validation.

### Credits & Acknowledgments
- **Lc0** community (`test80` dataset), **Ronald Friederich** (PeSTO tables), **CPW / Stockfish / Obsidian** communities, **Disservin** (`fastchess`), and **Miguel A. Ballicora** (`Ordo`).

### Downloads & Source
- **GitHub / Releases (Windows & Linux x86-64: `avxvnni`, `bmi2`, `avx2`, `popcnt`):** `<INSERT_GITHUB_RELEASE_URL>`

Feedback, bug reports, and testing on rating lists (CCRL, CEGT, SPCC, etc.) are very welcome!

Best regards,
Seref Gul
