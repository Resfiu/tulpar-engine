# Tulpar 1.0

**Tulpar 1.0** is an original standalone C++17 UCI chess engine with an embedded **Gen-3 (`TULP3`) NNUE** evaluation network (`HalfKAv2`, 32 symmetric king buckets, `L1=2048` pairwise clipped-ReLU feature transformer with bit-exact NNZ neuron permutation, `8 × [L2=16 → L3=32 → 1]` int8 AVX2/VNNI inference).

- **Author:** Seref Gul
- **License:** GPLv3 ([LICENSE](LICENSE))
- **Protocol:** UCI (Universal Chess Interface)
- **Distribution:** Single standalone executable with zero-copy embedded NNUE weights (no external `.nnue` file required at runtime)
- **Bench Signature (`bench` / depth 10):** `654307` nodes (bit-exact identical across `avxvnni`, `bmi2`, `avx2`, and `popcnt` builds)
- **Downloads / Releases:** [Latest Release (v1.0)](https://github.com/Resfiu/tulpar-engine/releases/latest) ([Source Repository](https://github.com/Resfiu/tulpar-engine))

---

## Estimated Strength (10+0.1 STC Gauntlet Anchored to CCRL Reference Engines)

Calibrated locally on the `Tulpar 1.0` (`avxvnni`, embedded Gen-3 NNUE) binary with **Ordo 1.0** (`-Q -D -W -s 1000 -m`, fixed anchors) over 240 games (`10+0.1` short time control, 1 thread, 64 MB hash, `AdaptiveMode=false`, `UHO_Lichess_4852_v1.epd`, `-repeat`, **0 Tulpar time forfeits, 0 crashes, 0 illegal moves**) against four official CCRL anchor engines (`Weiss 2.0`, `Berserk 8.5.1`, `Caissa 1.14.1`, `Obsidian 13.0`):

| Configuration | Score (240g) | Ordo (CCRL Blitz Anchors) | Ordo (CCRL 40/15 Anchors) | Tulpar Forfeits |
|---|---:|---:|---:|---:|
| **Tulpar 1.0 (`AdaptiveMode=false`, default)** | `86.0 / 240 (35.8%)` | **`3451.6 ± 44.9`** | **`3359.7 ± 44.4`** | **`0`** |

> *Note:* The reference gauntlet above was played at `10s+0.1s` STC (not official CCRL `2m+1s` / `40/15` time controls), using CCRL ratings of the four anchor engines solely to set the Ordo scale. Across all 240 games, Tulpar 1.0 had `0` time forfeits, crashes, or illegal moves (`Berserk 8.5.1` recorded `1` timeout and `4` crashes during its 60-game match).

### Per-Opponent Breakdown (`AdaptiveMode=false`, 60 games each at `10+0.1`)
| Opponent | CCRL Blitz Anchor | Score | W / D / L |
|---|---:|---:|---:|
| **Weiss 2.0** | `3319` | `45.0 / 60 (75.0%)` | `+41 =8 -11` |
| **Berserk 8.5.1** | `3576` | `20.5 / 60 (34.2%)` | `+13 =15 -32` |
| **Caissa 1.14.1** | `3646` | `13.5 / 60 (22.5%)` | `+6 =15 -39` |
| **Obsidian 13.0** | `3718` | `7.0 / 60 (11.7%)` | `+0 =14 -46` |

---

## Key Features

### Search Engine
- **Board & Movegen:** Fancy Magic Bitboards (`O(1)` sliding attacks; optional BMI2 `PEXT` on `bmi2`/`avxvnni` targets, Fancy Magic on `avx2` to avoid slow microcoded PEXT on AMD Zen 1/2), staged move ordering (TT-move fast path, SEE-partitioned good/bad captures, killers, countermoves, quiet moves with early quiet-skip).
- **Multi-Threading:** Lockless 4-way XOR `TTBucket` Lazy SMP (`1–256` threads, lazy worker & TT allocation with 2 MB large-page support up to `4096 MB` hash).
- **Pruning & Reductions:**
  - Fractional LMR with Hindsight LMR adjustment, `cutoffCnt` LMR, improving/TT-PV/cut-node modulation, and deeper/shallower LMR re-searches.
  - Singular Extensions, controlled Double Extensions, Singular Multi-Cut, and Negative Extensions.
  - Null Move Pruning with endgame Zugzwang verification, ProbCut, Reverse Futility Pruning, Razoring, Internal Iterative Reduction (IIR), LMR-depth Futility/History/SEE pruning, and QSearch Quiet-Evasion Pruning.
- **History & Correction:**
  - Butterfly Quiet History, 1/2/4-ply Continuation History, Capture History.
  - Multi-table Correction History (`Pawn`, `White/Black Non-Pawn`, `Minor`, `Major`, and `Continuation` correction tables).
- **Optional Adaptive Opponent-Aware Mode (`AdaptiveMode`, default `false`):**
  - Neutral `STANDARD` search is enabled by default for deterministic testing and tournament draw adjudication. When `AdaptiveMode=true`, monitors PV agreement and evaluation shock to switch smoothly between Predator, Standard, and Survival profiles.

### Embedded Gen-3 (`TULP3`) NNUE
- **Architecture:** `32 × 768 → 2048` (per-perspective symmetric king buckets, `QA=255` int16 accumulator with per-bucket **Finny Tables**) → pairwise clipped-ReLU (`1024` + `1024` → `2048` uint8) → **NNZ-permuted** sparse 4-byte chunk extraction → `8` output buckets × `[L2=16 → L3=32 → 1]` + PSQT skip connection + WDL/Volatility head.
- **Zero-Copy Embedded Weights:** Linked into `.rdata`/`.rodata` via `.incbin` with 64-byte alignment so feature transformer weights are read directly without heap duplication (`< 20 MB` startup RAM before `isready`).
- **Training:** Self-contained PyTorch trainer included in [`trainer/train_tulpar_gen3.py`](trainer/train_tulpar_gen3.py) along with the built-in `./tulpar datagen output=selfplay.t8bin games=100 threads=4 nodes=5000` self-play generator (`./tulpar datagen --help` prints usage). Trained from scratch in PyTorch on ~8.6 billion clean deep positions (`test80` BT4 distribution) with exact integer-quantization parity verified.
- **SIMD Acceleration:** Hardware `vpdpbusd` on **AVX-VNNI**, **AVX2** (`maddubs`), and bit-exact portable **POPCNT/scalar** fallback.

---

## UCI Options

| Option | Type | Default | Range | Description |
|---|---|---|---|---|
| `Threads` | spin | `1` | `1..256` | Number of Lazy SMP search threads |
| `Hash` | spin | `32` | `1..4096` | Transposition table size in MB |
| `Clear Hash` | button | — | — | Clears TT and search heuristic tables |
| `Ponder` | check | `false` | `true/false` | Enable pondering (`bestmove ... ponder ...` and `go ponder` / `ponderhit`) |
| `Move Overhead` | spin | `20` | `0..500` | Safety buffer (ms) to prevent GUI time forfeits |
| `EvalFile` | string | `<embedded>` | path / `<embedded>` | Uses zero-copy built-in NNUE by default; set a file path to load an external `.nnue` |
| `NNUEBlend` | spin | `100` | `0..100` | NNUE weight percentage (`100` = pure NNUE) |
| `AdaptiveMode` | check | `false` | `true/false` | Optional dynamic opponent-aware Predator/Survival mode |
| `SurvivalMode` | check | `false` | `true/false` | Force anti-loss Survival mode |
| `PredatorMode` | check | `false` | `true/false` | Force high-contempt Predator mode |
| `LossPenaltyK` | spin | `35` | `10..100` | Survival mode WDL loss-aversion factor (`value / 10.0`) |

---

## Building from Source

Requires a C++17 compiler (`g++` or `clang++`) and Python 3 (only for `scripts/fetch_net.py`, which automatically downloads and SHA-256 verifies `tulpar_gen3_best.nnue` if not already present locally):

```bash
# Build for your current CPU (recommended for local use)
make native

# Or build portable distribution binaries:
make avxvnni   # Intel Alder Lake / Raptor Lake+ (AVX-VNNI + BMI2 PEXT)
make bmi2      # Intel Haswell+ / AMD Zen 3+ (AVX2 + BMI2 PEXT)
make avx2      # Modern x86-64 without PEXT (recommended for AMD Zen 1 / Zen+ / Zen 2)
make popcnt    # Older x86-64 CPUs (SSE4.2 + POPCNT; no SIMD NNUE, ~6x slower than avx2)

# Verify bit-exact bench signature (expected: 654307 nodes):
./tulpar bench
```

To build without embedding weights (external `EvalFile`):
```bash
make native EMBED=0
```

---

## Prebuilt Releases & Network Hosting

- **No Git LFS bloat:** `tulpar_gen3_best.nnue` (`97.01 MiB`, SHA-256 `9a2c914d0aaea967999fea2d9aedc8ba5a4af984cca069307dbeb20e985f324e`) is excluded from Git history and hosted as a release asset ([`net-tulp3`](https://github.com/Resfiu/tulpar-engine/releases/tag/net-tulp3)). Both `Makefile` (`make net`) and [`.github/workflows/release.yml`](.github/workflows/release.yml) automatically verify local weights or fetch and SHA-256-verify them via [`scripts/fetch_net.py`](scripts/fetch_net.py).
- **Automated Release Matrix:** [Latest Release (v1.0)](https://github.com/Resfiu/tulpar-engine/releases/latest) provides Windows & Linux x86-64 standalone binaries (`avxvnni`, `bmi2`, `avx2`, `popcnt`) with `SHA256SUMS.txt`.

---

## Credits & Acknowledgments

- **Leela Chess Zero (`Lc0`)** project & contributors for the public `test80` training data distribution.
- **Ronald Friederich** for the **PeSTO** Piece-Square Tables used in the HCE fallback and move ordering.
- **Chess Programming Wiki (CPW)**, **Stockfish**, and **Obsidian** authors/communities for foundational alpha-beta search and NNUE literature (Magic Bitboards, Lazy SMP, Hindsight LMR, Correction History, Finny Tables).
- **Disservin** ([`fastchess`](https://github.com/Disservin/fastchess)) and **Miguel A. Ballicora** (`Ordo`) for match adjudication and Elo calibration tooling.

## License

Tulpar is free software distributed under the **GNU General Public License v3.0 (GPLv3)**. See [LICENSE](LICENSE) for full terms.
