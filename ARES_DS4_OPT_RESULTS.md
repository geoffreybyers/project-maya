# Ares DeepSeek-V4.1-Flash-1214 Optimization Results (`04+41`)

- **Date:** 2026-12-20
- **Hardware:** Ares `04+41` (2× RTX 3090 24 GB, PCIe Gen3 x16, indices `0,1`; 4-socket Broadwell-EX 88c/176t, 4 NUMA nodes, 2 MiB static HugePages)
- **Model:** `DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL` (`/tank/llamacpp/models/maya/ds4/1214-UD-Q2_K_XL/maya-ds4`)
- **Base Commit:** `upstream/main` `v1.2.32` (`83f43b71`), branch `ares-ds4-opt`
- **Production Constraints Preserved:** `--max-context 1048576`, `--parallel 2`, `DS4_SPLIT=10,20,10@0`, GPUs `83+c3` untouched, `1017 Maya-S` backup untouched
- **Production Deployed Choice:** **Option A (100% Target-Lossless, `300W`)** — chosen because accuracy matters more than speed. All Phase 2/3 code and calibration data are preserved opt-in/off-by-default for potential future use.

---

## 1. Master A/B Results Table (`bench_ds4.py` + Exact Full-Vocab KLD)

All candidates below ran on `:18095` against frozen expert profile `/tank/maya/exp-ds4/profile-1214-frozen.bin` and passed **5/5 quality gates** (`JSON`, `tool_calls`, `24K needle`, `68K needle`, `no repetition loops`).

| Variant | Target Quality / Decode KLD (1,089 tok) | Power | Load / CPU RAM | Short (code / tech / prose) | p95 ITL | Think | 24K Cold pp / dec | 24K Warm dec (TTFT) | 68K Cold pp (s) | C=2 agg (med/u) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prod `v1.2.18` baseline** | Baseline (`0.000` KL) | 225W | ~210s / 165 GB | 45.45 | ~74 ms | 47.32 | 890 / 40.1 | ~55.0 (6.3s) | 1,539 (36.7s) | 50.81 |
| `p0_base_300w_late0` (`v1.2.18` + `300W` + `LATE_MB=0`) | **Lossless (`0.000`)** | 300W | ~200s / 162 GB | 48.78 | — | 53.89 | — | 59.12 (5.72s) | 1,846 (31.5s) | 55.17 |
| `p1_dspark_q8_iq2_v48` (Phase 1 DSpark winner) | **Target-Lossless (`0.000`)** | 300W | ~195s / 161 GB | 49.97 (`60.9/50.2/38.8`) | 66.2 ms | 52.81 | 958.6 / 49.24 | 58.13 (5.68s) | 1,821 (31.9s) | 56.48 (34.2) |
| **Option A — `p1_lossless_j3` (DEPLOYED)** | **Target-Lossless (`0.000` KL, `+0.00%` PPL)** | **300W** | 212s / 161 GB | **50.14** (`60.2/51.3/38.9`) | **64.7 ms** | **57.19** (+20.9%) | **952.7 / 46.66** | **63.13** (5.70s) | **1,820** (31.3s) | **55.29** (33.7) |
| **Option B1 — `p1_j3_rp005`** *(orig weights + `ROUTE_PRIOR=0.05`)* | `0.0178` KL, `98.07%` top-1, `+1.26%` PPL | 300W | 216s / 161 GB | 53.34 (`68.6/50.2/41.2`) | 62.4 ms | 55.97 | 928.7 / 54.14 | 61.04 (5.72s) | 1,781 (31.4s) | 60.74 (37.1) |
| **Option B2 — `p1_j3_rp015`** *(orig weights + `ROUTE_PRIOR=0.15`)* | `0.0243` KL, `97.15%` top-1, `+1.63%` PPL | 300W | 160s / 161 GB | **53.23** (`68.9/51.7/39.1`) | 63.2 ms | 56.32 | 925.4 / 57.26 | **66.79** (5.70s) | 1,855 (31.3s) | **61.30** (37.9) |
| **Option C — `p2_30L_j3`** *(`L05–L34` Asym `IQ1_S`, `hot=32`, `RP=0`)* | `0.0661` KL, `93.48%` top-1, `+2.09%` PPL | 300W | **85s / 102 GB** | 52.16 (`64.7/49.9/41.9`) | 64.1 ms | 56.83 | **1,272.6 / 56.34** | 63.55 (**4.93s**) | **2,204** (26.4s) | 61.46 (35.4) |
| **Option D1 — `p2_30L_j3_rp005`** *(`L05–L34` Asym + `RP=0.05`)* | `0.0739` KL, `93.94%` top-1, `+3.06%` PPL | 300W | **74s / 102 GB** | **54.71** (`66.0/54.2/44.0`) | **58.1 ms** | 56.44 | **1,282.0 / 60.29** | **67.12** (**4.87s**) | **2,184** (26.1s) | **62.78** (**38.1**) |
| **Option D2 — `p2_30L_j3_rp010`** *(`L05–L34` Asym + `RP=0.10`)* | `0.0677` KL, `92.93%` top-1, `+1.14%` PPL | 300W | 125s / 102 GB | 52.13 (`65.3/50.6/40.5`) | 59.8 ms | 56.91 | 1,216.4 / 55.61 | **71.20** (4.94s) | 2,141 (26.6s) | 59.20 (35.8) |

---

## 2. Exact Decode-Step KLD & PPL Measurements (`eval_ids.txt`, N = 1,089)

Measured using `DS4_DUMP_VIA_STEP=1` (`m.step()` per token, exercising active decode routing & `ROUTE_PRIOR` against unmodified `step_ref` baseline `PPL = 2.0732`):

| Config | Top-1 Match | Sure-Disagree (`p>0.9`) | Mean KL | Median KL | p95 KL | p99 KL | PPL (`2.0732` base) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p1_rp005` (orig weights + `RP=0.05`) | 98.07% | 0.09% | 0.01784 | 0.00002 | 0.03210 | 0.12276 | `2.0993` (`+1.261%`) |
| `p1_rp010` (orig weights + `RP=0.10`) | 97.34% | 0.09% | 0.02107 | 0.00002 | 0.05472 | 0.18393 | `2.0976` (`+1.176%`) |
| `p1_rp015` (orig weights + `RP=0.15`) | 97.15% | 0.09% | 0.02432 | 0.00003 | 0.06193 | 0.26285 | `2.1070` (`+1.634%`) |
| `p2_30L_rp000` (`L05–L34` `IQ1_S`, `RP=0`) | 93.48% | 0.18% | 0.06607 | 0.00085 | 0.30900 | 1.10705 | `2.1164` (`+2.086%`) |
| `p2_30L_rp005` (`L05–L34` `IQ1_S`, `RP=0.05`) | 93.94% | 0.37% | 0.07390 | 0.00071 | 0.29359 | 1.03462 | `2.1366` (`+3.058%`) |
| `p2_30L_rp010` (`L05–L34` `IQ1_S`, `RP=0.10`) | 92.93% | 0.09% | 0.06767 | 0.00078 | 0.33375 | 1.05732 | `2.0968` (`+1.141%`) |

### 8-Layer Phase 2 Sensitivity Probe (`L05,10,15,20,25,30,35,39`, `hot=32`, window KLD vs `PPL = 2.0835`)
- **Probe C (`IQ2_XXS / IQ2_XXS`, `9.12 MB/exp`):** `top1=97.15%`, `0.00%` sure-dis, `KL=0.01118` (`med 0.00004`), `PPL 2.0831 (-0.019%)`, `+104` VRAM experts (8L).
- **Probe A (`IQ1_S / Q2_K`, `8.48 MB/exp`):** `top1=96.24%`, `0.00%` sure-dis, `KL=0.01553` (`med 0.00007`), `PPL 2.0939 (+0.497%)`, `+148` VRAM experts (8L).
- **Probe B (`IQ1_S / IQ1_S`, `6.91 MB/exp`):** `top1=95.78%`, `0.00%` sure-dis, `KL=0.02146` (`med 0.00010`), `PPL 2.0872 (+0.176%)`, `+274` VRAM experts (8L).
- **Key finding:** Leaving `L35–L39` unmodified prevented hidden-state drift into DSpark's `main_proj`/`confidence_head`, restoring DSpark acceptance from `80.6% → 82.8%` (`3.17 → 4.08 tok/rnd` on `ids80`).

---

## 3. Production Option A Configuration (`04+41`)

- **Binary:** `/tank/maya/project-maya-v1.2.32-opt/build/maya-ds4` (compiled inside `local/maya-runtime:v1.2.31`, Ubuntu 24.04 / glibc 2.39 / CUDA 13.0.1 / `sm_86`)
- **Config:** `/tank/maya/panel/v1.2.31/ds4-s-04+41.json` (original backed up at `ds4-s-04+41.json.pre-opt`)
- **Power limit:** `300 W` on `04+41` (measured peak temps `64°C / 69°C`)
- **Added / updated env vars over `v1.2.18`:**
  - `MAYA_DS4_LATE_MB=0` (reclaims `512 MiB/GPU` = `1.024 GB` VRAM held back by `vram-late.txt`)
  - `MAYA_DS4_MTP_DENSE_REQ=q8_0` (compresses DSpark's `1.17 GB` BF16 dense weights by `0.53 GB` on CUDA1)
  - `DS4_MTP_QUANT=iq2_xxs` (compresses DSpark's MXFP4 MTP experts `18.8 → 8.70 MB/exp`; cached in `<pack>/mtp-iq2_xxs-L{40..42}.bin`)
  - `MAYA_DS4_DRAFT_VRAM=48` (2× more DSpark VRAM experts per block, plus +41 extra trunk experts on CUDA1)
  - `MAYA_DS4_LANE_XQ=1` (parallel Q8_K input activation quantization on the CPU lane, bit-exact)
  - `MAYA_DS4_LANE_JOBS=3` (targets 3 jobs/core per NUMA node so all 22 cores/socket stay active on small-miss layers, `-7.5%` per CPU expert, bit-exact)

---

## 4. Ruled-Out Optimizations (Measured & Discarded)

- **`MAYA_DS4_DENSE_REQ` (`q5_k`, `q5_k+shared`, `iq4_xs`):** Quality passed (`KL 0.0053–0.0088`), but flat-to-slower (`Think` dropped `53.89 → 49.0–51.7`, `C=2` dropped `55.17 → 52.5–54.1`) because `L27–L39` are already `Q6_K` and losing `MAYA_DS4_Q8MV_TC=1` cancels the extra VRAM experts.
- **`MAYA_DS4_GRAPHS=1`:** Fixed `Q8Round::J{}` zero-init and `graphs_gate()` `else if` bug; verified bit-exact (`GC IDENTICAL 32 32`, zero disarms), but `-3.5%` to `-5%` slower than eager on Ares due to refill latency + `--reserve-mib 750` costing 26 VRAM experts.
- **`MAYA_DS4_DRAFT_COST=1 --dspark-conf 0.20`:** Over-drafted (`73%` vs `82%` acceptance), slowing lossless Short `49.97 → 48.15` and 24K Warm `58.13 → 50.81`.
- **`MAYA_DS4_CPU_LANE=smt` (176 threads):** Severe Broadwell AVX2 contention (`32.76` vs `51.81 tok/s`, CPU lane `19.20` vs `11.71 ms/tok`).

---

## 5. Preserved Artifacts for Future Reuse (on Ares)

- **Benchmark JSONs:** `/tank/maya/exp-ds4/results-phase0/`, `results-p1/`, `results-p2/`
- **Frozen profile & eval corpus:** `/tank/maya/exp-ds4/profile-1214-frozen.bin`, `kld-phase0/eval_ids.txt`, `calib_ids.txt`
- **40×5120 activation importance matrix (801 KB):** `/tank/maya/exp-ds4/imat-1214.bin`
- **176-thread asymmetric repacker (792 KB):** `/tank/maya/exp-ds4/repack_asym` (source: `tools/ds4/repack_asym.cpp`)
- **To enable Option B later (zero repacking):** add `"MAYA_DS4_ROUTE_PRIOR": "0.05"` (or `"0.15"`) to `ds4-s-04+41.json`.
- **To regenerate Option C/D later (~18 min on 176t):**
  ```bash
  /tank/maya/exp-ds4/repack_asym \
    --pack /tank/llamacpp/models/maya/ds4/1214-UD-Q2_K_XL/maya-ds4 \
    --profile /tank/maya/exp-ds4/profile-1214-frozen.bin \
    --imat /tank/maya/exp-ds4/imat-1214.bin \
    --out /tank/maya/exp-ds4/asym-mid-30L \
    --layers 5-34 --hot 32 --gu iq1_s --dn iq1_s --threads 176
  ```
  Then set `"MAYA_DS4_ASYM_DIR": "/tank/maya/exp-ds4/asym-mid-30L"` in `ds4-s-04+41.json`.
