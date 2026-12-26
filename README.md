# Privacy-Preserving Sensor-Fusion Fall Detection on Edge NPU

**Real-Time Multimodal Edge AI (24 GHz FMCW Radar + 8×8 ToF LiDAR) on NXP FRDM-MCXN947 (ARM Cortex-M33 + eIQ Neutron NPU, Zephyr RTOS)**

> **Note on Repository Visibility:** Full firmware source code, training scripts, and quantized weights are kept in a private repository due to ongoing R&D and commercialization exploration. This showcase provides verified on-silicon benchmarks, real recorded hardware telemetry, and live sensor-fusion replay visualizations. Happy to walk through the complete C/C++/Zephyr/PyTorch architecture during technical interviews.

---

## Live On-Silicon Replay (Real Recorded Hardware Telemetry)

Below is an unedited replay of live telemetry streamed from the NXP FRDM-MCXN947 during a real standing fall, post-fall floor immobility, and recovery (getting back up):

![Live 8x8 ToF + 16-Gate Radar + TinyML Fall Detection Replay](live_fall_replay_clean.gif)

* **Left:** Live ST VL53L5CX 8×8 ToF depth grid (exact millimeter readings per cell — zero RGB camera, 100% privacy-preserving).
* **Top-Right:** Live HLK-LD2410 24 GHz FMCW Radar 16-gate range energy profile.
* **Middle-Right:** Raw INT8 dual-branch neural network logits (`[-128..+127]`) + 2D kinematic guardrail status.
* **Bottom-Right:** Synchronized rolling depth & logit waveforms.

---

## System Architecture

```text
┌──────────────────────────────┐     ┌─────────────────────────────────────────────────┐
│ 24 GHz FMCW Radar HLK-LD2410 │     │ 8x8 Multi-Zone ToF LiDAR (ST VL53L5CX)          │
│ UART 256k | 50x16 Energy     │     │ I2C 400k | 15x8x8 Depth Grid (Zero Cameras)     │
└──────────────┬───────────────┘     └─────┬──────────────────────────────┬────────────┘
               │                           │                              │
               ▼                           ▼                              │
┌─────────────────────────────────────────────────────────┐               │
│ NXP eIQ Neutron NPU (92.4% Offload | 4.76 ms | 9.4 KB)  │               │
│ ┌─────────────────────────┐ ┌─────────────────────────┐ │               ▼
│ │ Branch A: 1D TC-ResNet  │ │ Branch B: 2D Micro-Conv │ │  ┌─────────────────────────┐
│ │ d={1,2,4,8} + Attn->32  │ │ 15x Conv2D + Attn -> 16 │ │  │ ARM Cortex-M33 (141 us) │
│ └────────────┬────────────┘ └────────────┬────────────┘ │  │ 2D Kinematic Guardrail  │
│              └─────────────┬─────────────┘              │  │ Zero-FPU | 0 Hardcoded  │
│                            ▼                            │  │ 85th-Pct Bg + Centroid  │
│              ┌───────────────────────────┐              │  └────────────┬────────────┘
│              │ Fusion Classifier (48->4) │              │               │
│              │ INT8 Logits (0 Bias)      │              │               │
│              └─────────────┬─────────────┘              │               │
└────────────────────────────┼────────────────────────────┘               │
                             └──────────────────────┬─────────────────────┘
                                                    ▼
                               ┌─────────────────────────────────────────┐
                               │ Complementary Hybrid Fusion Gate        │
                               │ NN Margin: (Fall - Normal) >= +15       │
                               │ AND 2D Vertical-Collapse (KDROP == 1)   │
                               └────────────────────┬────────────────────┘
                                                    ▼
                               ┌─────────────────────────────────────────┐
                               │ Real-Time Alert & Lossless Telemetry    │
                               │ Onboard RGB LED + UART (@TEL) -> UDP    │
                               └─────────────────────────────────────────┘
```

---

## Measured On-Silicon Optimization (18.2× End-to-End Speedup)

All numbers below were measured directly on **NXP FRDM-MCXN947 @ 150 MHz** using Zephyr DWT hardware cycle timers (`timing_cycles_get`):

![On-Silicon 3-Stage NPU Speedup Benchmark](npu_silicon_benchmark.png)

| Stage | Execution Backend (FRDM-MCXN947 @ 150 MHz) | Total Latency | Speedup | Memory / Dispatch Audit |
| :--- | :--- | :---: | :---: | :--- |
| **Stage 0** | Baseline Bare-Metal C (`-Os`, scalar ToF 2D Conv) | `141.80 ms` | `1.0×` | `ToF Conv2` alone was `111.1 ms` (78% of runtime) |
| **Stage 1** | Bare-Metal **ARM CMSIS-NN SIMD** (`-O2`) | `42.73 ms` | **`3.3×`** | `Conv1D 12/12`, `Conv2D 30/30`, `Dense 3/3` SIMD; `5.75 KB` static SRAM |
| **Stage 2** | **NXP eIQ Neutron NPU** (TFLM + `NeutronGraph`) | **`7.78 ms`** | **`18.2×`** | `145/157` ops (**92.4%**) on NPU (`4.76 ms`), **`9,412 B`** TFLM Arena, **`141 µs`** 2D Guardrail |

### Key Model Compression & Embedded Engineering Highlights
* **88.1% Model Compression:** `138,254 → 16,446` parameters via Structured L1 Channel Pruning → Knowledge Distillation → Full INT8 Quantization (`16.68 KB` monolithic CMSIS-NN Flash / `63.3 KB` Neutron NPU FlatBuffer; **`91.0%`** verified unseen INT8 validation accuracy).
* **Solved Neutron NPU Batch-Size & Mixed-Sign Constraints:** Refactored time-distributed ToF convolutions (`N=15`) into 15 shared-weight `batch=1` graph branches so Neutron NPU delegates both Radar and ToF branches (`92.4%` offload vs. `71.2%` before); implemented a custom bit-exact mixed-sign `INT8×UINT8 → INT8` TFLM `MUL` kernel for Neutron SDK v3.0.0's post-Softmax requantization.
* **Eliminated 75% Zephyr UART Telemetry Drops:** Traced deferred-log ring buffer overflow (`CONFIG_LOG_PRINTK=y` saturating a 1 KB log buffer) and switched telemetry to direct unbuffered `printk` for 0% frame loss.

---

## Real-Hardware Sensor-Fusion Validation

Tested live on FRDM-MCXN947 silicon across standing falls, chair drops, crouches, sitting, standing still, and post-fall recovery—with **zero manual logit biasing** and **zero hardcoded room depths**:

![On-Silicon Multi-Scenario Sensor Fusion Validation](real_hardware_validation_chart.png)

### Demonstrated Complementary Sensor Fusion
* **Panel A (Standing Drop + Floor + Get Back Up):** Caught the acute drop (`6` consecutive alert frames, `F-N` up to `+83`) and produced **0 false alarms** during post-fall floor immobility and standing back up.
* **Panel B (Sit Down → Chair Drop):** During normal sitting (`t ≈ 4 s`), the 2D kinematic filter triggered (`KDROP = 1`) while the **Neural Network rejected it (`F-N = -87`)** → **0 false alarm**. During the actual chair drop (`t ≈ 21 s`), **both** agreed → **detected (`3` frames)**.
* **Panel C (2× Hard-Negative Crouches):** The raw Neural Network spiked `20+` times (up to `F-N = +76`), while the **2D vertical-centroid physics (`Δy ≈ 0.2` rows)** suppressed **100%** of them → **0 false alarms**.

### Verified Silicon Boot Profiler Excerpt
```text
[00:00:01.433,000] <inf> inference_npu: ---------------- Per-Op eIQ Neutron NPU Profile ----------------
[00:00:01.433,000] <inf> inference_npu: Operator               | Calls |  Time (us) |   Share
[00:00:01.433,000] <inf> inference_npu: NeutronGraph           |     3 |       4764 |   64.5%
[00:00:01.433,000] <inf> inference_npu: SUM                    |     2 |       1489 |   20.1%
[00:00:01.433,000] <inf> inference_npu: MUL                    |     2 |        842 |   11.4%
[00:00:01.433,000] <inf> inference_npu: SOFTMAX                |     2 |        260 |    3.5%
[00:00:01.433,000] <inf> care_radar_main: 🏆 3-STAGE SILICON SPEEDUP AUDIT (NXP FRDM-MCXN947 @ 150 MHz)
[00:00:01.433,000] <inf> care_radar_main:   • Stage 0 (Baseline Scalar ToF, -Os)  : 141,803 us (141.80 ms) |  1.0x
[00:00:01.433,000] <inf> care_radar_main:   • Stage 1 (CPU CMSIS-NN SIMD, -O2)    :   42732 us ( 42.73 ms) |  3.3x vs Baseline
[00:00:01.433,000] <inf> care_radar_main:   • Stage 2 (eIQ Neutron NPU Total)     :    7777 us (  7.78 ms) | 18.2x vs Baseline
[00:00:01.433,000] <inf> care_radar_main:       (NPU Invoke=7420 us | 2D Guardrail=141 us | Arena=9412 B)
```

---

## Tech Stack
`Embedded C / C++17` · `Zephyr RTOS` · `NXP FRDM-MCXN947 (Cortex-M33 + eIQ Neutron NPU)` · `TFLite Micro` · `ARM CMSIS-NN` · `PyTorch (Pruning / Distillation / QAT)` · `24 GHz FMCW Radar (HLK-LD2410)` · `8×8 ToF LiDAR (ST VL53L5CX)` · `PlotJuggler UDP` · `OpenCV`
