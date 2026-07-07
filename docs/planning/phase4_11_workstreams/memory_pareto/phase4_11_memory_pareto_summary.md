# Phase 4.11 Memory-Pareto Summary

**Shape:** [100, 27] (PAMAP2 real-shape)

**Generated:** 2026-05-03

**Arena Budget:** 64 KB (ESP32-S3 activation memory)


---

## Reference Boards

| Board | Latency (us) | Memory (KB) | Notes |

|-------|-------------|-------------|-------|

| CNN1D_SMALL_INT8 | 38,615 | 64 | Pareto optimal on latency+accuracy |

| dscnn_tiny_stride4_INT8 | 85,904 | 64 | DSCNN baseline |


---

## Memory vs Zero-Shot Score (Top-50)

| Rank | Candidate | Family | Peak KB | Zero-Shot Score | Latency Rank (vs CNN1D_SMALL) |

|------|-----------|--------|---------|----------------|-------------------------------|

| 1 | nas_candidate_01 | CNN1D | 570.86 | 0.999494 | 21.85x |

| 2 | nas_candidate_02 | DSCNN | 370.11 | 0.999218 | 33.73x |

| 3 | nas_candidate_03 | CNN1D | 1150.39 | 0.999186 | 35.12x |

| 4 | nas_candidate_04 | CNN1D | 20.02 | 0.999020 | 42.31x |

| 5 | nas_candidate_05 | CNN1D | 14.22 | 0.998957 | 45.02x |

| 6 | nas_candidate_06 | CNN1D | 25.00 | 0.997914 | 90.05x |

| 7 | nas_candidate_07 | CNN1D | 36.47 | 0.997298 | 116.63x |

| 8 | nas_candidate_08 | CNN1D | 4553.52 | 0.997199 | 120.88x |

| 9 | nas_candidate_09 | CNN1D | 15.05 | 0.996006 | 172.38x |

| 10 | nas_candidate_10 | CNN1D | 583.20 | 0.995018 | 20.83x |

| 11 | nas_candidate_11 | MLP | 669.92 | 0.993112 | 297.30x |

| 12 | nas_candidate_12 | DSCNN | 206.05 | 0.992146 | 15.29x |

| 13 | nas_candidate_13 | DSCNN | 251.17 | 0.991488 | 43.70x |

| 14 | nas_candidate_14 | DSCNN | 392.58 | 0.991467 | 44.60x |

| 15 | nas_candidate_15 | DSCNN | 588.86 | 0.991149 | 58.32x |

| 16 | nas_candidate_16 | MLP | 219.14 | 0.991024 | 63.71x |

| 17 | nas_candidate_17 | CNN1D | 16.71 | 0.990871 | 70.32x |

| 18 | nas_candidate_18 | CNN1D | 21.38 | 0.990023 | 106.91x |

| 19 | nas_candidate_19 | CNN1D | 4553.52 | 0.989699 | 120.88x |

| 20 | nas_candidate_20 | CNN1D | 3538.67 | 0.987845 | 200.92x |

| 21 | nas_candidate_21 | MLP | 1185.55 | 0.985612 | 297.30x |

| 22 | nas_candidate_22 | CNN1D | 15.05 | 0.984715 | 12.29x |

| 23 | nas_candidate_23 | DSCNN | 260.73 | 0.984503 | 21.44x |

| 24 | nas_candidate_24 | DSCNN | 251.17 | 0.983988 | 43.70x |

| 25 | nas_candidate_25 | DSCNN | 448.05 | 0.983437 | 67.46x |

| 26 | nas_candidate_26 | DSCNN | 448.05 | 0.983437 | 67.46x |

| 27 | nas_candidate_27 | CNN1D | 52.34 | 0.982934 | 89.19x |

| 28 | nas_candidate_28 | CNN1D | 4553.52 | 0.982199 | 120.88x |

| 29 | nas_candidate_29 | CNN1D | 2976.17 | 0.982048 | 127.41x |

| 30 | nas_candidate_30 | CNN1D | 52.34 | 0.981874 | 134.93x |

| 31 | nas_candidate_31 | DSCNN | 908.98 | 0.980178 | 208.11x |

| 32 | nas_candidate_32 | DSCNN | 908.98 | 0.978112 | 297.30x |

| 33 | nas_candidate_33 | DSCNN | 273.83 | 0.974186 | 35.12x |

| 34 | nas_candidate_34 | MLP | 491.80 | 0.973600 | 60.44x |

| 35 | nas_candidate_35 | CNN1D | 52.34 | 0.973040 | 84.62x |

| 36 | nas_candidate_36 | DSCNN | 222.52 | 0.972394 | 14.37x |

| 37 | nas_candidate_37 | CNN1D | 36.47 | 0.972298 | 116.63x |

| 38 | nas_candidate_38 | DSCNN | 345.02 | 0.972088 | 27.60x |

| 39 | nas_candidate_39 | CNN1D | 16.58 | 0.972088 | 27.60x |

| 40 | nas_candidate_40 | CNN1D | 1872.27 | 0.971520 | 52.12x |

| 41 | nas_candidate_41 | DSCNN | 673.83 | 0.970516 | 95.43x |

| 42 | nas_candidate_42 | MLP | 419.14 | 0.970436 | 98.90x |

| 43 | nas_candidate_43 | CNN1D | 16.71 | 0.970403 | 198.39x |

| 44 | nas_candidate_44 | DSCNN | 466.02 | 0.970312 | 104.25x |

| 45 | nas_candidate_45 | DSCNN | 466.02 | 0.970312 | 104.25x |

| 46 | nas_candidate_46 | CNN1D | 583.20 | 0.970018 | 20.83x |

| 47 | nas_candidate_47 | DSCNN | 409.77 | 0.969832 | 124.96x |

| 48 | nas_candidate_48 | CNN1D | 4408.98 | 0.969569 | 136.32x |

| 49 | nas_candidate_49 | MLP | 1948.05 | 0.969295 | 246.25x |

| 50 | nas_candidate_50 | MLP | 669.92 | 0.967092 | 243.25x |


---

## Candidates Fitting in 64KB Arena

**Count: 14**

| Rank | Candidate | Family | Peak KB | Zero-Shot Score | Latency Factor |

|------|-----------|--------|---------|----------------|----------------|

| 4 | nas_candidate_04 | CNN1D | 20.02 | 0.999020 | 42.31x |

| 5 | nas_candidate_05 | CNN1D | 14.22 | 0.998957 | 45.02x |

| 6 | nas_candidate_06 | CNN1D | 25.00 | 0.997914 | 90.05x |

| 7 | nas_candidate_07 | CNN1D | 36.47 | 0.997298 | 116.63x |

| 9 | nas_candidate_09 | CNN1D | 15.05 | 0.996006 | 172.38x |

| 17 | nas_candidate_17 | CNN1D | 16.71 | 0.990871 | 70.32x |

| 18 | nas_candidate_18 | CNN1D | 21.38 | 0.990023 | 106.91x |

| 22 | nas_candidate_22 | CNN1D | 15.05 | 0.984715 | 12.29x |

| 27 | nas_candidate_27 | CNN1D | 52.34 | 0.982934 | 89.19x |

| 30 | nas_candidate_30 | CNN1D | 52.34 | 0.981874 | 134.93x |

| 35 | nas_candidate_35 | CNN1D | 52.34 | 0.973040 | 84.62x |

| 37 | nas_candidate_37 | CNN1D | 36.47 | 0.972298 | 116.63x |

| 39 | nas_candidate_39 | CNN1D | 16.58 | 0.972088 | 27.60x |

| 43 | nas_candidate_43 | CNN1D | 16.71 | 0.970403 | 198.39x |


---

## Candidates Needing Larger Arena (>64KB)

**Count: 36**

| Rank | Candidate | Family | Peak KB | Zero-Shot Score | Notes |

|------|-----------|--------|---------|----------------|-------|

| 8 | nas_candidate_08 | CNN1D | 4553.52 | 0.997199 | may need >64KB board test |

| 19 | nas_candidate_19 | CNN1D | 4553.52 | 0.989699 | may need >64KB board test |

| 28 | nas_candidate_28 | CNN1D | 4553.52 | 0.982199 | may need >64KB board test |

| 48 | nas_candidate_48 | CNN1D | 4408.98 | 0.969569 | may need >64KB board test |

| 20 | nas_candidate_20 | CNN1D | 3538.67 | 0.987845 | may need >64KB board test |

| 29 | nas_candidate_29 | CNN1D | 2976.17 | 0.982048 | may need >64KB board test |

| 49 | nas_candidate_49 | MLP | 1948.05 | 0.969295 | may need >64KB board test |

| 40 | nas_candidate_40 | CNN1D | 1872.27 | 0.971520 | may need >64KB board test |

| 21 | nas_candidate_21 | MLP | 1185.55 | 0.985612 | may need >64KB board test |

| 3 | nas_candidate_03 | CNN1D | 1150.39 | 0.999186 | may need >64KB board test |

| 31 | nas_candidate_31 | DSCNN | 908.98 | 0.980178 | may need >64KB board test |

| 32 | nas_candidate_32 | DSCNN | 908.98 | 0.978112 | may need >64KB board test |

| 41 | nas_candidate_41 | DSCNN | 673.83 | 0.970516 | may need >64KB board test |

| 11 | nas_candidate_11 | MLP | 669.92 | 0.993112 | may need >64KB board test |

| 50 | nas_candidate_50 | MLP | 669.92 | 0.967092 | may need >64KB board test |

| 15 | nas_candidate_15 | DSCNN | 588.86 | 0.991149 | may need >64KB board test |

| 10 | nas_candidate_10 | CNN1D | 583.20 | 0.995018 | may need >64KB board test |

| 46 | nas_candidate_46 | CNN1D | 583.20 | 0.970018 | may need >64KB board test |

| 1 | nas_candidate_01 | CNN1D | 570.86 | 0.999494 | may need >64KB board test |

| 34 | nas_candidate_34 | MLP | 491.80 | 0.973600 | may need >64KB board test |


---

## Pareto Front (Memory + Score)

**4 non-dominated candidates** by memory and zero-shot score.

| Rank | Candidate | Family | Peak KB | Zero-Shot Score | Memory Status |

|------|-----------|--------|---------|----------------|---------------|

| 1 | nas_candidate_01 | CNN1D | 570.86 | 0.999494 | >64KB |

| 2 | nas_candidate_02 | DSCNN | 370.11 | 0.999218 | >64KB |

| 4 | nas_candidate_04 | CNN1D | 20.02 | 0.999020 | 64KB OK |

| 5 | nas_candidate_05 | CNN1D | 14.22 | 0.998957 | 64KB OK |


---

## Pareto Front (Latency + Score)

**4 non-dominated candidates** by latency surrogate and zero-shot score.

| Rank | Candidate | Family | Latency Factor | Zero-Shot Score | Peak KB |

|------|-----------|--------|----------------|----------------|--------|

| 22 | nas_candidate_22 | CNN1D | 12.29x | 0.984715 | 15.05 |

| 12 | nas_candidate_12 | DSCNN | 15.29x | 0.992146 | 206.05 |

| 10 | nas_candidate_10 | CNN1D | 20.83x | 0.995018 | 583.20 |

| 1 | nas_candidate_01 | CNN1D | 21.85x | 0.999494 | 570.86 |


---

## Top-10 Candidates (Being Real-Shape Trained)

| Rank | Family | Peak KB | Score | Latency Factor | Memory Feasible |

|------|--------|---------|-------|----------------|----------------|

| 1 | CNN1D | 570.86 | 0.999494 | 21.85x | NO |

| 2 | DSCNN | 370.11 | 0.999218 | 33.73x | NO |

| 3 | CNN1D | 1150.39 | 0.999186 | 35.12x | NO |

| 4 | CNN1D | 20.02 | 0.999020 | 42.31x | YES |

| 5 | CNN1D | 14.22 | 0.998957 | 45.02x | YES |

| 6 | CNN1D | 25.00 | 0.997914 | 90.05x | YES |

| 7 | CNN1D | 36.47 | 0.997298 | 116.63x | YES |

| 8 | CNN1D | 4553.52 | 0.997199 | 120.88x | NO |

| 9 | CNN1D | 15.05 | 0.996006 | 172.38x | YES |

| 10 | CNN1D | 583.20 | 0.995018 | 20.83x | NO |


---

## Key Findings

- **14/50** candidates fit in 64KB activation arena

- **36/50** candidates require >64KB (not board-testable on 64KB arena)

- Top-10 candidates Ranks 4,5,6,7,9 fit in 64KB; Ranks 1,2,3,8,10 require larger arena

- Memory Pareto front: Ranks 1,2,4,5 (high score, varying memory)

- Latency Pareto front: Ranks 22,12,10,1 (fast candidates with good scores)

- CNN1D_SMALL_INT8 (38,615us) remains Pareto optimal on latency+accuracy
