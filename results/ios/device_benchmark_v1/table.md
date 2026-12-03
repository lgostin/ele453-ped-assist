| # | segment | units | model | load ms | first ms | pre | infer med (p95) | post | e2e med (p95) | rate / target Hz | skipped | thermal | MB max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | model3a_e7_960 [all] | all | model3a_e7_960 | 741.3 | 42.6 | 5.91 | 26.16 (32.44) | 0.01 | 97.07 (107.14) | 29.21 / 30.0 | 0 | nominal | 423.0 |
| 1 | model3a_e7_736x960 [all] | all | model3a_e7_736x960 | 714.7 | 20.4 | 7.22 | 18.32 (23.92) | 0.02 | 87.43 (93.32) | 29.79 / 30.0 | 0 | nominal | 391.0 |
| 2 | model3a_e7_736x960 [all] | all | model3a_e7_736x960 | 52.2 | 24.7 | 6.59 | 18.19 (25.08) | 0.02 | 87.49 (93.06) | 29.8 / 30.0 | 0 | nominal | 388.8 |
| 3 | model3a_e7_960 [all] | all | model3a_e7_960 | 55.5 | 34.4 | 5.83 | 25.23 (32.82) | 0.02 | 95.44 (101.88) | 29.74 / 30.0 | 0 | nominal | 429.0 |
| 4 | model3b_e3_epoch70 [all] | all | model3b_e3_epoch70 | 633.2 | 9.3 | 6.01 | 8.2 (10.27) | 0.02 | 76.57 (79.41) | 29.84 / 30.0 | 0 | nominal | 299.8 |
| 5 | model3b_e3_480x640 [all] | all | model3b_e3_480x640 | 646.6 | 9.7 | 5.9 | 8.83 (11.45) | 0.02 | 77.35 (80.81) | 29.82 / 30.0 | 0 | nominal | 326.1 |
| 6 | model3b_e3_480x640 [all] | all | model3b_e3_480x640 | 49.9 | 12.5 | 6.04 | 8.38 (10.38) | 0.02 | 77.3 (81.81) | 29.84 / 30.0 | 0 | nominal | 306.2 |
| 7 | model3b_e3_epoch70 [all] | all | model3b_e3_epoch70 | 51.6 | 10.4 | 6.44 | 7.84 (9.14) | 0.02 | 77.01 (79.91) | 29.84 / 30.0 | 0 | nominal | 292.3 |
| 8 | model3a_e7_960 [cpuAndNeuralEngine] | cpuAndNeuralEngine | model3a_e7_960 | 665.0 | 32.6 | 5.9 | 20.79 (26.6) | 0.02 | 89.91 (96.09) | 29.82 / 30.0 | 0 | nominal | 399.4 |
| 9 | model3a_e7_736x960 [cpuAndNeuralEngine] | cpuAndNeuralEngine | model3a_e7_736x960 | 729.9 | 17.3 | 5.72 | 18.28 (24.89) | 0.02 | 87.0 (93.56) | 29.8 / 30.0 | 0 | nominal | 360.8 |
| 10 | model3b_e3_epoch70 [cpuAndNeuralEngine] | cpuAndNeuralEngine | model3b_e3_epoch70 | 660.2 | 8.7 | 5.27 | 8.16 (10.26) | 0.02 | 76.7 (79.48) | 29.88 / 30.0 | 0 | nominal | 287.5 |
| 11 | model3b_e3_480x640 [cpuAndNeuralEngine] | cpuAndNeuralEngine | model3b_e3_480x640 | 648.3 | 9.1 | 5.39 | 8.18 (10.32) | 0.02 | 77.24 (80.95) | 29.83 / 30.0 | 0 | fair | 304.3 |
| 12 | model3a_e7_960 [cpuAndGPU] | cpuAndGPU | model3a_e7_960 | 103.8 | 59.8 | 3.66 | 17.52 (19.07) | 0.02 | 85.14 (87.25) | 29.83 / 30.0 | 0 | fair | 371.9 |
| 13 | model3a_e7_736x960 [cpuAndGPU] | cpuAndGPU | model3a_e7_736x960 | 119.6 | 50.5 | 6.53 | 48.04 (50.08) | 0.03 | 136.22 (150.98) | 17.79 / 30.0 | 110 | fair | 353.6 |
| 14 | model3b_e3_epoch70 [cpuAndGPU] | cpuAndGPU | model3b_e3_epoch70 | 106.5 | 54.7 | 6.38 | 30.53 (32.77) | 0.02 | 113.46 (133.69) | 24.94 / 30.0 | 19 | fair | 331.7 |
| 15 | model3b_e3_480x640 [cpuAndGPU] | cpuAndGPU | model3b_e3_480x640 | 108.0 | 35.8 | 4.68 | 15.05 (20.76) | 0.02 | 84.1 (91.13) | 29.84 / 30.0 | 0 | fair | 301.4 |
| 16 | model3a_e7_960 [cpuOnly] | cpuOnly | model3a_e7_960 | 90.5 | 36.9 | 2.92 | 23.22 (24.6) | 0.01 | 90.7 (92.22) | 29.83 / 30.0 | 0 | fair | 328.4 |
| 17 | model3a_e7_736x960 [cpuOnly] | cpuOnly | model3a_e7_736x960 | 71.1 | 26.2 | 3.01 | 23.25 (31.13) | 0.01 | 91.39 (115.41) | 29.11 / 30.0 | 6 | fair | 315.7 |
| 18 | model3b_e3_epoch70 [cpuOnly] | cpuOnly | model3b_e3_epoch70 | 78.8 | 21.7 | 2.74 | 11.37 (12.79) | 0.01 | 79.79 (81.66) | 29.88 / 30.0 | 0 | serious | 311.5 |
| 19 | model3b_e3_480x640 [cpuOnly] | cpuOnly | model3b_e3_480x640 | 73.9 | 12.5 | 3.4 | 9.36 (9.9) | 0.01 | 78.99 (79.66) | 29.81 / 30.0 | 0 | serious | 303.3 |
| 20 | model3a_e1_640 [all] | all | model3a_e1_640 | 814.7 | 7.0 | 5.83 | 8.35 (10.97) | 0.02 | 81.13 (84.38) | 29.81 / 30.0 | 0 | serious | 298.5 |
| 21 | model3a_e1_480x640 [all] | all | model3a_e1_480x640 | 694.8 | 8.3 | 5.64 | 8.71 (10.78) | 0.02 | 81.52 (84.14) | 29.86 / 30.0 | 0 | serious | 332.5 |
| 22 | model3b_e4_epoch30 [all] | all | model3b_e4_epoch30 | 793.2 | 6.0 | 5.7 | 7.96 (10.23) | 0.02 | 81.18 (84.31) | 29.85 / 30.0 | 0 | serious | 316.0 |
| 23 | model3b_e4_480x640 [all] | all | model3b_e4_480x640 | 723.2 | 12.0 | 6.22 | 9.47 (12.39) | 0.02 | 83.64 (86.92) | 29.85 / 30.0 | 0 | serious | 331.8 |
| 24 | model3a_e7_960 saturation | all | model3a_e7_960 | 60.9 | 42.7 | nan | nan (nan) | nan | nan (nan) | 0.0 / max | -505 | serious | 432.5 |
| 25 | model3a_e7_736x960 saturation | all | model3a_e7_736x960 | 48.9 | 23.4 | nan | nan (nan) | nan | nan (nan) | 0.0 / max | -723 | serious | 402.1 |
| 26 | model3b_e3_epoch70 saturation | all | model3b_e3_epoch70 | 51.9 | 11.0 | nan | nan (nan) | nan | nan (nan) | 0.0 / max | -1755 | serious | 328.2 |
| 27 | model3b_e3_480x640 saturation | all | model3b_e3_480x640 | 31.0 | 10.3 | nan | nan (nan) | nan | nan (nan) | 0.0 / max | -1024 | serious | 343.3 |
| 28 | model3a_e7_736x960 15 Hz + model3b_e3_480x640 5  | all | model3a_e7_736x960 | 46.6 | 24.4 | 6.7 | 22.05 (25.0) | 0.02 | 98.06 (102.08) | 14.99 / 15.0 | 0 | serious | 413.3 |
| 28 | model3a_e7_736x960 15 Hz + model3b_e3_480x640 5  | all | model3b_e3_480x640 | 25.6 | 8.2 | 2.7 | 6.57 (8.36) | 0.02 | 108.06 (112.1) | 5.0 / 5.0 | 0 | serious | 413.3 |
| 29 | model3a_e7_960 15 Hz + model3b_e3_epoch70 5 Hz | all | model3a_e7_960 | 57.5 | 30.8 | 7.13 | 28.78 (31.84) | 0.02 | 105.88 (109.2) | 14.98 / 15.0 | 0 | serious | 438.0 |
| 29 | model3a_e7_960 15 Hz + model3b_e3_epoch70 5 Hz | all | model3b_e3_epoch70 | 23.4 | 8.8 | 3.41 | 6.64 (8.03) | 0.02 | 116.19 (119.53) | 5.0 / 5.0 | 0 | serious | 438.0 |
| 30 | model3a_e7_736x960 15 Hz + model3b_e3_480x640 5  | all | model3a_e7_736x960 | 53.1 | 17.7 | 7.17 | 19.61 (24.23) | 0.02 | 96.84 (102.2) | 14.98 / 15.0 | 0 | serious | 424.2 |
| 30 | model3a_e7_736x960 15 Hz + model3b_e3_480x640 5  | all | model3b_e3_480x640 | 23.2 | 7.3 | 3.4 | 7.16 (8.82) | 0.02 | 104.65 (108.3) | 4.99 / 5.0 | 0 | serious | 424.2 |
| 31 | model3a_e7_736x960 15 Hz + model3b_e3_480x640 5  | all | model3a_e7_736x960 | 72.5 | 15.7 | 4.65 | 13.02 (19.11) | 0.01 | 88.86 (95.34) | 14.98 / 15.0 | 0 | fair | 469.1 |
| 31 | model3a_e7_736x960 15 Hz + model3b_e3_480x640 5  | all | model3b_e3_480x640 | 26.1 | 6.9 | 2.46 | 4.31 (5.99) | 0.01 | 94.38 (102.93) | 5.0 / 5.0 | 0 | fair | 469.1 |
| 32 | model3a_e7_736x960 15 Hz + model3b_e3_480x640 5  | all | model3a_e7_736x960 | 35.9 | 21.7 | 6.81 | 20.52 (24.38) | 0.02 | 100.12 (103.53) | 15.0 / 15.0 | 0 | fair | 431.3 |
| 32 | model3a_e7_736x960 15 Hz + model3b_e3_480x640 5  | all | model3b_e3_480x640 | 23.6 | 13.1 | 2.92 | 7.11 (9.07) | 0.02 | 109.14 (113.02) | 5.0 / 5.0 | 0 | fair | 431.3 |
