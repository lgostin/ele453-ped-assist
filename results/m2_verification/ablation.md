# Model 2 verification ablation (development recordings; descriptive)

## 20261130-151440

| | E0 | E1 | E2 | E3 | E4 |
|---|---|---|---|---|---|
| walk_runs | 0 | 0 | 0 | 0 | 0 |
| walk_episodes | 0 | 0 | 0 | 0 | 0 |
| dont_walk_runs | 46 | 38 | 46 | 46 | 38 |
| dont_walk_episodes | 7 | 6 | 7 | 7 | 6 |
| unknown_runs | 286 | 278 | 286 | 288 | 280 |
| gate_blocked_runs | 0 | 0 | 0 | 0 | 0 |
| signal_activations | 0 | 0 | 0 | 0 | 0 |
| crossing_mode_on_runs | 1203 | 1203 | 1203 | 1171 | 1171 |
| verify_ms_median | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| verify_ms_p95 | 0.29 | 0.31 | 0.29 | 0.31 | 0.33 |
| model2_ms_median | 12.0 | 12.0 | 11.0 | 12.0 | 12.0 |

Detections >= 0.40 in E0 and the checks that reject them:

| | n |
|---|---|
| ped_go/colour_rejects | 0 |
| ped_go/either_rejects | 0 |
| ped_go/geometry_rejects | 0 |
| ped_go/total | 1 |
| ped_stop/colour_rejects | 0 |
| ped_stop/either_rejects | 2 |
| ped_stop/geometry_rejects | 2 |
| ped_stop/total | 60 |

## 20261130-185958

| | E0 | E1 | E2 | E3 | E4 |
|---|---|---|---|---|---|
| walk_runs | 18 | 9 | 9 | 4 | 0 |
| walk_episodes | 11 | 7 | 4 | 1 | 0 |
| dont_walk_runs | 125 | 125 | 181 | 116 | 175 |
| dont_walk_episodes | 23 | 23 | 30 | 21 | 28 |
| unknown_runs | 496 | 413 | 368 | 435 | 275 |
| gate_blocked_runs | 0 | 0 | 0 | 8 | 0 |
| signal_activations | 3 | 2 | 1 | 0 | 0 |
| crossing_mode_on_runs | 1360 | 1365 | 1299 | 1253 | 1253 |
| verify_ms_median | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| verify_ms_p95 | 0.42 | 0.63 | 0.62 | 0.62 | 0.61 |
| model2_ms_median | 9.0 | 12.0 | 12.0 | 12.0 | 12.0 |
| false_walks_remaining | [46.299, 50.332, 50.799, 65.432, 67.299, 67.965, 69.299, 326.698, 349.031, 349.431, 350.098] | [46.299, 50.332, 50.799, 65.432, 67.299, 67.965, 69.299] | [326.698, 349.031, 349.431, 350.098] | [326.698] | [] |
| corrected_105_walk | False | False | False | False | False |
| false_activations_remaining | [46.3, 50.33, 349.03] | [46.3, 50.33] | [349.03] | [] | [] |

Detections >= 0.40 in E0 and the checks that reject them:

| | n |
|---|---|
| ped_go/colour_rejects | 95 |
| ped_go/either_rejects | 114 |
| ped_go/geometry_rejects | 19 |
| ped_go/total | 126 |
| ped_stop/colour_rejects | 0 |
| ped_stop/either_rejects | 4 |
| ped_stop/geometry_rejects | 4 |
| ped_stop/total | 182 |

| episode | go boxes (conf, w, h, aspect, green/blue share, white share, lit px) | geometry | colour |
|---|---|---|---|
| 46.30 | 0.713, 0.0425, 0.0379, 1.189, 1.0, 0.0, 602 | ok | reject |
| 50.33 | 0.74, 0.0427, 0.0416, 1.297, 1.0, 0.0, 586 | ok | reject |
| 50.80 | 0.63, 0.0425, 0.039, 1.225, 1.0, 0.0, 588 | ok | reject |
| 65.43 | 0.427, 0.0528, 0.0428, 1.081, 1.0, 0.0, 896 | ok | reject |
| 67.30 | 0.522, 0.0445, 0.0505, 1.514, 1.0, 0.0, 1128 | ok | reject |
| 67.97 | 0.606, 0.0491, 0.05, 1.358, 1.0, 0.0, 1025 | ok | reject |
| 69.30 | 0.514, 0.046, 0.0495, 1.433, 0.999, 0.001, 1906 | ok | reject |
| 326.70 | 0.5, 0.9973, 0.3066, 0.41, 0.0, 1.0, 12620 | geometry: too large | ok |
| 349.03 | 0.841, 0.9155, 0.1329, 0.194, 0.0, 0.764, 38468 | geometry: too large | ok |
| 349.43 | 0.777, 0.6552, 0.1256, 0.256, 0.0, 0.888, 15643 | geometry: too large | ok |
| 350.10 | 0.674, 0.6693, 0.1213, 0.242, 0.0, 0.663, 10401 | geometry: too large | ok |
| 105.20 | 0.742, 0.0161, 0.0251, 2.079, 1.0, 0.0, 240 | ok | reject |
