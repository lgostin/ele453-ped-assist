# Models 1 / 2 replay summary (unannotated recordings: descriptive, not accuracy)

| | 20261130-151440 | 20261130-185958 |
|---|---|---|
| frames | 25460 | 17615 |
| duration_s | 848.4 | 588.6 |
| model1_runs | 2862 | 2118 |
| model1_errors | 0 | 0 |
| model2_runs | 1882 | 1756 |
| model2_errors | 0 | 0 |
| model1_ms_median | 26.0 | 27.0 |
| model2_ms_median | 12.0 | 11.0 |
| tracking_normal_ticks | 1.0 | 1.0 |
| walking_state_at_m2 | {'unknown': 85, 'walking': 1651, 'stationary': 84, 'assumed': 62} | {'unknown': 26, 'walking': 1603, 'stationary': 127} |
| stale_refreshes | 0 | 0 |
| mode_without_fresh_evidence | 0 | 0 |
| m2_runs_with_class_ge_0.40 | {'veh_unknown': 70, 'ped_stop': 57, 'veh_red': 48, 'aps_button': 100, 'ped_go': 1, 'ped_countdown': 35, 'veh_green': 10, 'ped_unknown': 4} | {'veh_red': 106, 'ped_go': 125, 'veh_green': 34, 'veh_unknown': 21, 'aps_button': 54, 'ped_stop': 179, 'ped_countdown': 6, 'ped_unknown': 4} |
| signal_states | {'none': 1550, 'unknown': 286, 'dont_walk': 46} | {'none': 1117, 'unknown': 496, 'walk': 18, 'dont_walk': 125} |
| unknown_reasons | {'': 183, 'no head towards the crossing': 41, "recent DON'T WALK not seen": 24, 'competing heads disagree': 38} | {'': 272, 'competing heads disagree': 144, 'no head towards the crossing': 60, "recent DON'T WALK not seen": 20} |
| walk_runs | 0 | 18 |
| walk_episodes_under_1s | 0 | 11 |
| dont_walk_episodes | 7 | 23 |
| dont_walk_runs | 46 | 125 |
| walk_confirmation_s | {'n': 0, 'median': None, 'max': None} | {'n': 18, 'median': 0.1, 'max': 3.9} |
| heads_tracked | 41 | 77 |
| head_runs_median | 15.0 | 16.0 |
| selected_head_switches | 29 | 78 |
| selected_head_switches_same_state | 0 | 14 |
| pan_rate_deg_s | {'median': 5.8, 'p95': 34.4, 'max': 117.3} | {'median': 8.5, 'p95': 39.4, 'max': 295.6} |
| fast_pans_with_a_head | 7 | 42 |
| fast_pans_head_kept | 7 | 42 |
| model1_present_fraction | 0.109 | 0.177 |
| model1_angle_known_fraction | 0.834 | 0.834 |
| model1_aligned | {'None': 111, 'True': 147, 'False': 55} | {'None': 93, 'False': 91, 'True': 190} |
| crossing_mode_episodes | 16 | 22 |
| crossing_mode_fraction | 0.19 | 0.306 |
| crossing_mode_episode_s | {'median': 4.5, 'max': 70.0} | {'median': 3.0, 'max': 38.0} |

## WALK episodes, 20261130-151440

| start s | end s | runs | head | head changes | go conf | bearing | crossing mode | walking | yaw range | other heads | ended by |
|---|---|---|---|---|---|---|---|---|---|---|---|

## WALK episodes, 20261130-185958

| start s | end s | runs | head | head changes | go conf | bearing | crossing mode | walking | yaw range | other heads | ended by |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 46.299 | 46.299 | 1 | 1 | 0 | 0.7 | 5.6 | True | walking | 0.0 | [] | unknown (state) |
| 50.332 | 50.332 | 1 | 1 | 0 | 0.7 | 0.4 | True | walking | 0.0 | [] | unknown (state) |
| 50.799 | 50.799 | 1 | 1 | 0 | 0.6 | -1.5 | True | walking | 0.0 | [] | unknown (state) |
| 65.432 | 65.432 | 1 | 8 | 0 | 0.4 | 9.7 | True | walking | 0.0 | [] | unknown (state) |
| 67.299 | 67.432 | 2 | 11 | 0 | 0.5 | 0.5 | True | walking | 0.2 | [] | unknown (state) |
| 67.965 | 67.965 | 1 | 11 | 0 | 0.6 | 2.0 | True | walking | 0.0 | [] | unknown (state) |
| 69.299 | 69.465 | 2 | 12 | 0 | 0.5 | 15.7 | True | walking | 2.1 | [] | unknown (state) |
| 326.698 | 327.098 | 4 | 43 | 0 | 0.5 | 10.5 | True | walking | 2.9 | [] | unknown (state) |
| 349.031 | 349.164 | 2 | 46 | 0 | 0.8 | -3.0 | True | walking | 3.6 | [] | unknown (state) |
| 349.431 | 349.564 | 2 | 46 | 0 | 0.8 | -7.8 | True | walking | 2.0 | [] | unknown (state) |
| 350.098 | 350.098 | 1 | 46 | 0 | 0.7 | -1.6 | True | walking | 0.0 | [] | unknown (state) |
