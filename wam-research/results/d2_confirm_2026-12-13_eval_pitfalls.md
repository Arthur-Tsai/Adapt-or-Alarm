# Evaluation pitfalls (D2, exploratory)

## holdout_mixed_s1

320 episodes, 150 failures, tasks = move_stapler_pad, open_microwave, place_dual_shoes, stamp_seal

| score | pooled_all | same_all | pooled_w11 | same_w11 | same_fixed |
|---|---|---|---|---|---|
| max_t1 | 0.682 [0.623, 0.742] | 0.720 [0.667, 0.774] | **0.605 [0.544, 0.666]** | 0.637 [0.579, 0.698] | **0.583 [0.520, 0.647]** |
| mean_t1 | 0.593 [0.522, 0.660] | 0.603 [0.551, 0.656] | 0.628 [0.568, 0.689] | 0.652 [0.593, 0.713] | 0.634 [0.572, 0.698] |
| max_last | 0.696 [0.637, 0.753] | 0.735 [0.681, 0.789] | 0.621 [0.561, 0.682] | 0.653 [0.594, 0.712] | 0.601 [0.540, 0.664] |
| max_novelty | 0.472 [0.413, 0.533] | 0.559 [0.493, 0.624] | 0.472 [0.413, 0.533] | 0.559 [0.493, 0.624] | 0.557 [0.489, 0.623] |
| max_t1_minus_nov | 0.973 [0.954, 0.989] | 0.963 [0.937, 0.987] | 0.774 [0.720, 0.824] | 0.713 [0.662, 0.766] | 0.497 [0.432, 0.565] |
| null_task_prior | 0.588 [0.528, 0.647] | 0.500 [0.500, 0.500] | 0.588 [0.528, 0.647] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| null_length | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.703 [0.666, 0.740] | 0.737 [0.714, 0.759] | 0.500 [0.500, 0.500] |
| null_noise_max | 0.753 [0.712, 0.809] | 0.780 [0.735, 0.838] | 0.546 [0.491, 0.604] | 0.554 [0.493, 0.613] | 0.501 [0.435, 0.566] |
| null_noise_mean | 0.498 [0.437, 0.563] | 0.498 [0.433, 0.561] | 0.497 [0.440, 0.557] | 0.497 [0.438, 0.562] | 0.498 [0.430, 0.562] |

pairs: pooled_all 25500, same_all 6214, pooled_w11 25500, same_w11 6214, same_fixed 6045; pairs comparing different tasks: 75.6% of pooled
bold = registered cells (G0 / G0-Mixed primary and same-task still-running); all other cells are exploratory

| task | W_g | failures | successes | residuals per failure (median, min-max) | residuals per success (median, min-max) | successes with >= 11 residuals | successes with >= W_g |
|---|---|---|---|---|---|---|---|
| move_stapler_pad | 7 | 45 | 35 | 23, 23-23 | 7, 6-22 | 5/35 | 32/35 |
| open_microwave | 10 | 29 | 51 | 92, 92-92 | 12, 10-16 | 48/51 | 51/51 |
| place_dual_shoes | 11 | 34 | 46 | 36, 36-36 | 12, 10-16 | 45/46 | 45/46 |
| stamp_seal | 6 | 42 | 38 | 23, 23-23 | 6, 6-20 | 3/38 | 38/38 |

| k | failures with r_k | successes with r_k | same-task pairs | AUROC of r_k | AUROC of novelty_k |
|---|---|---|---|---|---|
| 0 | 150 | 170 | 6214 | 0.527 | 0.517 |
| 1 | 150 | 170 | 6214 | 0.509 | 0.546 |
| 2 | 150 | 170 | 6214 | 0.532 | 0.539 |
| 3 | 150 | 170 | 6214 | 0.521 | 0.468 |
| 4 | 150 | 170 | 6214 | 0.506 | 0.444 |
| 5 | 150 | 170 | 6214 | 0.583 | 0.485 |
| 6 | 150 | 145 | 5155 | 0.612 | 0.504 |
| 7 | 150 | 115 | 3841 | 0.592 | 0.524 |
| 8 | 150 | 107 | 3484 | 0.647 | 0.494 |
| 9 | 150 | 105 | 3394 | 0.644 | 0.565 |
| 10 | 150 | 101 | 3273 | 0.687 | 0.547 |
| 11 | 150 | 72 | 2326 | 0.709 | 0.413 |
| 12 | 150 | 42 | 1376 | 0.660 | 0.360 |
| 13 | 150 | 20 | 682 | 0.648 | 0.452 |
| 14 | 150 | 9 | 353 | 0.547 | 0.601 |
| 15 | 150 | 9 | 353 | 0.530 | 0.448 |
| 16 | 150 | 6 | 261 | 0.471 | 0.345 |
| 17 | 150 | 6 | 261 | 0.360 | 0.379 |
| 18 | 150 | 6 | 261 | 0.651 | 0.291 |
| 19 | 150 | 3 | 132 | 0.705 | 0.439 |
| 20 | 150 | 1 | 45 | 0.889 | 0.511 |
| 21 | 150 | 1 | 45 | 1.000 | 0.178 |
| 22 | 150 | 0 | 0 | - | - |
| 23 | 63 | 0 | 0 | - | - |

| task | k | failures with r_k | successes with r_k | mean r_k, failures | mean r_k, successes | AUROC of r_k |
|---|---|---|---|---|---|---|
| move_stapler_pad | 0 | 45 | 35 | 0.2493 | 0.2502 | 0.497 |
| move_stapler_pad | 1 | 45 | 35 | 0.2530 | 0.2555 | 0.470 |
| move_stapler_pad | 2 | 45 | 35 | 0.2482 | 0.2480 | 0.495 |
| move_stapler_pad | 3 | 45 | 35 | 0.2540 | 0.2509 | 0.554 |
| move_stapler_pad | 4 | 45 | 35 | 0.2938 | 0.2824 | 0.601 |
| move_stapler_pad | 5 | 45 | 35 | 0.2837 | 0.2845 | 0.483 |
| move_stapler_pad | 6 | 45 | 32 | 0.2753 | 0.2689 | 0.547 |
| move_stapler_pad | 7 (outside W_g) | 45 | 14 | 0.2693 | 0.2647 | 0.538 |
| move_stapler_pad | 8 (outside W_g) | 45 | 7 | 0.2611 | 0.2671 | 0.448 |
| open_microwave | 0 | 29 | 51 | 0.2814 | 0.2779 | 0.540 |
| open_microwave | 1 | 29 | 51 | 0.2767 | 0.2784 | 0.461 |
| open_microwave | 2 | 29 | 51 | 0.2669 | 0.2725 | 0.432 |
| open_microwave | 3 | 29 | 51 | 0.2574 | 0.2648 | 0.409 |
| open_microwave | 4 | 29 | 51 | 0.2537 | 0.2661 | 0.301 |
| open_microwave | 5 | 29 | 51 | 0.2720 | 0.2587 | 0.636 |
| open_microwave | 6 | 29 | 51 | 0.2731 | 0.2516 | 0.748 |
| open_microwave | 7 | 29 | 51 | 0.2688 | 0.2523 | 0.744 |
| open_microwave | 8 | 29 | 51 | 0.2762 | 0.2546 | 0.806 |
| open_microwave | 9 | 29 | 51 | 0.2711 | 0.2582 | 0.665 |
| open_microwave | 10 (outside W_g) | 29 | 48 | 0.2835 | 0.2648 | 0.782 |
| open_microwave | 11 (outside W_g) | 29 | 38 | 0.2925 | 0.2671 | 0.892 |
| place_dual_shoes | 0 | 34 | 46 | 0.2257 | 0.2226 | 0.552 |
| place_dual_shoes | 1 | 34 | 46 | 0.2295 | 0.2255 | 0.622 |
| place_dual_shoes | 2 | 34 | 46 | 0.2304 | 0.2278 | 0.558 |
| place_dual_shoes | 3 | 34 | 46 | 0.2471 | 0.2414 | 0.623 |
| place_dual_shoes | 4 | 34 | 46 | 0.3026 | 0.3172 | 0.457 |
| place_dual_shoes | 5 | 34 | 46 | 0.3199 | 0.3104 | 0.501 |
| place_dual_shoes | 6 | 34 | 46 | 0.2721 | 0.2673 | 0.549 |
| place_dual_shoes | 7 | 34 | 46 | 0.2655 | 0.2666 | 0.500 |
| place_dual_shoes | 8 | 34 | 46 | 0.2978 | 0.2944 | 0.543 |
| place_dual_shoes | 9 | 34 | 46 | 0.3042 | 0.2776 | 0.655 |
| place_dual_shoes | 10 | 34 | 45 | 0.2795 | 0.2624 | 0.627 |
| place_dual_shoes | 11 (outside W_g) | 34 | 27 | 0.2585 | 0.2548 | 0.564 |
| place_dual_shoes | 12 (outside W_g) | 34 | 11 | 0.2501 | 0.2438 | 0.559 |
| stamp_seal | 0 | 42 | 38 | 0.2791 | 0.2788 | 0.519 |
| stamp_seal | 1 | 42 | 38 | 0.2716 | 0.2733 | 0.482 |
| stamp_seal | 2 | 42 | 38 | 0.2514 | 0.2460 | 0.636 |
| stamp_seal | 3 | 42 | 38 | 0.2701 | 0.2696 | 0.494 |
| stamp_seal | 4 | 42 | 38 | 0.2974 | 0.2815 | 0.651 |
| stamp_seal | 5 | 42 | 38 | 0.2872 | 0.2628 | 0.715 |
| stamp_seal | 6 (outside W_g) | 42 | 16 | 0.2628 | 0.2540 | 0.601 |
| stamp_seal | 7 (outside W_g) | 42 | 4 | 0.2655 | 0.2759 | 0.321 |

| task | W_g | chunk of the window maximum: failures (counts for k = 0, 1, ...) | successes (counts) |
|---|---|---|---|
| move_stapler_pad | 7 | 1 2 1 3 18 13 7 | 1 1 1 0 10 12 7 |
| open_microwave | 10 | 8 2 2 0 0 5 2 3 4 3 | 15 10 7 6 7 4 0 1 0 1 |
| place_dual_shoes | 11 | 0 0 0 0 8 13 0 1 5 5 2 | 0 0 0 0 19 12 1 1 8 4 0 |
| stamp_seal | 6 | 12 3 0 6 15 6 | 9 9 0 6 12 2 |

post hoc (defined after the per-chunk tables of the registered Mixed data were seen); same-task, fixed W_g:

| score | move_stapler_pad | open_microwave | place_dual_shoes | stamp_seal | all tasks (same-task pairs) |
|---|---|---|---|---|---|
| max_t1 (reference) | 0.537 | 0.621 | 0.522 | 0.647 | 0.583 [0.520, 0.647] |
| mean_t1 (reference) | 0.546 | 0.719 | 0.627 | 0.643 | 0.634 [0.572, 0.698] |
| max_z | 0.527 | 0.734 | 0.485 | 0.642 | 0.597 [0.535, 0.658] |
| mean_z | 0.547 | 0.756 | 0.625 | 0.654 | 0.646 [0.583, 0.706] |
| late_mean | 0.560 | 0.830 | 0.631 | 0.677 | 0.675 [0.618, 0.734] |
| late_minus_early | 0.594 | 0.799 | 0.601 | 0.627 | 0.654 [0.593, 0.713] |

