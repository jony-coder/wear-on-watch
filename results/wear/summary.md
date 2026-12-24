# Results (wear)

18 people, 6 people-disjoint folds, 30 epochs, one seed. Macro-F1 over 19 classes (18 activities + null), computed per person and then averaged. Changes are in F1 points with a paired-bootstrap 95% interval over people; `*` means the interval excludes 0 (not corrected for the number of comparisons).

Starting point: WatchNet float32, four watches: 62.9 per person, 65.0 pooled. DeepConvLSTM trained the same way: 67.9 per person, 70.5 pooled (WatchNet - DeepConvLSTM: -5.1 [-7.0, -3.2] *).

Watch: Bangle.js 1 (nRF52832, Cortex-M4F), 64 MHz, 512 kB flash, 64 kB RAM (shared with the firmware). Milliseconds assume one instruction per clock cycle, so real times are longer.

## 1. How much sensing is needed?

| Model (int8)     | Macro-F1   | Worst person   | Flash kB   | RAM kB   | M instr.   | ms at 64 MHz (at least)   | Raw data B/s   | Change vs all4_50hz   |
|:-----------------|:-----------|:---------------|:-----------|:---------|:-----------|:--------------------------|:---------------|:----------------------|
| all4_50hz        | 62.8       | 6.5            | 57.5       | 5.9      | 3.96       | 62                        | 1200           | -                     |
| all4_25hz        | 64.3       | 15.1           | 57.5       | 3.2      | 1.98       | 31                        | 600            | +1.5 [+0.4, +2.7] *   |
| all4_10hz        | 64.2       | 12.2           | 57.5       | 1.5      | 0.69       | 11                        | 240            | +1.4 [+0.3, +2.5] *   |
| wrist+ankle_50hz | 61.3       | 42.4           | 56.4       | 4.7      | 3.76       | 59                        | 600            | -1.5 [-6.1, +5.9]     |
| wrist+ankle_25hz | 61.5       | 44.3           | 56.5       | 2.6      | 1.88       | 29                        | 300            | -1.4 [-5.8, +6.0]     |
| wrist+ankle_10hz | 61.6       | 43.7           | 56.5       | 1.3      | 0.66       | 10                        | 120            | -1.2 [-5.7, +6.1]     |
| wrist_50hz       | 50.9       | 31.9           | 55.9       | 4.1      | 3.65       | 57                        | 300            | -11.9 [-17.6, -3.6] * |
| wrist_25hz       | 51.1       | 31.8           | 56.0       | 2.3      | 1.83       | 29                        | 150            | -11.7 [-17.1, -3.6] * |
| wrist_10hz       | 48.5       | 27.1           | 55.9       | 1.1      | 0.64       | 10                        | 60             | -14.3 [-19.7, -6.2] * |

## 2. How small can the model be?

| Model (int8)       | Macro-F1   | Worst person   | Flash kB   | RAM kB   | M instr.   | ms at 64 MHz (at least)   | Change vs full size    |
|:-------------------|:-----------|:---------------|:-----------|:---------|:-----------|:--------------------------|:-----------------------|
| all4_50hz          | 62.8       | 6.5            | 57.5       | 5.9      | 3.96       | 62                        | -                      |
| all4_50hz_prune50  | 57.4       | 7.8            | 17.6       | 4.2      | 1.16       | 18                        | -5.4 [-7.0, -3.7] *    |
| all4_50hz_prune75  | 49.3       | 11.1           | 7.3        | 3.5      | 0.38       | 6                         | -13.5 [-15.8, -10.6] * |
| wrist_50hz         | 50.9       | 31.9           | 55.9       | 4.1      | 3.65       | 57                        | -                      |
| wrist_50hz_prune50 | 45.6       | 28.2           | 16.7       | 2.4      | 1.00       | 16                        | -5.2 [-6.1, -4.5] *    |
| wrist_50hz_prune75 | 36.2       | 18.6           | 6.8        | 1.6      | 0.30       | 5                         | -14.7 [-16.1, -13.2] * |

![](compression.png)

## 3. Control: is pruning better than just training a small model?

| Size                               | Pruned   | Trained small   | Pruned - small       |
|:-----------------------------------|:---------|:----------------|:---------------------|
| all4_50hz, 50% of filters removed  | 57.4     | 62.4            | -5.0 [-6.7, -3.3] *  |
| all4_50hz, 75% of filters removed  | 49.3     | 58.8            | -9.4 [-11.5, -7.4] * |
| wrist_50hz, 50% of filters removed | 45.6     | 47.7            | -2.1 [-3.2, -1.0] *  |
| wrist_50hz, 75% of filters removed | 36.2     | 43.0            | -6.8 [-8.3, -5.5] *  |

## 4. Does int8 cost accuracy?

| Model              | float32   | int8   | int8 - float32      |
|:-------------------|:----------|:-------|:--------------------|
| all4_10hz          | 64.3      | 64.2   | -0.1 [-0.2, -0.0] * |
| all4_25hz          | 64.4      | 64.3   | -0.1 [-0.2, +0.0]   |
| all4_50hz          | 62.9      | 62.8   | -0.1 [-0.2, +0.0]   |
| all4_50hz_prune50  | 57.3      | 57.4   | +0.0 [-0.1, +0.2]   |
| all4_50hz_prune75  | 49.5      | 49.3   | -0.1 [-0.2, -0.0] * |
| all4_50hz_small50  | 62.4      | 62.4   | -0.0 [-0.2, +0.1]   |
| all4_50hz_small75  | 58.8      | 58.8   | -0.1 [-0.3, +0.1]   |
| wrist+ankle_10hz   | 61.6      | 61.6   | -0.0 [-0.1, +0.1]   |
| wrist+ankle_25hz   | 61.6      | 61.5   | -0.1 [-0.2, +0.0]   |
| wrist+ankle_50hz   | 61.4      | 61.3   | -0.1 [-0.2, +0.1]   |
| wrist_10hz         | 48.6      | 48.5   | -0.1 [-0.3, +0.0]   |
| wrist_25hz         | 51.2      | 51.1   | -0.1 [-0.3, +0.1]   |
| wrist_50hz         | 51.2      | 50.9   | -0.3 [-0.6, -0.1] * |
| wrist_50hz_prune50 | 45.7      | 45.6   | -0.1 [-0.3, +0.1]   |
| wrist_50hz_prune75 | 36.3      | 36.2   | -0.1 [-0.3, +0.0]   |
| wrist_50hz_small50 | 47.7      | 47.7   | +0.0 [-0.2, +0.2]   |
| wrist_50hz_small75 | 42.9      | 43.0   | +0.1 [-0.1, +0.2]   |

## 5. Which activities pay for it?

| Activity                     |   all4_50hz |   wrist_50hz |   wrist_10hz |   wrist_50hz_prune75 |   wrist - all4 |   pruned - full (wrist) |
|:-----------------------------|------------:|-------------:|-------------:|---------------------:|---------------:|------------------------:|
| stretching (shoulders)       |        64.0 |         23.1 |         21.9 |                 16.5 |          -40.9 |                    -6.6 |
| stretching (hamstrings)      |        65.1 |         32.9 |         32.7 |                 29.4 |          -32.2 |                    -3.5 |
| stretching (lunging)         |        69.0 |         37.5 |         37.0 |                 28.3 |          -31.5 |                    -9.2 |
| stretching (lumbar rotation) |        76.3 |         53.2 |         50.5 |                 45.5 |          -23.0 |                    -7.8 |
| stretching (triceps)         |        78.9 |         56.2 |         56.0 |                 53.9 |          -22.7 |                    -2.3 |
| null                         |        66.8 |         46.6 |         41.7 |                  8.2 |          -20.2 |                   -38.4 |
| sit-ups (complex)            |        61.8 |         43.7 |         41.0 |                 24.8 |          -18.1 |                   -18.9 |
| sit-ups                      |        59.4 |         42.2 |         45.2 |                 42.9 |          -17.2 |                     0.7 |
| jogging (sidesteps)          |        85.2 |         69.2 |         67.4 |                 47.1 |          -16.0 |                   -22.1 |
| push-ups (complex)           |        54.5 |         42.7 |         39.8 |                 16.5 |          -11.9 |                   -26.2 |
| jogging (rotating arms)      |        75.0 |         68.5 |         62.4 |                 40.9 |           -6.5 |                   -27.6 |
| lunges                       |        46.9 |         40.7 |         39.5 |                 24.0 |           -6.2 |                   -16.7 |
| push-ups                     |        49.0 |         43.7 |         44.5 |                 28.5 |           -5.3 |                   -15.2 |
| bench-dips                   |        55.3 |         50.9 |         46.3 |                 37.6 |           -4.4 |                   -13.3 |
| lunges (complex)             |        56.3 |         52.4 |         49.4 |                 34.7 |           -3.9 |                   -17.7 |
| jogging (butt-kicks)         |        75.3 |         74.0 |         70.5 |                 63.8 |           -1.3 |                   -10.2 |
| burpees                      |        47.8 |         46.8 |         41.1 |                 20.3 |           -1.0 |                   -26.5 |
| jogging                      |        83.7 |         83.8 |         77.4 |                 76.9 |            0.1 |                    -6.9 |
| jogging (skipping)           |        64.4 |         67.7 |         63.3 |                 54.8 |            3.3 |                   -12.9 |

![](activities.png)
