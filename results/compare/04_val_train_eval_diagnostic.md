Pilot diagnostic. Short 3000-update run, not a finished full training run.

| job | split | n | hits | EM | format_valid | stop_reason | halt_hist | mean_halt | elapsed_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| concat | val | 494 | 15 | 0.0304 | 1.000 | {"learned_halt":494} | 1:10, 2:195, 3:140, 4:83, 5:42, 6:15, 7:5, 8:4 | 3.075 | 63.38 |
| vanilla | val | 494 | 11 | 0.0223 | 1.000 | {"learned_halt":494} | 1:7, 2:130, 3:141, 4:87, 5:61, 6:25, 7:8, 8:13, 9:8, 10:7, 11:6, 12:1 | 3.791 | 80.21 |
| concat | train-eval | 128 | 14 | 0.1094 | 1.000 | {"learned_halt":128} | 1:14, 2:60, 3:37, 4:11, 5:5, 6:1 | 2.500 | 14.66 |
| vanilla | train-eval | 128 | 11 | 0.0859 | 1.000 | {"learned_halt":128} | 1:12, 2:49, 3:42, 4:14, 5:7, 7:2, 8:1, 13:1 | 2.828 | 17.39 |
