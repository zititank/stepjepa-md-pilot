Pilot diagnostic. Short 3000-update run, not a finished full training run.

| split | job | gold_steps | n | hits | EM |
| --- | --- | --- | --- | --- | --- |
| val | concat | 1-2 | 181 | 12 | 0.0663 |
| val | concat | 3-4 | 231 | 3 | 0.0130 |
| val | concat | 5-6 | 71 | 0 | 0.0000 |
| val | concat | 7+ | 11 | 0 | 0.0000 |
| val | vanilla | 1-2 | 181 | 5 | 0.0276 |
| val | vanilla | 3-4 | 231 | 4 | 0.0173 |
| val | vanilla | 5-6 | 71 | 2 | 0.0282 |
| val | vanilla | 7+ | 11 | 0 | 0.0000 |
| train-eval | concat | 1-2 | 69 | 11 | 0.1594 |
| train-eval | concat | 3-4 | 49 | 3 | 0.0612 |
| train-eval | concat | 5-6 | 10 | 0 | 0.0000 |
| train-eval | vanilla | 1-2 | 69 | 9 | 0.1304 |
| train-eval | vanilla | 3-4 | 49 | 2 | 0.0408 |
| train-eval | vanilla | 5-6 | 10 | 0 | 0.0000 |
