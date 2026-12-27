# WIDER-style geometry tables

Pilot diagnostic. Short 3000-update run. Not a WIDER reproduction. Higher rank is not better reasoning.

Primary matrix: concat fused flatten `[T, 1536]`, predicted chain only, T≥2.

## Concat fused, n=484

| Metric | mean | median |
| --- | --- | --- |
| `r_eff` | 1.862 | 1.801 |
| `D_dom` | 0.945 | 0.957 |
| `R` | 0.972 | 0.978 |
| consecutive cosine | 0.932 | 0.955 |

## Concat prefix rank

| prefix t | n | fused `r_eff` | fused `D_dom` |
| --- | --- | --- | --- |
| 2 | 484 | 1.534 | 0.959 |
| 3 | 289 | 1.864 | 0.951 |
| 4 | 149 | 2.097 | 0.945 |
| 5 | 66 | 2.268 | 0.939 |
| 6 | 24 | 2.358 | 0.938 |

## Vanilla baseline, labeled separately, n=487

| Metric | mean |
| --- | --- |
| `r_eff` | 1.797 |
| `D_dom` | 0.968 |
| consecutive cosine | 0.973 |

JSON summaries from the published snapshot sit next to this note. They contain no host paths.
