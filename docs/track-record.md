# Track record

Every live prediction pitwall-f1 made BEFORE the race (records in `predictions/`, timestamped by their git commit), graded after it.

Log losses are averaged over driver rows (lower is better). Targets: the best open-source model found reaches 0.075 (win) and 0.191 (podium). B0 = the grid-slot baseline made at the same moment, from the same data.

## Running averages

| Moment | Races | Win LL | B0 win LL | Podium LL | B0 podium LL | Winner hit rate | Podium overlap |
|---|---|---|---|---|---|---|---|
| pre | 2 | 0.1069 | 0.1024 | 0.2422 | 0.2854 | 50% | 50% |
| practice | 2 | 0.1041 | 0.1557 | 0.2470 | 0.3362 | 50% | 50% |
| quali | 2 | 0.1616 | 0.1616 | 0.2134 | 0.2134 | 0% | 50% |

Targets: win 0.075, podium 0.191. With few races these averages are very noisy: read them as a diary, not a verdict.

## Every prediction

| Race | Moment | Made (UTC) | Win LL | B0 | Podium LL | B0 | Favourite | Winner | P(win) of winner |
|---|---|---|---|---|---|---|---|---|---|
| 2026 R23 Abu Dhabi Grand Prix | pre | 2026-12-04T07:29 | 0.1005 | 0.0743 | 0.2134 | 0.2414 | VER | VER ✓ | 24.4% |
| 2026 R23 Abu Dhabi Grand Prix | practice | 2026-12-05T03:31 | 0.0995 | 0.1625 | 0.2116 | 0.3586 | VER | VER ✓ | 24.8% |
| 2026 R23 Abu Dhabi Grand Prix | quali | 2026-12-06T02:54 | 0.2047 | 0.2047 | 0.2712 | 0.2712 | HAD | VER | 3.6% |
| 2026 R22 Qatar Grand Prix | pre | 2026-11-25T01:40 | 0.1133 | 0.1305 | 0.2711 | 0.3293 | VER | ANT | 19.7% |
| 2026 R22 Qatar Grand Prix | practice | 2026-11-28T04:21 | 0.1087 | 0.1488 | 0.2824 | 0.3138 | VER | ANT | 21.6% |
| 2026 R22 Qatar Grand Prix | quali | 2026-11-29T02:47 | 0.1186 | 0.1186 | 0.1556 | 0.1556 | RUS | ANT | 19.8% |

## Calibration (win, all moments)

When we said about p, the favourite won about this often:

| Mean predicted | Observed | Rows |
|---|---|---|
| 0.029 | 0.024 | 124 |
| 0.248 | 0.500 | 6 |
| 0.485 | 0.000 | 2 |

## Surprises and data checks

A surprise is a result the engine gave under 1% (e.g. a rookie on the podium in a slow car). By chance alone about 1.1 are expected so far; observed: 0.

| Race | Moment | Kind | Driver | What happened |
|---|---|---|---|---|
| 2026 Abu Dhabi Grand Prix | quali | upset | VER | won with only 3.6% to win |

_Educational project, not betting advice. Not affiliated with Formula 1._
