# pitwall backtest

Seasons tested: **2024, 2025**. Walk-forward: every race is predicted by models trained only on earlier races, retrained every 2 races. Generated 2026-12-01 (git ce8a50b).

- LL = binary log loss averaged over driver rows (comparable to the 0.075 / 0.191 targets). Winner LL = mean of -log P_win of the actual winner. Lower is better for LL, Brier, RPS and ECE; higher for Spearman, Winner hit and Podium overlap.
- Baseline: **B0 grid slot**. At the 'quali' moment it is the grid baseline.

## Moment: pre

| Model | Win LL | Podium LL | Points LL | DNF LL | Winner LL | Win Brier | RPS | Spearman | Winner hit | Podium overlap | Win ECE | Races |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 grid slot (baseline) | 0.1472 | 0.2783 | 0.5453 | 0.3290 | 2.0046 | 0.0433 | 0.1336 | 0.5674 | 0.2708 | 0.5417 | 0.0162 | 48 |
| B1 logistic | 0.1437 | 0.2776 | 0.5120 | 0.3309 | 1.9740 | 0.0407 | 0.1277 | 0.6074 | 0.2917 | 0.6250 | 0.0182 | 48 |
| B2 LightGBM | 0.1545 | 0.3070 | 0.5146 | 0.3342 | 2.1715 | 0.0423 | 0.1310 | 0.5944 | 0.2292 | 0.4792 | 0.0056 | 48 |
| M1 strength | 0.1437 | 0.2783 | 0.5017 | 0.3305 | 1.9742 | 0.0406 | 0.1258 | 0.6189 | 0.3542 | 0.5972 | 0.0223 | 48 |
| M1-pure strength | 0.1673 | 0.3343 | 0.5621 | 0.3309 | 2.4069 | 0.0439 | 0.1403 | 0.5793 | 0.2708 | 0.5417 | 0.0212 | 48 |
| M3 simulator | 0.1681 | 0.3385 | 0.5738 | 0.3439 | 2.4227 | 0.0440 | 0.1440 | 0.5384 | 0.2708 | 0.5417 | 0.0184 | 48 |
| M2-full | 0.1477 | 0.3029 | 0.5872 | 0.5962 | 2.0505 | 0.0409 | 0.1405 | 0.6135 | 0.3542 | 0.5347 | 0.0172 | 48 |
| Target: best open model | 0.0750 | 0.1910 | — | — | — | — | — | — | — | — | — | — |

Difference vs baseline (model minus baseline; negative = better), mean per race with a 95% paired-bootstrap interval:

| Model | Win LL | Podium LL |
|---|---|---|
| B1 logistic | -0.0034 [-0.0137, +0.0065] (no clear difference) | -0.0006 [-0.0110, +0.0094] (no clear difference) |
| B2 LightGBM | +0.0073 [-0.0062, +0.0203] (no clear difference) | +0.0287 [+0.0127, +0.0447] (worse) |
| M1 strength | -0.0034 [-0.0153, +0.0080] (no clear difference) | +0.0000 [-0.0124, +0.0121] (no clear difference) |
| M1-pure strength | +0.0201 [+0.0036, +0.0376] (worse) | +0.0559 [+0.0328, +0.0805] (worse) |
| M3 simulator | +0.0209 [+0.0049, +0.0379] (worse) | +0.0602 [+0.0365, +0.0843] (worse) |
| M2-full | +0.0005 [-0.0120, +0.0128] (no clear difference) | +0.0246 [+0.0066, +0.0415] (worse) |

- B0 grid slot: win LL 0.1472 does NOT beat the 0.075 target; podium LL 0.2783 does NOT beat the 0.191 target.
- B1 logistic: win LL 0.1437 does NOT beat the 0.075 target; podium LL 0.2776 does NOT beat the 0.191 target.
- B2 LightGBM: win LL 0.1545 does NOT beat the 0.075 target; podium LL 0.3070 does NOT beat the 0.191 target.
- M1 strength: win LL 0.1437 does NOT beat the 0.075 target; podium LL 0.2783 does NOT beat the 0.191 target.
- M1-pure strength: win LL 0.1673 does NOT beat the 0.075 target; podium LL 0.3343 does NOT beat the 0.191 target.
- M3 simulator: win LL 0.1681 does NOT beat the 0.075 target; podium LL 0.3385 does NOT beat the 0.191 target.
- M2-full: win LL 0.1477 does NOT beat the 0.075 target; podium LL 0.3029 does NOT beat the 0.191 target.

## Moment: practice

| Model | Win LL | Podium LL | Points LL | DNF LL | Winner LL | Win Brier | RPS | Spearman | Winner hit | Podium overlap | Win ECE | Races |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 grid slot (baseline) | 0.2043 | 0.4300 | 0.6933 | 0.3263 | 3.0871 | 0.0491 | 0.1745 | 0.2193 | 0.1250 | 0.2500 | 0.0218 | 48 |
| B1 logistic | 0.1437 | 0.2781 | 0.5160 | 0.3351 | 1.9735 | 0.0407 | 0.1286 | 0.5969 | 0.3333 | 0.5972 | 0.0155 | 48 |
| B2 LightGBM | 0.1548 | 0.3065 | 0.5140 | 0.3323 | 2.1746 | 0.0424 | 0.1309 | 0.5993 | 0.1458 | 0.4722 | 0.0062 | 48 |
| M1 strength | 0.1437 | 0.2785 | 0.5053 | 0.3351 | 1.9739 | 0.0406 | 0.1265 | 0.6157 | 0.3750 | 0.5833 | 0.0205 | 48 |
| M1-pure strength | 0.1675 | 0.3344 | 0.5630 | 0.3351 | 2.4103 | 0.0439 | 0.1407 | 0.5770 | 0.2917 | 0.5417 | 0.0194 | 48 |
| M3 simulator | 0.1681 | 0.3365 | 0.5704 | 0.3439 | 2.4221 | 0.0440 | 0.1431 | 0.5466 | 0.2708 | 0.5417 | 0.0180 | 48 |
| M2-full | 0.1515 | 0.3118 | 0.5905 | 0.5788 | 2.1177 | 0.0416 | 0.1424 | 0.5896 | 0.2917 | 0.5556 | 0.0270 | 48 |
| Target: best open model | 0.0750 | 0.1910 | — | — | — | — | — | — | — | — | — | — |

Difference vs baseline (model minus baseline; negative = better), mean per race with a 95% paired-bootstrap interval:

| Model | Win LL | Podium LL |
|---|---|---|
| B1 logistic | -0.0606 [-0.0797, -0.0404] (better) | -0.1519 [-0.1826, -0.1208] (better) |
| B2 LightGBM | -0.0495 [-0.0702, -0.0280] (better) | -0.1235 [-0.1557, -0.0922] (better) |
| M1 strength | -0.0606 [-0.0792, -0.0411] (better) | -0.1515 [-0.1795, -0.1225] (better) |
| M1-pure strength | -0.0369 [-0.0537, -0.0201] (better) | -0.0957 [-0.1218, -0.0699] (better) |
| M3 simulator | -0.0362 [-0.0527, -0.0195] (better) | -0.0936 [-0.1192, -0.0688] (better) |
| M2-full | -0.0528 [-0.0680, -0.0370] (better) | -0.1183 [-0.1398, -0.0967] (better) |

- B0 grid slot: win LL 0.2043 does NOT beat the 0.075 target; podium LL 0.4300 does NOT beat the 0.191 target.
- B1 logistic: win LL 0.1437 does NOT beat the 0.075 target; podium LL 0.2781 does NOT beat the 0.191 target.
- B2 LightGBM: win LL 0.1548 does NOT beat the 0.075 target; podium LL 0.3065 does NOT beat the 0.191 target.
- M1 strength: win LL 0.1437 does NOT beat the 0.075 target; podium LL 0.2785 does NOT beat the 0.191 target.
- M1-pure strength: win LL 0.1675 does NOT beat the 0.075 target; podium LL 0.3344 does NOT beat the 0.191 target.
- M3 simulator: win LL 0.1681 does NOT beat the 0.075 target; podium LL 0.3365 does NOT beat the 0.191 target.
- M2-full: win LL 0.1515 does NOT beat the 0.075 target; podium LL 0.3118 does NOT beat the 0.191 target.

## Moment: quali

| Model | Win LL | Podium LL | Points LL | DNF LL | Winner LL | Win Brier | RPS | Spearman | Winner hit | Podium overlap | Win ECE | Races |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 grid slot (baseline) | 0.1111 | 0.2239 | 0.4809 | 0.3227 | 1.4418 | 0.0317 | 0.1149 | 0.6834 | 0.5625 | 0.7083 | 0.0132 | 48 |
| B1 logistic | 0.1297 | 0.2448 | 0.4492 | 0.3242 | 1.7280 | 0.0378 | 0.1126 | 0.7062 | 0.4167 | 0.6944 | 0.0305 | 48 |
| B2 LightGBM | 0.1266 | 0.2660 | 0.4533 | 0.3268 | 1.6804 | 0.0367 | 0.1157 | 0.6980 | 0.5000 | 0.6111 | 0.0279 | 48 |
| M1 strength | 0.1298 | 0.2451 | 0.4478 | 0.3240 | 1.7298 | 0.0378 | 0.1123 | 0.7079 | 0.4375 | 0.6875 | 0.0301 | 48 |
| M1-pure strength | 0.1671 | 0.3335 | 0.5591 | 0.3242 | 2.4028 | 0.0439 | 0.1394 | 0.5953 | 0.2917 | 0.5417 | 0.0216 | 48 |
| M3 simulator | 0.1375 | 0.2626 | 0.4727 | 0.3439 | 1.8667 | 0.0392 | 0.1178 | 0.6863 | 0.4583 | 0.6806 | 0.0351 | 48 |
| M2-full | 0.1411 | 0.2896 | 0.5497 | 0.5045 | 1.9369 | 0.0394 | 0.1316 | 0.6696 | 0.3958 | 0.6528 | 0.0328 | 48 |
| Target: best open model | 0.0750 | 0.1910 | — | — | — | — | — | — | — | — | — | — |

Difference vs baseline (model minus baseline; negative = better), mean per race with a 95% paired-bootstrap interval:

| Model | Win LL | Podium LL |
|---|---|---|
| B1 logistic | +0.0186 [+0.0043, +0.0323] (worse) | +0.0210 [+0.0054, +0.0368] (worse) |
| B2 LightGBM | +0.0155 [+0.0039, +0.0273] (worse) | +0.0422 [+0.0238, +0.0609] (worse) |
| M1 strength | +0.0187 [+0.0042, +0.0324] (worse) | +0.0213 [+0.0056, +0.0368] (worse) |
| M1-pure strength | +0.0560 [+0.0374, +0.0735] (worse) | +0.1097 [+0.0821, +0.1366] (worse) |
| M3 simulator | +0.0264 [+0.0122, +0.0400] (worse) | +0.0388 [+0.0207, +0.0557] (worse) |
| M2-full | +0.0300 [+0.0159, +0.0439] (worse) | +0.0658 [+0.0458, +0.0853] (worse) |

- B0 grid slot: win LL 0.1111 does NOT beat the 0.075 target; podium LL 0.2239 does NOT beat the 0.191 target.
- B1 logistic: win LL 0.1297 does NOT beat the 0.075 target; podium LL 0.2448 does NOT beat the 0.191 target.
- B2 LightGBM: win LL 0.1266 does NOT beat the 0.075 target; podium LL 0.2660 does NOT beat the 0.191 target.
- M1 strength: win LL 0.1298 does NOT beat the 0.075 target; podium LL 0.2451 does NOT beat the 0.191 target.
- M1-pure strength: win LL 0.1671 does NOT beat the 0.075 target; podium LL 0.3335 does NOT beat the 0.191 target.
- M3 simulator: win LL 0.1375 does NOT beat the 0.075 target; podium LL 0.2626 does NOT beat the 0.191 target.
- M2-full: win LL 0.1411 does NOT beat the 0.075 target; podium LL 0.2896 does NOT beat the 0.191 target.

## Gate: B1 logistic

Candidate minus the best previous model (chosen per moment by win log loss), 95% paired-bootstrap interval:

| Moment | Best previous | Win LL | Podium LL | Both clearly better? |
|---|---|---|---|---|
| pre | B0 grid slot | -0.0034 [-0.0137, +0.0065] (no clear difference) | -0.0006 [-0.0110, +0.0094] (no clear difference) | no |
| practice | B0 grid slot | -0.0606 [-0.0797, -0.0404] (better) | -0.1519 [-0.1826, -0.1208] (better) | yes |
| quali | B0 grid slot | +0.0186 [+0.0043, +0.0323] (worse) | +0.0210 [+0.0054, +0.0368] (worse) | no |

**Decision:** B1 logistic is KEPT: clearly better than the best previous model on both win and podium log loss at: practice.

## Gate: B2 LightGBM

Candidate minus the best previous model (chosen per moment by win log loss), 95% paired-bootstrap interval:

| Moment | Best previous | Win LL | Podium LL | Both clearly better? |
|---|---|---|---|---|
| pre | B0 grid slot | +0.0073 [-0.0062, +0.0203] (no clear difference) | +0.0287 [+0.0127, +0.0447] (worse) | no |
| practice | B0 grid slot | -0.0495 [-0.0702, -0.0280] (better) | -0.1235 [-0.1557, -0.0922] (better) | yes |
| quali | B0 grid slot | +0.0155 [+0.0039, +0.0273] (worse) | +0.0422 [+0.0238, +0.0609] (worse) | no |

**Decision:** B2 LightGBM is KEPT: clearly better than the best previous model on both win and podium log loss at: practice.

## Gate: M1 strength

Candidate minus the best previous model (chosen per moment by win log loss), 95% paired-bootstrap interval:

| Moment | Best previous | Win LL | Podium LL | Both clearly better? |
|---|---|---|---|---|
| pre | B0 grid slot | -0.0034 [-0.0153, +0.0080] (no clear difference) | +0.0000 [-0.0124, +0.0121] (no clear difference) | no |
| practice | B0 grid slot | -0.0606 [-0.0792, -0.0411] (better) | -0.1515 [-0.1795, -0.1225] (better) | yes |
| quali | B0 grid slot | +0.0187 [+0.0042, +0.0324] (worse) | +0.0213 [+0.0056, +0.0368] (worse) | no |

**Decision:** M1 strength is KEPT: clearly better than the best previous model on both win and podium log loss at: practice.

## Gate: M1-pure strength

Candidate minus the best previous model (chosen per moment by win log loss), 95% paired-bootstrap interval:

| Moment | Best previous | Win LL | Podium LL | Both clearly better? |
|---|---|---|---|---|
| pre | B0 grid slot | +0.0201 [+0.0036, +0.0376] (worse) | +0.0559 [+0.0328, +0.0805] (worse) | no |
| practice | B0 grid slot | -0.0369 [-0.0537, -0.0201] (better) | -0.0957 [-0.1218, -0.0699] (better) | yes |
| quali | B0 grid slot | +0.0560 [+0.0374, +0.0735] (worse) | +0.1097 [+0.0821, +0.1366] (worse) | no |

**Decision:** M1-pure strength is KEPT: clearly better than the best previous model on both win and podium log loss at: practice.

## Gate: M3 simulator

Candidate minus the best previous model (chosen per moment by win log loss), 95% paired-bootstrap interval:

| Moment | Best previous | Win LL | Podium LL | Both clearly better? |
|---|---|---|---|---|
| pre | B0 grid slot | +0.0209 [+0.0049, +0.0379] (worse) | +0.0602 [+0.0365, +0.0843] (worse) | no |
| practice | B0 grid slot | -0.0362 [-0.0527, -0.0195] (better) | -0.0936 [-0.1192, -0.0688] (better) | yes |
| quali | B0 grid slot | +0.0264 [+0.0122, +0.0400] (worse) | +0.0388 [+0.0207, +0.0557] (worse) | no |

**Decision:** M3 simulator is KEPT: clearly better than the best previous model on both win and podium log loss at: practice.

## Gate: M2-full

Candidate minus the best previous model (chosen per moment by win log loss), 95% paired-bootstrap interval:

| Moment | Best previous | Win LL | Podium LL | Both clearly better? |
|---|---|---|---|---|
| pre | B0 grid slot | +0.0005 [-0.0120, +0.0128] (no clear difference) | +0.0246 [+0.0066, +0.0415] (worse) | no |
| practice | B0 grid slot | -0.0528 [-0.0680, -0.0370] (better) | -0.1183 [-0.1398, -0.0967] (better) | yes |
| quali | B0 grid slot | +0.0300 [+0.0159, +0.0439] (worse) | +0.0658 [+0.0458, +0.0853] (worse) | no |

**Decision:** M2-full is KEPT: clearly better than the best previous model on both win and podium log loss at: practice.

## Verdicts

- B0 grid slot: win LL 0.1472 does NOT beat the 0.075 target; podium LL 0.2783 does NOT beat the 0.191 target.
- B1 logistic: win LL 0.1437 does NOT beat the 0.075 target; podium LL 0.2776 does NOT beat the 0.191 target.
- B2 LightGBM: win LL 0.1545 does NOT beat the 0.075 target; podium LL 0.3070 does NOT beat the 0.191 target.
- M1 strength: win LL 0.1437 does NOT beat the 0.075 target; podium LL 0.2783 does NOT beat the 0.191 target.
- M1-pure strength: win LL 0.1673 does NOT beat the 0.075 target; podium LL 0.3343 does NOT beat the 0.191 target.
- M3 simulator: win LL 0.1681 does NOT beat the 0.075 target; podium LL 0.3385 does NOT beat the 0.191 target.
- B0 grid slot: win LL 0.2043 does NOT beat the 0.075 target; podium LL 0.4300 does NOT beat the 0.191 target.
- B1 logistic: win LL 0.1437 does NOT beat the 0.075 target; podium LL 0.2781 does NOT beat the 0.191 target.
- B2 LightGBM: win LL 0.1548 does NOT beat the 0.075 target; podium LL 0.3065 does NOT beat the 0.191 target.
- M1 strength: win LL 0.1437 does NOT beat the 0.075 target; podium LL 0.2785 does NOT beat the 0.191 target.
- M1-pure strength: win LL 0.1675 does NOT beat the 0.075 target; podium LL 0.3344 does NOT beat the 0.191 target.
- M3 simulator: win LL 0.1681 does NOT beat the 0.075 target; podium LL 0.3365 does NOT beat the 0.191 target.
- B0 grid slot: win LL 0.1111 does NOT beat the 0.075 target; podium LL 0.2239 does NOT beat the 0.191 target.
- B1 logistic: win LL 0.1297 does NOT beat the 0.075 target; podium LL 0.2448 does NOT beat the 0.191 target.
- B2 LightGBM: win LL 0.1266 does NOT beat the 0.075 target; podium LL 0.2660 does NOT beat the 0.191 target.
- M1 strength: win LL 0.1298 does NOT beat the 0.075 target; podium LL 0.2451 does NOT beat the 0.191 target.
- M1-pure strength: win LL 0.1671 does NOT beat the 0.075 target; podium LL 0.3335 does NOT beat the 0.191 target.
- M3 simulator: win LL 0.1375 does NOT beat the 0.075 target; podium LL 0.2626 does NOT beat the 0.191 target.
- M2-full: win LL 0.1477 does NOT beat the 0.075 target; podium LL 0.3029 does NOT beat the 0.191 target.
- M2-full: win LL 0.1515 does NOT beat the 0.075 target; podium LL 0.3118 does NOT beat the 0.191 target.
- M2-full: win LL 0.1411 does NOT beat the 0.075 target; podium LL 0.2896 does NOT beat the 0.191 target.

