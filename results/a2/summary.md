# A2 NAIP spot check

Tiles expected 74,294, present 74,294. Partial coverage (any no-data pixel): 0; over 10% no-data: 0; over 50%: 0.

## Counts by year and county

| naip_year | County | tiles | present | partial | nodata_over_10pct | nodata_over_50pct | crashes | ka |
|---|---|---|---|---|---|---|---|---|
| 2020 | CAMERON | 12373 | 12373 | 0 | 0 | 0 | 22504 | 462 |
| 2020 | HIDALGO | 25452 | 25452 | 0 | 0 | 0 | 48158 | 978 |
| 2020 | STARR | 1665 | 1665 | 0 | 0 | 0 | 2379 | 71 |
| 2020 | WILLACY | 631 | 631 | 0 | 0 | 0 | 727 | 31 |
| 2022 | CAMERON | 10380 | 10380 | 0 | 0 | 0 | 16734 | 366 |
| 2022 | HIDALGO | 22007 | 22007 | 0 | 0 | 0 | 37853 | 778 |
| 2022 | STARR | 1377 | 1377 | 0 | 0 | 0 | 1881 | 64 |
| 2022 | WILLACY | 409 | 409 | 0 | 0 | 0 | 468 | 24 |

## Band stats by vintage (valid pixels)

| naip_year | tiles | valid_px | mean_r | std_r | mean_g | std_g | mean_b | std_b | mean_nir | std_nir | ndvi_mean | sharpness_median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2020 | 40121 | 2013111296 | 141.05 | 38.45 | 143.13 | 32.76 | 127.65 | 34.43 | 153.56 | 35.49 | 0.045 | 232.6 |
| 2022 | 34173 | 1714664448 | 145.48 | 42.73 | 140.33 | 39.08 | 132.51 | 41.25 | 126.08 | 44.18 | -0.081 | 158.6 |

## K+A rate, crashes on partial vs full tiles

| partial | crashes | ka | ka_rate_pct |
|---|---|---|---|
| False | 130704 | 2774 | 2.12 |

Contact sheets: 50 random tiles per year (seed 1), plus the 25 most partial tiles.
