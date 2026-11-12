# Data quality report

Written by `sql/build_data_quality.py` from `data/warehouse.duckdb` on Nov 10, 2026; `run_sql.py` rebuilds it after every SQL test passes. Do not edit by hand. The last summer in the data is 2026. Shares of points are plain counts, not area-weighted.

## Rows at each layer

Every table in the warehouse.

| layer        | table                     | rows      |
|:-------------|:--------------------------|:----------|
| Raw          | raw_class_areas           | 144       |
| Raw          | raw_facts_codes           | 106       |
| Raw          | raw_fires_list            | 36        |
| Raw          | raw_fires_table           | 36        |
| Raw          | raw_nbr_calibration       | 1         |
| Raw          | raw_point_ownership       | 72,000    |
| Raw          | raw_point_summer          | 1,528,000 |
| Raw          | raw_points                | 72,000    |
| Raw          | raw_sampling_area_summary | 36        |
| Raw          | raw_weather               | 473,364   |
| Staging      | stg_fires                 | 36        |
| Staging      | stg_point_screen          | 72,000    |
| Staging      | stg_point_summer          | 1,528,000 |
| Staging      | stg_points                | 72,000    |
| Staging      | stg_weather_daily         | 473,364   |
| Staging      | stg_weather_water_year    | 1,296     |
| Intermediate | int_balance               | 180       |
| Intermediate | int_block_size            | 20        |
| Intermediate | int_control_trend         | 1,384     |
| Intermediate | int_control_weights       | 24,940    |
| Intermediate | int_disturbance_flags     | 55,089    |
| Intermediate | int_point_year_judged     | 1,441,910 |
| Intermediate | int_point_year_ri         | 963,657   |
| Intermediate | int_recovery              | 60,298    |
| Intermediate | int_recovery_single       | 60,298    |
| Intermediate | int_ri_nbr_change         | 963,657   |
| Intermediate | int_thresholds            | 72        |
| Intermediate | int_thresholds_binned     | 216       |
| Intermediate | int_year_bins             | 4         |
| Marts        | mart_fire_summary         | 36        |
| Marts        | mart_point_recovery       | 30,149    |
| Marts        | mart_point_year           | 1,051,489 |

## Points dropped, and why

Each point gets the first screen it fails (stg_point_screen). A point dropped from one index is dropped from both. Reasons: `baseline_incomplete` (fewer than 3 valid baseline summers), `baseline_nonpositive_*` (a baseline summer at or below 0), `low_nbr` / `low_ndvi` (6-summer pre-fire mean NBR below 0.1 or NDVI below 0.2), `developed_or_farm` (NLCD 21 to 24, 81, 82), `private_forest` (a forest-fire point outside the public land ownership layer: the Day 1 rule, applied after the Day 3 review).

| reason                    | burned   | burned share   | control   | control share   |
|:--------------------------|:---------|:---------------|:----------|:----------------|
| kept                      | 30,149   | 83.7%          | 24,940    | 69.3%           |
| baseline_incomplete       | 40       | 0.1%           | 501       | 1.4%            |
| baseline_nonpositive_nbr  | 3,137    | 8.7%           | 5,145     | 14.3%           |
| baseline_nonpositive_ndvi | 0        | 0.0%           | 26        | 0.1%            |
| developed_or_farm         | 724      | 2.0%           | 2,724     | 7.6%            |
| low_nbr                   | 1,820    | 5.1%           | 2,357     | 6.5%            |
| low_ndvi                  | 129      | 0.4%           | 307       | 0.9%            |
| private_forest            | 1        | 0.0%           | 0         | 0.0%            |

**By vegetation group and fire group, burned points**

| fire_group   | veg_group   | sampled   | kept   | dropped share   | baseline_incomplete   | baseline_nonpositive_nbr   | baseline_nonpositive_ndvi   | developed_or_farm   | low_nbr   | low_ndvi   | private_forest   |
|:-------------|:------------|:----------|:-------|:----------------|:----------------------|:---------------------------|:----------------------------|:--------------------|:----------|:-----------|:-----------------|
| older        | forest      | 9,000     | 8,534  | 5.2%            | 0                     | 208                        | 0                           | 104                 | 152       | 1          | 1                |
| older        | shrubland   | 9,000     | 6,256  | 30.5%           | 0                     | 1,552                      | 0                           | 244                 | 869       | 79         | 0                |
| recent       | forest      | 10,000    | 9,288  | 7.1%            | 12                    | 229                        | 0                           | 125                 | 333       | 13         | 0                |
| recent       | shrubland   | 8,000     | 6,071  | 24.1%           | 28                    | 1,148                      | 0                           | 251                 | 466       | 36         | 0                |

**By vegetation group and fire group, control points**

| fire_group   | veg_group   | sampled   | kept   | dropped share   | baseline_incomplete   | baseline_nonpositive_nbr   | baseline_nonpositive_ndvi   | developed_or_farm   | low_nbr   | low_ndvi   | private_forest   |
|:-------------|:------------|:----------|:-------|:----------------|:----------------------|:---------------------------|:----------------------------|:--------------------|:----------|:-----------|:-----------------|
| older        | forest      | 9,000     | 7,813  | 13.2%           | 0                     | 704                        | 0                           | 128                 | 353       | 2          | 0                |
| older        | shrubland   | 9,000     | 4,662  | 48.2%           | 1                     | 2,341                      | 0                           | 1,093               | 736       | 167        | 0                |
| recent       | forest      | 10,000    | 8,547  | 14.5%           | 454                   | 230                        | 26                          | 226                 | 456       | 61         | 0                |
| recent       | shrubland   | 8,000     | 3,918  | 51.0%           | 46                    | 1,870                      | 0                           | 1,277               | 812       | 77         | 0                |

**By fire, burned points**

| fire_group   | veg_group   | fire_name                           | sampled   | kept   | dropped share   | baseline_incomplete   | baseline_nonpositive_nbr   | baseline_nonpositive_ndvi   | developed_or_farm   | low_nbr   | low_ndvi   | private_forest   |
|:-------------|:------------|:------------------------------------|:----------|:-------|:----------------|:----------------------|:---------------------------|:----------------------------|:--------------------|:----------|:-----------|:-----------------|
| older        | forest      | AMERICAN RIVER COMPLEX (GOVERNMENT) | 1,000     | 997    | 0.3%            | 0                     | 0                          | 0                           | 2                   | 1         | 0          | 0                |
| older        | forest      | CORRAL                              | 1,000     | 817    | 18.3%           | 0                     | 99                         | 0                           | 0                   | 84        | 0          | 0                |
| older        | forest      | CUB COMPLEX (CUB)                   | 1,000     | 991    | 0.9%            | 0                     | 0                          | 0                           | 7                   | 1         | 1          | 0                |
| older        | forest      | HAT CREEK COMPLEX (SUGARLOAF)       | 1,000     | 859    | 14.1%           | 0                     | 74                         | 0                           | 33                  | 34        | 0          | 0                |
| older        | forest      | HONEYDEW                            | 1,000     | 987    | 1.3%            | 0                     | 1                          | 0                           | 5                   | 7         | 0          | 0                |
| older        | forest      | KNIGHT                              | 1,000     | 998    | 0.2%            | 0                     | 0                          | 0                           | 0                   | 1         | 0          | 1                |
| older        | forest      | LIME COMPLEX (LIME)                 | 1,000     | 954    | 4.6%            | 0                     | 1                          | 0                           | 44                  | 1         | 0          | 0                |
| older        | forest      | POWER                               | 1,000     | 966    | 3.4%            | 0                     | 23                         | 0                           | 0                   | 11        | 0          | 0                |
| older        | forest      | SHEEP COMPLEX                       | 1,000     | 965    | 3.5%            | 0                     | 10                         | 0                           | 13                  | 12        | 0          | 0                |
| older        | shrubland   | BULL                                | 1,000     | 497    | 50.3%           | 0                     | 259                        | 0                           | 20                  | 215       | 9          | 0                |
| older        | shrubland   | COYOTE                              | 1,000     | 693    | 30.7%           | 0                     | 185                        | 0                           | 15                  | 106       | 1          | 0                |
| older        | shrubland   | LA BREA                             | 1,000     | 829    | 17.1%           | 0                     | 152                        | 0                           | 7                   | 12        | 0          | 0                |
| older        | shrubland   | MILLARD                             | 1,000     | 518    | 48.2%           | 0                     | 162                        | 0                           | 11                  | 245       | 64         | 0                |
| older        | shrubland   | PINE                                | 1,000     | 764    | 23.6%           | 0                     | 196                        | 0                           | 14                  | 21        | 5          | 0                |
| older        | shrubland   | RICO                                | 1,000     | 716    | 28.4%           | 0                     | 144                        | 0                           | 1                   | 139       | 0          | 0                |
| older        | shrubland   | WALKER                              | 1,000     | 895    | 10.5%           | 0                     | 29                         | 0                           | 52                  | 24        | 0          | 0                |
| older        | shrubland   | WILLIAMS                            | 1,000     | 976    | 2.4%            | 0                     | 7                          | 0                           | 15                  | 2         | 0          | 0                |
| older        | shrubland   | WITCH                               | 1,000     | 368    | 63.2%           | 0                     | 418                        | 0                           | 109                 | 105       | 0          | 0                |
| recent       | forest      | CARR                                | 1,000     | 921    | 7.9%            | 7                     | 10                         | 0                           | 50                  | 12        | 0          | 0                |
| recent       | forest      | CASTLE                              | 1,000     | 854    | 14.6%           | 0                     | 33                         | 0                           | 5                   | 108       | 0          | 0                |
| recent       | forest      | CREEK                               | 1,000     | 830    | 17.0%           | 2                     | 84                         | 0                           | 5                   | 75        | 4          | 0                |
| recent       | forest      | DELTA                               | 1,000     | 981    | 1.9%            | 0                     | 2                          | 0                           | 10                  | 7         | 0          | 0                |
| recent       | forest      | DONNELL                             | 1,000     | 945    | 5.5%            | 0                     | 13                         | 0                           | 4                   | 37        | 1          | 0                |
| recent       | forest      | EL DORADO                           | 1,000     | 871    | 12.9%           | 3                     | 48                         | 0                           | 15                  | 58        | 5          | 0                |
| recent       | forest      | FERGUSON                            | 1,000     | 965    | 3.5%            | 0                     | 17                         | 0                           | 1                   | 17        | 0          | 0                |
| recent       | forest      | HIRZ                                | 1,000     | 996    | 0.4%            | 0                     | 1                          | 0                           | 1                   | 2         | 0          | 0                |
| recent       | forest      | NORTH COMPLEX                       | 1,000     | 965    | 3.5%            | 0                     | 17                         | 0                           | 4                   | 11        | 3          | 0                |
| recent       | forest      | RED SALMON COMPLEX                  | 1,000     | 960    | 4.0%            | 0                     | 4                          | 0                           | 30                  | 6         | 0          | 0                |
| recent       | shrubland   | ALAMO                               | 1,000     | 585    | 41.5%           | 0                     | 381                        | 0                           | 26                  | 8         | 0          | 0                |
| recent       | shrubland   | APPLE                               | 1,000     | 714    | 28.6%           | 9                     | 152                        | 0                           | 40                  | 77        | 8          | 0                |
| recent       | shrubland   | BOBCAT                              | 1,000     | 746    | 25.4%           | 0                     | 117                        | 0                           | 28                  | 97        | 12         | 0                |
| recent       | shrubland   | COUNTY                              | 1,000     | 933    | 6.7%            | 0                     | 17                         | 0                           | 6                   | 36        | 8          | 0                |
| recent       | shrubland   | HOLY                                | 1,000     | 748    | 25.2%           | 0                     | 130                        | 0                           | 54                  | 65        | 3          | 0                |
| recent       | shrubland   | LAKE                                | 1,000     | 752    | 24.8%           | 0                     | 77                         | 0                           | 30                  | 138       | 3          | 0                |
| recent       | shrubland   | RANCH                               | 1,000     | 882    | 11.8%           | 0                     | 63                         | 0                           | 38                  | 15        | 2          | 0                |
| recent       | shrubland   | THOMAS                              | 1,000     | 711    | 28.9%           | 19                    | 211                        | 0                           | 29                  | 30        | 0          | 0                |

**By fire, control points**

| fire_group   | veg_group   | fire_name                           | sampled   | kept   | dropped share   | baseline_incomplete   | baseline_nonpositive_nbr   | baseline_nonpositive_ndvi   | developed_or_farm   | low_nbr   | low_ndvi   | private_forest   |
|:-------------|:------------|:------------------------------------|:----------|:-------|:----------------|:----------------------|:---------------------------|:----------------------------|:--------------------|:----------|:-----------|:-----------------|
| older        | forest      | AMERICAN RIVER COMPLEX (GOVERNMENT) | 1,000     | 971    | 2.9%            | 0                     | 14                         | 0                           | 4                   | 11        | 0          | 0                |
| older        | forest      | CORRAL                              | 1,000     | 285    | 71.5%           | 0                     | 554                        | 0                           | 0                   | 161       | 0          | 0                |
| older        | forest      | CUB COMPLEX (CUB)                   | 1,000     | 990    | 1.0%            | 0                     | 1                          | 0                           | 8                   | 1         | 0          | 0                |
| older        | forest      | HAT CREEK COMPLEX (SUGARLOAF)       | 1,000     | 879    | 12.1%           | 0                     | 39                         | 0                           | 7                   | 74        | 1          | 0                |
| older        | forest      | HONEYDEW                            | 1,000     | 951    | 4.9%            | 0                     | 13                         | 0                           | 29                  | 7         | 0          | 0                |
| older        | forest      | KNIGHT                              | 1,000     | 986    | 1.4%            | 0                     | 3                          | 0                           | 1                   | 10        | 0          | 0                |
| older        | forest      | LIME COMPLEX (LIME)                 | 1,000     | 922    | 7.8%            | 0                     | 0                          | 0                           | 71                  | 7         | 0          | 0                |
| older        | forest      | POWER                               | 1,000     | 926    | 7.4%            | 0                     | 38                         | 0                           | 6                   | 29        | 1          | 0                |
| older        | forest      | SHEEP COMPLEX                       | 1,000     | 903    | 9.7%            | 0                     | 42                         | 0                           | 2                   | 53        | 0          | 0                |
| older        | shrubland   | BULL                                | 1,000     | 790    | 21.0%           | 0                     | 89                         | 0                           | 16                  | 104       | 1          | 0                |
| older        | shrubland   | COYOTE                              | 1,000     | 362    | 63.8%           | 0                     | 533                        | 0                           | 20                  | 71        | 14         | 0                |
| older        | shrubland   | LA BREA                             | 1,000     | 610    | 39.0%           | 0                     | 339                        | 0                           | 23                  | 27        | 1          | 0                |
| older        | shrubland   | MILLARD                             | 1,000     | 300    | 70.0%           | 1                     | 409                        | 0                           | 81                  | 96        | 113        | 0                |
| older        | shrubland   | PINE                                | 1,000     | 461    | 53.9%           | 0                     | 482                        | 0                           | 42                  | 13        | 2          | 0                |
| older        | shrubland   | RICO                                | 1,000     | 534    | 46.6%           | 0                     | 180                        | 0                           | 8                   | 255       | 23         | 0                |
| older        | shrubland   | WALKER                              | 1,000     | 802    | 19.8%           | 0                     | 86                         | 0                           | 37                  | 72        | 3          | 0                |
| older        | shrubland   | WILLIAMS                            | 1,000     | 535    | 46.5%           | 0                     | 39                         | 0                           | 395                 | 26        | 5          | 0                |
| older        | shrubland   | WITCH                               | 1,000     | 268    | 73.2%           | 0                     | 184                        | 0                           | 471                 | 72        | 5          | 0                |
| recent       | forest      | CARR                                | 1,000     | 842    | 15.8%           | 114                   | 5                          | 0                           | 33                  | 4         | 2          | 0                |
| recent       | forest      | CASTLE                              | 1,000     | 670    | 33.0%           | 80                    | 71                         | 0                           | 2                   | 172       | 5          | 0                |
| recent       | forest      | CREEK                               | 1,000     | 623    | 37.7%           | 224                   | 45                         | 0                           | 4                   | 99        | 5          | 0                |
| recent       | forest      | DELTA                               | 1,000     | 948    | 5.2%            | 0                     | 6                          | 0                           | 39                  | 7         | 0          | 0                |
| recent       | forest      | DONNELL                             | 1,000     | 770    | 23.0%           | 17                    | 38                         | 26                          | 2                   | 107       | 40         | 0                |
| recent       | forest      | EL DORADO                           | 1,000     | 827    | 17.3%           | 19                    | 52                         | 0                           | 51                  | 46        | 5          | 0                |
| recent       | forest      | FERGUSON                            | 1,000     | 968    | 3.2%            | 0                     | 9                          | 0                           | 10                  | 13        | 0          | 0                |
| recent       | forest      | HIRZ                                | 1,000     | 991    | 0.9%            | 0                     | 0                          | 0                           | 8                   | 1         | 0          | 0                |
| recent       | forest      | NORTH COMPLEX                       | 1,000     | 974    | 2.6%            | 0                     | 4                          | 0                           | 16                  | 4         | 2          | 0                |
| recent       | forest      | RED SALMON COMPLEX                  | 1,000     | 934    | 6.6%            | 0                     | 0                          | 0                           | 61                  | 3         | 2          | 0                |
| recent       | shrubland   | ALAMO                               | 1,000     | 251    | 74.9%           | 0                     | 434                        | 0                           | 284                 | 31        | 0          | 0                |
| recent       | shrubland   | APPLE                               | 1,000     | 452    | 54.8%           | 29                    | 228                        | 0                           | 149                 | 124       | 18         | 0                |
| recent       | shrubland   | BOBCAT                              | 1,000     | 482    | 51.8%           | 0                     | 268                        | 0                           | 132                 | 103       | 15         | 0                |
| recent       | shrubland   | COUNTY                              | 1,000     | 711    | 28.9%           | 0                     | 29                         | 0                           | 187                 | 43        | 30         | 0                |
| recent       | shrubland   | HOLY                                | 1,000     | 480    | 52.0%           | 0                     | 303                        | 0                           | 158                 | 49        | 10         | 0                |
| recent       | shrubland   | LAKE                                | 1,000     | 433    | 56.7%           | 0                     | 242                        | 0                           | 24                  | 298       | 3          | 0                |
| recent       | shrubland   | RANCH                               | 1,000     | 689    | 31.1%           | 0                     | 152                        | 0                           | 93                  | 66        | 0          | 0                |
| recent       | shrubland   | THOMAS                              | 1,000     | 420    | 58.0%           | 17                    | 214                        | 0                           | 250                 | 98        | 1          | 0                |

## Valid summers behind the screening means

The 6-summer screening means (years -6 to -1) use the valid summers among the 6; a kept point always has its 3 baseline summers valid, so 3 to 6 count.

| valid_screening_summers   | kept_burned   | kept_controls   | share   |
|:--------------------------|:--------------|:----------------|:--------|
| 3                         | 2             | 1               | 0.0%    |
| 4                         | 273           | 135             | 0.7%    |
| 5                         | 982           | 879             | 3.4%    |
| 6                         | 28,892        | 23,925          | 95.9%   |

## Land ownership of kept points

From the CAL FIRE public land ownership layer (extract/point_ownership.py; Day 3 review). `private` is land outside the layer plus non-profit conservancies and trusts. Day 1 removed land outside the layer from forest fires only, so the 168 private points kept in forest fires are all on non-profit land. Shares are within each fire vegetation group.

| fire_veg_group   | owner_group    | kept_burned   | kept_burned share   | kept_controls   | kept_controls share   |
|:-----------------|:---------------|:--------------|:--------------------|:----------------|:----------------------|
| forest           | forest_service | 15,319        | 86.0%               | 13,507          | 82.6%                 |
| forest           | other_federal  | 2,294         | 12.9%               | 2,641           | 16.1%                 |
| forest           | private        | 94            | 0.5%                | 74              | 0.5%                  |
| forest           | state_local    | 115           | 0.6%                | 138             | 0.8%                  |
| shrubland        | forest_service | 6,495         | 52.7%               | 4,285           | 49.9%                 |
| shrubland        | other_federal  | 1,274         | 10.3%               | 1,063           | 12.4%                 |
| shrubland        | private        | 3,763         | 30.5%               | 2,867           | 33.4%                 |
| shrubland        | state_local    | 795           | 6.4%                | 365             | 4.3%                  |

## Area removed before sampling (Day 1)

`prior_fire_share`: share of the perimeter removed by the 10-year prior-fire rule. `private_share_in_perimeter`: share of the perimeter on private land, removed in forest fires. `ring_removed_share`: share of the 1 to 5 km control ring removed (recent burns, private land in forest fires).

| fire_group   | veg_group   | fire_name                           | perimeter_ha   | prior_fire_share   | private_share_in_perimeter   | ring_removed_share   |
|:-------------|:------------|:------------------------------------|:---------------|:-------------------|:-----------------------------|:---------------------|
| older        | forest      | AMERICAN RIVER COMPLEX (GOVERNMENT) | 8,376          | 0.0%               | 5.6%                         | 26.7%                |
| older        | forest      | CORRAL                              | 4,733          | 0.0%               | 56.5%                        | 56.8%                |
| older        | forest      | CUB COMPLEX (CUB)                   | 8,404          | 1.1%               | 14.0%                        | 48.7%                |
| older        | forest      | HAT CREEK COMPLEX (SUGARLOAF)       | 3,898          | 0.0%               | 20.0%                        | 26.2%                |
| older        | forest      | HONEYDEW                            | 5,486          | 0.0%               | 1.3%                         | 63.8%                |
| older        | forest      | KNIGHT                              | 3,293          | 15.8%              | 19.3%                        | 53.2%                |
| older        | forest      | LIME COMPLEX (LIME)                 | 11,018         | 0.1%               | 9.9%                         | 21.4%                |
| older        | forest      | POWER                               | 6,987          | 0.8%               | 13.3%                        | 33.6%                |
| older        | forest      | SHEEP COMPLEX                       | 3,890          | 2.3%               | 0.0%                         | 24.9%                |
| older        | shrubland   | BULL                                | 6,974          | 1.8%               | 0.0%                         | 17.8%                |
| older        | shrubland   | COYOTE                              | 7,774          | 1.3%               | 0.0%                         | 13.8%                |
| older        | shrubland   | LA BREA                             | 34,070         | 9.5%               | 0.0%                         | 16.2%                |
| older        | shrubland   | MILLARD                             | 35,038         | 1.1%               | 0.0%                         | 3.5%                 |
| older        | shrubland   | PINE                                | 7,410          | 0.0%               | 0.0%                         | 1.2%                 |
| older        | shrubland   | RICO                                | 4,776          | 0.0%               | 0.0%                         | 0.0%                 |
| older        | shrubland   | WALKER                              | 5,032          | 0.2%               | 0.0%                         | 0.6%                 |
| older        | shrubland   | WILLIAMS                            | 15,176         | 2.5%               | 0.0%                         | 26.9%                |
| older        | shrubland   | WITCH                               | 67,801         | 36.2%              | 0.0%                         | 53.1%                |
| recent       | forest      | CARR                                | 94,578         | 1.1%               | 39.8%                        | 53.1%                |
| recent       | forest      | CASTLE                              | 70,562         | 9.9%               | 2.9%                         | 43.5%                |
| recent       | forest      | CREEK                               | 154,350        | 9.8%               | 6.2%                         | 23.9%                |
| recent       | forest      | DELTA                               | 25,790         | 0.0%               | 45.3%                        | 63.6%                |
| recent       | forest      | DONNELL                             | 14,624         | 1.5%               | 0.1%                         | 3.3%                 |
| recent       | forest      | EL DORADO                           | 9,023          | 1.5%               | 32.7%                        | 50.8%                |
| recent       | forest      | FERGUSON                            | 39,378         | 5.3%               | 3.7%                         | 49.9%                |
| recent       | forest      | HIRZ                                | 18,893         | 0.0%               | 33.0%                        | 51.3%                |
| recent       | forest      | NORTH COMPLEX                       | 128,091        | 3.3%               | 34.6%                        | 57.5%                |
| recent       | forest      | RED SALMON COMPLEX                  | 59,701         | 7.4%               | 0.1%                         | 27.6%                |
| recent       | shrubland   | ALAMO                               | 11,835         | 0.5%               | 0.0%                         | 9.0%                 |
| recent       | shrubland   | APPLE                               | 13,096         | 10.3%              | 0.0%                         | 21.9%                |
| recent       | shrubland   | BOBCAT                              | 46,827         | 0.8%               | 0.0%                         | 6.4%                 |
| recent       | shrubland   | COUNTY                              | 37,409         | 8.0%               | 0.0%                         | 6.2%                 |
| recent       | shrubland   | HOLY                                | 9,245          | 0.9%               | 0.0%                         | 4.5%                 |
| recent       | shrubland   | LAKE                                | 12,531         | 7.2%               | 0.0%                         | 27.3%                |
| recent       | shrubland   | RANCH                               | 172,808        | 8.2%               | 0.0%                         | 11.0%                |
| recent       | shrubland   | THOMAS                              | 114,105        | 0.5%               | 0.0%                         | 3.1%                 |

## Control points per fire and fire group

Kept controls and the effective number of controls, (sum w)^2 / sum w^2, from the entropy-balancing weights (at least 100 required). `share_to_target` below 1 marks the fires whose balance target was moved toward their controls to reach 100.

| fire_group   | veg_group   | fires   | kept   | min_kept   | median_effective_n   | min_effective_n   |
|:-------------|:------------|:--------|:-------|:-----------|:---------------------|:------------------|
| older        | forest      | 9       | 7,813  | 285        | 339.0                | 100.0             |
| older        | shrubland   | 9       | 4,662  | 268        | 263.8                | 100.0             |
| recent       | forest      | 10      | 8,547  | 623        | 538.7                | 233.5             |
| recent       | shrubland   | 8       | 3,918  | 251        | 276.4                | 102.5             |
| all          |             | 36      | 24,940 | 251        | 328.0                | 100.0             |

| fire_group   | veg_group   | fire_name                           | sampled   | kept   | effective_n   | share_to_target   |
|:-------------|:------------|:------------------------------------|:----------|:-------|:--------------|:------------------|
| older        | forest      | AMERICAN RIVER COMPLEX (GOVERNMENT) | 1,000     | 971    | 778.0         | 1.000             |
| older        | forest      | CORRAL                              | 1,000     | 285    | 210.4         | 1.000             |
| older        | forest      | CUB COMPLEX (CUB)                   | 1,000     | 990    | 827.3         | 1.000             |
| older        | forest      | HAT CREEK COMPLEX (SUGARLOAF)       | 1,000     | 879    | 396.3         | 1.000             |
| older        | forest      | HONEYDEW                            | 1,000     | 951    | 219.1         | 1.000             |
| older        | forest      | KNIGHT                              | 1,000     | 986    | 100.0         | 0.834             |
| older        | forest      | LIME COMPLEX (LIME)                 | 1,000     | 922    | 359.7         | 1.000             |
| older        | forest      | POWER                               | 1,000     | 926    | 277.9         | 1.000             |
| older        | forest      | SHEEP COMPLEX                       | 1,000     | 903    | 339.0         | 1.000             |
| older        | shrubland   | BULL                                | 1,000     | 790    | 122.4         | 1.000             |
| older        | shrubland   | COYOTE                              | 1,000     | 362    | 228.8         | 1.000             |
| older        | shrubland   | LA BREA                             | 1,000     | 610    | 538.4         | 1.000             |
| older        | shrubland   | MILLARD                             | 1,000     | 300    | 100.0         | 0.907             |
| older        | shrubland   | PINE                                | 1,000     | 461    | 314.7         | 1.000             |
| older        | shrubland   | RICO                                | 1,000     | 534    | 462.6         | 1.000             |
| older        | shrubland   | WALKER                              | 1,000     | 802    | 263.8         | 1.000             |
| older        | shrubland   | WILLIAMS                            | 1,000     | 535    | 264.2         | 1.000             |
| older        | shrubland   | WITCH                               | 1,000     | 268    | 187.3         | 1.000             |
| recent       | forest      | CARR                                | 1,000     | 842    | 751.9         | 1.000             |
| recent       | forest      | CASTLE                              | 1,000     | 670    | 542.6         | 1.000             |
| recent       | forest      | CREEK                               | 1,000     | 623    | 508.6         | 1.000             |
| recent       | forest      | DELTA                               | 1,000     | 948    | 725.0         | 1.000             |
| recent       | forest      | DONNELL                             | 1,000     | 770    | 233.5         | 1.000             |
| recent       | forest      | EL DORADO                           | 1,000     | 827    | 369.7         | 1.000             |
| recent       | forest      | FERGUSON                            | 1,000     | 968    | 336.8         | 1.000             |
| recent       | forest      | HIRZ                                | 1,000     | 991    | 661.5         | 1.000             |
| recent       | forest      | NORTH COMPLEX                       | 1,000     | 974    | 599.9         | 1.000             |
| recent       | forest      | RED SALMON COMPLEX                  | 1,000     | 934    | 534.8         | 1.000             |
| recent       | shrubland   | ALAMO                               | 1,000     | 251    | 238.7         | 1.000             |
| recent       | shrubland   | APPLE                               | 1,000     | 452    | 319.3         | 1.000             |
| recent       | shrubland   | BOBCAT                              | 1,000     | 482    | 314.1         | 1.000             |
| recent       | shrubland   | COUNTY                              | 1,000     | 711    | 378.4         | 1.000             |
| recent       | shrubland   | HOLY                                | 1,000     | 480    | 236.3         | 1.000             |
| recent       | shrubland   | LAKE                                | 1,000     | 433    | 102.5         | 1.000             |
| recent       | shrubland   | RANCH                               | 1,000     | 689    | 475.1         | 1.000             |
| recent       | shrubland   | THOMAS                              | 1,000     | 420    | 196.7         | 1.000             |

## Control points inside another study fire's perimeter

1,251 controls (1,021 kept) lie inside a different study fire's perimeter; none lies inside its own. Day 1 reported these overlapping pairs and changed no geometry. Inside an earlier fire: it burned more than 10 years before, which the ring rule allows. Inside a later fire: the control stays in the trend until that fire ends its natural record (`record_ended_by_it`, Part A date rule), then drops out. The SQL test controls_outside_perimeters checks both (decided Nov 8).

| control_of   | inside_perimeter_of   | that_fire_is   | years_apart   | controls   | kept   | record_ended_by_it   |
|:-------------|:----------------------|:---------------|:--------------|:-----------|:-------|:---------------------|
| WALKER       | RANCH                 | later          | 10.1          | 282        | 233    | 282                  |
| PINE         | LAKE                  | later          | 16.1          | 251        | 229    | 251                  |
| LAKE         | PINE                  | earlier        | -16.1         | 235        | 141    | 0                    |
| APPLE        | MILLARD               | earlier        | -14.1         | 174        | 132    | 0                    |
| MILLARD      | APPLE                 | later          | 14.1          | 84         | 83     | 84                   |
| BOBCAT       | WILLIAMS              | earlier        | -18.0         | 74         | 70     | 0                    |
| LA BREA      | ALAMO                 | later          | 7.9           | 69         | 60     | 69                   |
| WILLIAMS     | BOBCAT                | later          | 18.0          | 48         | 47     | 48                   |
| RANCH        | WALKER                | earlier        | -10.1         | 34         | 26     | 0                    |

## Natural records ended by reburn or management

Kept points whose natural record ends before the last summer (2026). When a reburn and a management event end it in the same summer, the earlier date wins and ties count as management. `event_after_last_summer`: an event that would end the record only after the 2026 summer; the record is whole, so stg_points gives censor_reason `none` and the recovery rule end_of_data (Day 3 review). Events dated on or before the fire's ignition date are ignored (Day 3 review): 1 sampled point(s), 0 of them kept.

| fire_group   | point_type   | kept_points   | ended_by_reburn   | ended_by_management   | event_after_last_summer   |
|:-------------|:-------------|:--------------|:------------------|:----------------------|:--------------------------|
| older        | burned       | 14,790        | 4.9%              | 6.0%                  | 5                         |
| older        | control      | 12,475        | 31.8%             | 6.0%                  | 28                        |
| recent       | burned       | 15,359        | 6.3%              | 1.7%                  | 15                        |
| recent       | control      | 12,465        | 17.6%             | 1.1%                  | 0                         |

## Gap summers (fewer than 3 clear scenes)

Share of kept points' natural summers in the pre-trend, baseline and post-fire periods with fewer than 3 clear scenes. Gaps are skipped, never filled. Many come from smoke, so they aren't random.

| fire_group   | summers   | gap_share   |
|:-------------|:----------|:------------|
| older        | 618,681   | 0.4%        |
| recent       | 349,754   | 0.7%        |

**By summer**

| summer_year   | summers   | all   | older   | recent   |
|:--------------|:----------|:------|:--------|:---------|
| 1,997         | 2,566     | 0.0%  | 0.0%    |          |
| 1,998         | 5,729     | 0.0%  | 0.0%    |          |
| 1,999         | 7,621     | 3.2%  | 3.2%    |          |
| 2,000         | 9,689     | 0.9%  | 0.9%    |          |
| 2,001         | 9,689     | 0.0%  | 0.0%    |          |
| 2,002         | 18,949    | 0.0%  | 0.0%    |          |
| 2,003         | 23,055    | 0.0%  | 0.0%    |          |
| 2,004         | 25,847    | 0.0%  | 0.0%    |          |
| 2,005         | 27,023    | 0.0%  | 0.0%    |          |
| 2,006         | 24,687    | 0.0%  | 0.0%    |          |
| 2,007         | 26,724    | 0.0%  | 0.0%    |          |
| 2,008         | 18,059    | 0.0%  | 0.0%    |          |
| 2,009         | 21,391    | 0.0%  | 0.0%    |          |
| 2,010         | 23,093    | 0.0%  | 0.0%    |          |
| 2,011         | 26,934    | 0.0%  | 0.0%    | 0.0%     |
| 2,012         | 39,673    | 2.1%  | 1.8%    | 2.8%     |
| 2,013         | 41,148    | 0.9%  | 1.5%    | 0.0%     |
| 2,014         | 48,724    | 0.4%  | 0.5%    | 0.3%     |
| 2,015         | 52,149    | 3.8%  | 2.4%    | 5.0%     |
| 2,016         | 51,831    | 0.8%  | 0.3%    | 1.3%     |
| 2,017         | 50,895    | 0.3%  | 0.0%    | 0.5%     |
| 2,018         | 39,439    | 0.0%  | 0.0%    | 0.0%     |
| 2,019         | 51,177    | 0.0%  | 0.1%    | 0.0%     |
| 2,020         | 41,724    | 0.0%  | 0.0%    | 0.0%     |
| 2,021         | 48,062    | 0.9%  | 1.0%    | 0.8%     |
| 2,022         | 47,606    | 0.1%  | 0.2%    | 0.0%     |
| 2,023         | 47,452    | 0.0%  | 0.0%    | 0.0%     |
| 2,024         | 46,894    | 0.0%  | 0.0%    | 0.0%     |
| 2,025         | 45,408    | 0.0%  | 0.0%    | 0.0%     |
| 2,026         | 45,197    | 0.0%  | 0.0%    | 0.0%     |

**By fire**

| fire_group   | fire_name                           | summers   | gap_share   |
|:-------------|:------------------------------------|:----------|:------------|
| older        | AMERICAN RIVER COMPLEX (GOVERNMENT) | 40,669    | 0.0%        |
| older        | BULL                                | 24,585    | 0.0%        |
| older        | CORRAL                              | 23,837    | 0.0%        |
| older        | COYOTE                              | 30,260    | 0.8%        |
| older        | CUB COMPLEX (CUB)                   | 43,072    | 0.0%        |
| older        | HAT CREEK COMPLEX (SUGARLOAF)       | 34,838    | 0.0%        |
| older        | HONEYDEW                            | 55,510    | 2.3%        |
| older        | KNIGHT                              | 44,442    | 0.0%        |
| older        | LA BREA                             | 31,848    | 0.2%        |
| older        | LIME COMPLEX (LIME)                 | 40,906    | 0.1%        |
| older        | MILLARD                             | 19,024    | 1.9%        |
| older        | PINE                                | 31,962    | 0.0%        |
| older        | POWER                               | 42,860    | 0.0%        |
| older        | RICO                                | 32,476    | 0.1%        |
| older        | SHEEP COMPLEX                       | 34,692    | 0.2%        |
| older        | WALKER                              | 34,317    | 0.0%        |
| older        | WILLIAMS                            | 37,855    | 0.0%        |
| older        | WITCH                               | 15,528    | 0.8%        |
| recent       | ALAMO                               | 12,540    | 0.0%        |
| recent       | APPLE                               | 13,974    | 5.8%        |
| recent       | BOBCAT                              | 14,519    | 0.0%        |
| recent       | CARR                                | 24,278    | 0.3%        |
| recent       | CASTLE                              | 17,404    | 0.0%        |
| recent       | COUNTY                              | 15,797    | 0.0%        |
| recent       | CREEK                               | 17,254    | 1.1%        |
| recent       | DELTA                               | 26,457    | 0.0%        |
| recent       | DONNELL                             | 23,539    | 0.2%        |
| recent       | EL DORADO                           | 19,608    | 5.8%        |
| recent       | FERGUSON                            | 25,984    | 0.0%        |
| recent       | HIRZ                                | 27,383    | 0.5%        |
| recent       | HOLY                                | 16,447    | 0.0%        |
| recent       | LAKE                                | 14,029    | 0.0%        |
| recent       | NORTH COMPLEX                       | 22,054    | 0.0%        |
| recent       | RANCH                               | 20,433    | 0.3%        |
| recent       | RED SALMON COMPLEX                  | 21,250    | 0.0%        |
| recent       | THOMAS                              | 16,804    | 0.6%        |

## Control-years left out of the control trend (index at or below 0)

Kept controls' valid, natural summers can't be logged when the index is at or below 0, so they are left out of that index's trend fit. In all, 2,117 of 418,170 control-summers (0.51%) for NBR and 9 for NDVI. Fires with any:

| fire_group   | fire_name                     | control_summers   | nbr_at_or_below_0   | ndvi_at_or_below_0   | nbr_share   |
|:-------------|:------------------------------|:------------------|:--------------------|:---------------------|:------------|
| older        | BULL                          | 13,705            | 58                  | 0                    | 0.42%       |
| older        | CORRAL                        | 6,649             | 42                  | 0                    | 0.63%       |
| older        | COYOTE                        | 10,078            | 126                 | 0                    | 1.25%       |
| older        | HAT CREEK COMPLEX (SUGARLOAF) | 17,069            | 10                  | 0                    | 0.06%       |
| older        | HONEYDEW                      | 26,558            | 34                  | 0                    | 0.13%       |
| older        | KNIGHT                        | 21,676            | 2                   | 0                    | 0.01%       |
| older        | LA BREA                       | 12,946            | 417                 | 0                    | 3.22%       |
| older        | LIME COMPLEX (LIME)           | 19,388            | 4                   | 0                    | 0.02%       |
| older        | MILLARD                       | 5,710             | 12                  | 0                    | 0.21%       |
| older        | PINE                          | 10,712            | 179                 | 0                    | 1.67%       |
| older        | POWER                         | 23,002            | 1                   | 0                    | 0.00%       |
| older        | RICO                          | 13,848            | 663                 | 0                    | 4.79%       |
| older        | SHEEP COMPLEX                 | 13,669            | 2                   | 2                    | 0.01%       |
| older        | WALKER                        | 13,803            | 233                 | 0                    | 1.69%       |
| older        | WILLIAMS                      | 11,271            | 21                  | 0                    | 0.19%       |
| older        | WITCH                         | 6,413             | 78                  | 0                    | 1.22%       |
| recent       | ALAMO                         | 3,764             | 9                   | 0                    | 0.24%       |
| recent       | APPLE                         | 5,166             | 4                   | 0                    | 0.08%       |
| recent       | BOBCAT                        | 5,583             | 6                   | 0                    | 0.11%       |
| recent       | CARR                          | 11,447            | 1                   | 0                    | 0.01%       |
| recent       | CASTLE                        | 7,410             | 3                   | 0                    | 0.04%       |
| recent       | COUNTY                        | 7,425             | 99                  | 0                    | 1.33%       |
| recent       | CREEK                         | 7,208             | 2                   | 2                    | 0.03%       |
| recent       | DELTA                         | 12,859            | 1                   | 0                    | 0.01%       |
| recent       | DONNELL                       | 10,635            | 0                   | 3                    | 0.00%       |
| recent       | EL DORADO                     | 8,667             | 20                  | 0                    | 0.23%       |
| recent       | HIRZ                          | 13,356            | 1                   | 0                    | 0.01%       |
| recent       | HOLY                          | 6,308             | 7                   | 0                    | 0.11%       |
| recent       | LAKE                          | 5,168             | 13                  | 0                    | 0.25%       |
| recent       | NORTH COMPLEX                 | 10,615            | 2                   | 0                    | 0.02%       |
| recent       | RANCH                         | 8,137             | 42                  | 0                    | 0.52%       |
| recent       | THOMAS                        | 6,142             | 25                  | 2                    | 0.41%       |

## Thresholds by years-since-fire bin

Per bin: each fire's weighted 10th percentile of control RI (tau_f), partially pooled toward its vegetation group's pool in that bin (tau_pool, the weighted 10th percentile of the group's control RI; decided after the Day 3 methods check). `sigma2_between` is one value per bin, from each fire's distance to its group's mean tau_f (n - 2). `single_median` is the median of Part B's one pooled threshold per fire (int_thresholds, pooled the same way), kept as the comparison. A fire with no control-summers in a bin has no row for it (recent fires stop at 6-10).

| idx   | bin   | veg_group   | fires   | median_tau_f   | median_tau_pooled   | tau_pool   | sigma2_between   | min_w_f   | max_w_f   | min_controls   | single_median   |
|:------|:------|:------------|:--------|:---------------|:--------------------|:-----------|:-----------------|:----------|:----------|:---------------|:----------------|
| nbr   | 1-5   | forest      | 19      | 0.913          | 0.913               | 0.912      | 0.02052          | 0.981     | 1.000     | 285            | 0.901           |
| nbr   | 1-5   | shrubland   | 17      | 0.740          | 0.740               | 0.715      | 0.02052          | 0.391     | 0.995     | 251            | 0.702           |
| nbr   | 6-10  | forest      | 19      | 0.894          | 0.894               | 0.897      | 0.02852          | 0.978     | 1.000     | 281            | 0.901           |
| nbr   | 6-10  | shrubland   | 17      | 0.680          | 0.679               | 0.634      | 0.02852          | 0.635     | 0.997     | 251            | 0.702           |
| nbr   | 11-15 | forest      | 9       | 0.907          | 0.906               | 0.891      | 0.00752          | 0.337     | 0.999     | 281            | 0.901           |
| nbr   | 11-15 | shrubland   | 9       | 0.635          | 0.631               | 0.623      | 0.00752          | 0.323     | 0.931     | 181            | 0.702           |
| nbr   | 16+   | forest      | 9       | 0.864          | 0.864               | 0.890      | 0.01253          | 0.504     | 0.999     | 262            | 0.901           |
| nbr   | 16+   | shrubland   | 9       | 0.650          | 0.649               | 0.636      | 0.01253          | 0.435     | 0.960     | 114            | 0.702           |
| ndvi  | 1-5   | forest      | 19      | 0.958          | 0.958               | 0.959      | 0.00017          | 0.402     | 0.986     | 285            | 0.953           |
| ndvi  | 1-5   | shrubland   | 17      | 0.930          | 0.930               | 0.931      | 0.00017          | 0.623     | 0.938     | 251            | 0.915           |
| ndvi  | 6-10  | forest      | 19      | 0.948          | 0.948               | 0.951      | 0.00024          | 0.662     | 0.995     | 281            | 0.953           |
| ndvi  | 6-10  | shrubland   | 17      | 0.911          | 0.912               | 0.912      | 0.00024          | 0.517     | 0.971     | 251            | 0.915           |
| ndvi  | 11-15 | forest      | 9       | 0.943          | 0.943               | 0.944      | 0.00019          | 0.092     | 0.938     | 281            | 0.953           |
| ndvi  | 11-15 | shrubland   | 9       | 0.905          | 0.904               | 0.901      | 0.00019          | 0.247     | 0.908     | 181            | 0.915           |
| ndvi  | 16+   | forest      | 9       | 0.939          | 0.940               | 0.943      | 0.00028          | 0.246     | 0.952     | 262            | 0.953           |
| ndvi  | 16+   | shrubland   | 9       | 0.902          | 0.902               | 0.901      | 0.00028          | 0.356     | 0.911     | 114            | 0.915           |

**Fire-bins with fewer than 30 controls**

None.

## Recovery outcomes and censoring

Kept burned points. Recovery is ruled out in an observed summer below its threshold or followed by an observed summer below its own, and in a gap summer only when the next observed summer is below its threshold; E is the earliest summer where it isn't (Day 3 review). `exact`: recovered with a known year (E is the recovery year). `interval`: recovered between E, a gap summer, and the recovery year. `right_*`: not recovered, right-censored at E - 1, by reason: `gap` when E is a gap summer, else whatever ended the natural record, else end_of_data. Rows of each table sum to 100%.

**By index and severity**

| idx   | severity_class   | severity_label   | points   | exact   | interval   | right_end_of_data   | right_reburn   | right_management   | right_gap   |
|:------|:-----------------|:-----------------|:---------|:--------|:-----------|:--------------------|:---------------|:-------------------|:------------|
| nbr   | 1                | unburned to low  | 6,176    | 73.7%   | 0.2%       | 21.0%               | 3.7%           | 1.4%               | 0.0%        |
| nbr   | 2                | low              | 7,061    | 51.4%   | 0.1%       | 41.7%               | 4.5%           | 2.3%               | 0.0%        |
| nbr   | 3                | moderate         | 8,138    | 43.7%   | 0.3%       | 48.6%               | 3.8%           | 3.6%               | 0.0%        |
| nbr   | 4                | high             | 8,774    | 40.5%   | 0.4%       | 50.9%               | 2.8%           | 5.4%               | 0.0%        |
| ndvi  | 1                | unburned to low  | 6,176    | 71.7%   | 0.2%       | 22.5%               | 4.1%           | 1.4%               | 0.0%        |
| ndvi  | 2                | low              | 7,061    | 44.2%   | 0.1%       | 48.3%               | 5.0%           | 2.3%               | 0.0%        |
| ndvi  | 3                | moderate         | 8,138    | 35.3%   | 0.3%       | 56.6%               | 4.1%           | 3.7%               | 0.1%        |
| ndvi  | 4                | high             | 8,774    | 35.2%   | 0.3%       | 56.0%               | 3.0%           | 5.5%               | 0.0%        |

**By index and fire group**

| idx   | fire_group   | points   | exact   | interval   | right_end_of_data   | right_reburn   | right_management   | right_gap   |
|:------|:-------------|:---------|:--------|:-----------|:--------------------|:---------------|:-------------------|:------------|
| nbr   | older        | 14,790   | 71.7%   | 0.5%       | 20.9%               | 1.5%           | 5.4%               | 0.0%        |
| nbr   | recent       | 15,359   | 30.5%   | 0.0%       | 62.3%               | 5.7%           | 1.5%               | 0.0%        |
| ndvi  | older        | 14,790   | 65.0%   | 0.4%       | 27.0%               | 2.1%           | 5.4%               | 0.0%        |
| ndvi  | recent       | 15,359   | 25.3%   | 0.1%       | 67.2%               | 5.8%           | 1.5%               | 0.0%        |

**By fire (NBR)**, with the share of points with no observed year-3 summer

| fire_group   | fire_name                           | points   | no_observed_y3   | exact   | interval   | right_end_of_data   | right_reburn   | right_management   | right_gap   |
|:-------------|:------------------------------------|:---------|:-----------------|:--------|:-----------|:--------------------|:---------------|:-------------------|:------------|
| older        | AMERICAN RIVER COMPLEX (GOVERNMENT) | 997      | 13.0%            | 40.6%   | 0.0%       | 41.8%               | 2.8%           | 14.7%              | 0.0%        |
| older        | BULL                                | 497      | 0.0%             | 80.1%   | 0.0%       | 19.7%               | 0.2%           | 0.0%               | 0.0%        |
| older        | CORRAL                              | 817      | 17.7%            | 49.3%   | 0.0%       | 32.9%               | 0.0%           | 17.7%              | 0.0%        |
| older        | COYOTE                              | 693      | 0.0%             | 97.1%   | 0.0%       | 2.9%                | 0.0%           | 0.0%               | 0.0%        |
| older        | CUB COMPLEX (CUB)                   | 991      | 1.2%             | 51.7%   | 0.0%       | 47.0%               | 0.0%           | 1.3%               | 0.0%        |
| older        | HAT CREEK COMPLEX (SUGARLOAF)       | 859      | 10.8%            | 54.1%   | 0.0%       | 31.1%               | 0.7%           | 14.1%              | 0.0%        |
| older        | HONEYDEW                            | 987      | 0.0%             | 48.3%   | 3.2%       | 48.2%               | 0.0%           | 0.0%               | 0.2%        |
| older        | KNIGHT                              | 998      | 0.8%             | 82.6%   | 0.0%       | 17.0%               | 0.2%           | 0.2%               | 0.0%        |
| older        | LA BREA                             | 829      | 5.5%             | 95.1%   | 1.1%       | 3.6%                | 0.1%           | 0.1%               | 0.0%        |
| older        | LIME COMPLEX (LIME)                 | 954      | 6.7%             | 50.3%   | 0.1%       | 40.9%               | 1.4%           | 7.3%               | 0.0%        |
| older        | MILLARD                             | 518      | 0.0%             | 89.4%   | 3.7%       | 4.2%                | 2.3%           | 0.0%               | 0.4%        |
| older        | PINE                                | 764      | 0.0%             | 97.9%   | 0.0%       | 2.0%                | 0.1%           | 0.0%               | 0.0%        |
| older        | POWER                               | 966      | 26.9%            | 54.8%   | 0.0%       | 12.3%               | 3.2%           | 29.7%              | 0.0%        |
| older        | RICO                                | 716      | 0.0%             | 100.0%  | 0.0%       | 0.0%                | 0.0%           | 0.0%               | 0.0%        |
| older        | SHEEP COMPLEX                       | 965      | 0.1%             | 68.0%   | 0.3%       | 30.6%               | 0.9%           | 0.2%               | 0.0%        |
| older        | WALKER                              | 895      | 0.0%             | 95.5%   | 0.0%       | 0.8%                | 3.7%           | 0.0%               | 0.0%        |
| older        | WILLIAMS                            | 976      | 7.3%             | 90.0%   | 0.0%       | 0.4%                | 9.1%           | 0.5%               | 0.0%        |
| older        | WITCH                               | 368      | 0.5%             | 92.1%   | 1.9%       | 5.4%                | 0.0%           | 0.5%               | 0.0%        |
| recent       | ALAMO                               | 585      | 0.0%             | 76.9%   | 0.0%       | 23.1%               | 0.0%           | 0.0%               | 0.0%        |
| recent       | APPLE                               | 714      | 0.4%             | 15.8%   | 0.3%       | 83.3%               | 0.4%           | 0.0%               | 0.1%        |
| recent       | BOBCAT                              | 746      | 0.3%             | 17.7%   | 0.0%       | 81.9%               | 0.0%           | 0.4%               | 0.0%        |
| recent       | CARR                                | 921      | 0.9%             | 34.7%   | 0.0%       | 62.6%               | 2.2%           | 0.4%               | 0.0%        |
| recent       | CASTLE                              | 854      | 4.4%             | 30.2%   | 0.0%       | 61.0%               | 3.4%           | 5.4%               | 0.0%        |
| recent       | COUNTY                              | 933      | 71.8%            | 26.8%   | 0.0%       | 1.4%                | 71.8%          | 0.0%               | 0.0%        |
| recent       | CREEK                               | 830      | 1.6%             | 24.5%   | 0.2%       | 72.2%               | 0.6%           | 2.5%               | 0.0%        |
| recent       | DELTA                               | 981      | 2.2%             | 21.5%   | 0.0%       | 76.0%               | 2.2%           | 0.2%               | 0.0%        |
| recent       | DONNELL                             | 945      | 5.2%             | 19.6%   | 0.0%       | 75.0%               | 0.2%           | 5.2%               | 0.0%        |
| recent       | EL DORADO                           | 871      | 0.0%             | 9.3%    | 0.0%       | 90.7%               | 0.0%           | 0.0%               | 0.0%        |
| recent       | FERGUSON                            | 965      | 1.9%             | 49.5%   | 0.0%       | 44.4%               | 4.9%           | 1.2%               | 0.0%        |
| recent       | HIRZ                                | 996      | 0.5%             | 30.5%   | 0.0%       | 69.0%               | 0.5%           | 0.0%               | 0.0%        |
| recent       | HOLY                                | 748      | 0.1%             | 53.2%   | 0.0%       | 39.0%               | 7.5%           | 0.3%               | 0.0%        |
| recent       | LAKE                                | 752      | 3.2%             | 21.0%   | 0.0%       | 74.2%               | 0.0%           | 4.8%               | 0.0%        |
| recent       | NORTH COMPLEX                       | 965      | 2.3%             | 18.9%   | 0.0%       | 77.8%               | 0.6%           | 2.7%               | 0.0%        |
| recent       | RANCH                               | 882      | 0.8%             | 58.2%   | 0.0%       | 40.6%               | 0.2%           | 1.0%               | 0.0%        |
| recent       | RED SALMON COMPLEX                  | 960      | 0.3%             | 11.9%   | 0.0%       | 86.6%               | 0.3%           | 1.2%               | 0.0%        |
| recent       | THOMAS                              | 711      | 0.3%             | 47.1%   | 0.0%       | 51.9%               | 0.0%           | 1.0%               | 0.0%        |

## Year-15 status, older fires

Points of recent fires are all `too_recent`. `spans_15`: the recovery interval [E, R] has E <= 15 < R. `censored_before_15`: not recovered and censored before year 15, by reburn, management or a gap (or rarely at the end of the data, when no summer after year 15 is observed).

| year15_status       | nbr   | ndvi   |
|:--------------------|:------|:-------|
| censored_before_15  | 1,015 | 1,074  |
| not_recovered_by_15 | 3,830 | 5,152  |
| recovered_by_15     | 9,942 | 8,561  |
| spans_15            | 3     | 3      |

## Burned points with no observed year-3 summer

Year 3 is unobserved when it is a gap or comes after the natural record ended.

| fire_group   | burned_points   | no_observed_y3   | gap_in_y3   | record_ended_before_y3   |
|:-------------|:----------------|:-----------------|:------------|:-------------------------|
| older        | 14,790          | 5.6%             | 0.3%        | 5.3%                     |
| recent       | 15,359          | 5.8%             | 0.0%        | 5.8%                     |
| all          | 30,149          | 5.7%             | 0.2%        | 5.5%                     |

## Disturbance flags (robustness input only)

Kept points flagged after year 2 for an NBR recovery-index drop of at least 0.2 that stays down the next observed summer while the fire's control trend moves less than 0.05. The main marts don't censor on it.

| fire_group   | veg_group   | point_type   | kept_points   | flagged   | median_flag_year   |
|:-------------|:------------|:-------------|:--------------|:----------|:-------------------|
| all          |             | burned       | 30,149        | 5.5%      | 9.0                |
| all          |             | control      | 24,940        | 6.9%      | 7.0                |
| older        | forest      | burned       | 8,534         | 4.4%      | 9.0                |
| older        | forest      | control      | 7,813         | 6.8%      | 8.0                |
| older        | shrubland   | burned       | 6,256         | 17.5%     | 13.0               |
| older        | shrubland   | control      | 4,662         | 16.3%     | 9.0                |
| recent       | forest      | burned       | 9,288         | 1.8%      | 4.0                |
| recent       | forest      | control      | 8,547         | 3.7%      | 5.0                |
| recent       | shrubland   | burned       | 6,071         | 0.5%      | 7.0                |
| recent       | shrubland   | control      | 3,918         | 2.7%      | 7.0                |

## Recovery under one threshold per fire (comparison)

The same 2-summer rule run against Part B's single pooled threshold per fire (int_thresholds) in every year instead of the binned thresholds. `changed_status`: recovered under one version and not the other.

| idx   | fire_group   | burned_points   | recovered_binned_only   | recovered_single_only   | both_other_year   | year15_status_changed   | changed_status   | changed_share   |
|:------|:-------------|:----------------|:------------------------|:------------------------|:------------------|:------------------------|:-----------------|:----------------|
| nbr   | all          | 30,149          | 837                     | 147                     | 3,273             | 599                     | 984              | 3.3%            |
| nbr   | older        | 14,790          | 638                     | 76                      | 2,889             | 599                     | 714              | 4.8%            |
| nbr   | recent       | 15,359          | 199                     | 71                      | 384               | 0                       | 270              | 1.8%            |
| ndvi  | all          | 30,149          | 733                     | 127                     | 2,835             | 611                     | 860              | 2.9%            |
| ndvi  | older        | 14,790          | 576                     | 64                      | 2,526             | 611                     | 640              | 4.3%            |
| ndvi  | recent       | 15,359          | 157                     | 63                      | 309               | 0                       | 220              | 1.4%            |
