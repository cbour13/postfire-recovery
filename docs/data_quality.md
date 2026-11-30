# Data quality report

Written by `sql/build_data_quality.py` from `data/warehouse.duckdb`; `run_sql.py` rebuilds it after every SQL test passes. Do not edit by hand. The last summer in the data is 2026. Shares of points are plain counts, not area-weighted.

## Rows at each layer

Every table in the warehouse.

| layer        | table                      | rows      |
|:-------------|:---------------------------|:----------|
| Raw          | raw_class_areas            | 144       |
| Raw          | raw_correction_switches    | 1         |
| Raw          | raw_facts_codes            | 106       |
| Raw          | raw_fires_list             | 36        |
| Raw          | raw_fires_table            | 36        |
| Raw          | raw_nbr_calibration        | 1         |
| Raw          | raw_point_ownership        | 72,000    |
| Raw          | raw_point_summer           | 1,528,000 |
| Raw          | raw_point_summer_corrected | 2,303,320 |
| Raw          | raw_points                 | 72,000    |
| Raw          | raw_sampling_area_summary  | 36        |
| Raw          | raw_weather                | 473,364   |
| Staging      | stg_fires                  | 36        |
| Staging      | stg_point_screen           | 72,000    |
| Staging      | stg_point_summer           | 1,528,000 |
| Staging      | stg_points                 | 72,000    |
| Staging      | stg_weather_daily          | 473,364   |
| Staging      | stg_weather_water_year     | 1,296     |
| Intermediate | int_balance                | 180       |
| Intermediate | int_block_size             | 20        |
| Intermediate | int_control_trend          | 1,384     |
| Intermediate | int_control_weights        | 24,439    |
| Intermediate | int_disturbance_flags      | 54,087    |
| Intermediate | int_point_year_judged      | 1,404,196 |
| Intermediate | int_point_year_ri          | 940,266   |
| Intermediate | int_recovery               | 59,296    |
| Intermediate | int_recovery_single        | 59,296    |
| Intermediate | int_ri_nbr_change          | 940,266   |
| Intermediate | int_thresholds             | 72        |
| Intermediate | int_thresholds_binned      | 216       |
| Intermediate | int_year_bins              | 4         |
| Marts        | mart_fire_summary          | 36        |
| Marts        | mart_point_recovery        | 29,648    |
| Marts        | mart_point_year            | 1,026,620 |

## Points dropped, and why

Each point gets the first screen it fails (stg_point_screen). A point dropped from one index is dropped from both. Reasons: `baseline_incomplete` (fewer than 3 valid baseline summers), `baseline_nonpositive_*` (a baseline summer at or below 0), `low_nbr` / `low_ndvi` (6-summer pre-fire mean NBR below 0.1 or NDVI below 0.2), `developed_or_farm` (NLCD 21 to 24, 81, 82), `private_forest` (a forest-fire point outside the public land ownership layer: the rule the sampling areas used, applied to the points after the review of the built data).

| reason                    | burned   | burned share   | control   | control share   |
|:--------------------------|:---------|:---------------|:----------|:----------------|
| kept                      | 29,648   | 82.4%          | 24,439    | 67.9%           |
| baseline_incomplete       | 40       | 0.1%           | 501       | 1.4%            |
| baseline_nonpositive_nbr  | 3,699    | 10.3%          | 5,732     | 15.9%           |
| baseline_nonpositive_ndvi | 0        | 0.0%           | 26        | 0.1%            |
| developed_or_farm         | 724      | 2.0%           | 2,724     | 7.6%            |
| low_nbr                   | 1,785    | 5.0%           | 2,364     | 6.6%            |
| low_ndvi                  | 103      | 0.3%           | 214       | 0.6%            |
| private_forest            | 1        | 0.0%           | 0         | 0.0%            |

**By vegetation group and fire group, burned points**

| fire_group   | veg_group   | sampled   | kept   | dropped share   | baseline_incomplete   | baseline_nonpositive_nbr   | baseline_nonpositive_ndvi   | developed_or_farm   | low_nbr   | low_ndvi   | private_forest   |
|:-------------|:------------|:----------|:-------|:----------------|:----------------------|:---------------------------|:----------------------------|:--------------------|:----------|:-----------|:-----------------|
| older        | forest      | 9,000     | 8,465  | 5.9%            | 0                     | 232                        | 0                           | 104                 | 191       | 7          | 1                |
| older        | shrubland   | 9,000     | 5,844  | 35.1%           | 0                     | 2,090                      | 0                           | 244                 | 771       | 51         | 0                |
| recent       | forest      | 10,000    | 9,282  | 7.2%            | 12                    | 229                        | 0                           | 125                 | 339       | 13         | 0                |
| recent       | shrubland   | 8,000     | 6,057  | 24.3%           | 28                    | 1,148                      | 0                           | 251                 | 484       | 32         | 0                |

**By vegetation group and fire group, control points**

| fire_group   | veg_group   | sampled   | kept   | dropped share   | baseline_incomplete   | baseline_nonpositive_nbr   | baseline_nonpositive_ndvi   | developed_or_farm   | low_nbr   | low_ndvi   | private_forest   |
|:-------------|:------------|:----------|:-------|:----------------|:----------------------|:---------------------------|:----------------------------|:--------------------|:----------|:-----------|:-----------------|
| older        | forest      | 9,000     | 7,684  | 14.6%           | 0                     | 833                        | 0                           | 128                 | 351       | 4          | 0                |
| older        | shrubland   | 9,000     | 4,314  | 52.1%           | 1                     | 2,799                      | 0                           | 1,093               | 712       | 81         | 0                |
| recent       | forest      | 10,000    | 8,536  | 14.6%           | 454                   | 230                        | 26                          | 226                 | 467       | 61         | 0                |
| recent       | shrubland   | 8,000     | 3,905  | 51.2%           | 46                    | 1,870                      | 0                           | 1,277               | 834       | 68         | 0                |

**By fire, burned points**

| fire_group   | veg_group   | fire_name                           | sampled   | kept   | dropped share   | baseline_incomplete   | baseline_nonpositive_nbr   | baseline_nonpositive_ndvi   | developed_or_farm   | low_nbr   | low_ndvi   | private_forest   |
|:-------------|:------------|:------------------------------------|:----------|:-------|:----------------|:----------------------|:---------------------------|:----------------------------|:--------------------|:----------|:-----------|:-----------------|
| older        | forest      | AMERICAN RIVER COMPLEX (GOVERNMENT) | 1,000     | 995    | 0.5%            | 0                     | 0                          | 0                           | 2                   | 3         | 0          | 0                |
| older        | forest      | CORRAL                              | 1,000     | 782    | 21.8%           | 0                     | 116                        | 0                           | 0                   | 102       | 0          | 0                |
| older        | forest      | CUB COMPLEX (CUB)                   | 1,000     | 988    | 1.2%            | 0                     | 0                          | 0                           | 7                   | 2         | 3          | 0                |
| older        | forest      | HAT CREEK COMPLEX (SUGARLOAF)       | 1,000     | 841    | 15.9%           | 0                     | 80                         | 0                           | 33                  | 46        | 0          | 0                |
| older        | forest      | HONEYDEW                            | 1,000     | 984    | 1.6%            | 0                     | 1                          | 0                           | 5                   | 6         | 4          | 0                |
| older        | forest      | KNIGHT                              | 1,000     | 998    | 0.2%            | 0                     | 0                          | 0                           | 0                   | 1         | 0          | 1                |
| older        | forest      | LIME COMPLEX (LIME)                 | 1,000     | 954    | 4.6%            | 0                     | 1                          | 0                           | 44                  | 1         | 0          | 0                |
| older        | forest      | POWER                               | 1,000     | 963    | 3.7%            | 0                     | 23                         | 0                           | 0                   | 14        | 0          | 0                |
| older        | forest      | SHEEP COMPLEX                       | 1,000     | 960    | 4.0%            | 0                     | 11                         | 0                           | 13                  | 16        | 0          | 0                |
| older        | shrubland   | BULL                                | 1,000     | 440    | 56.0%           | 0                     | 364                        | 0                           | 20                  | 170       | 6          | 0                |
| older        | shrubland   | COYOTE                              | 1,000     | 586    | 41.4%           | 0                     | 309                        | 0                           | 15                  | 90        | 0          | 0                |
| older        | shrubland   | LA BREA                             | 1,000     | 784    | 21.6%           | 0                     | 202                        | 0                           | 7                   | 7         | 0          | 0                |
| older        | shrubland   | MILLARD                             | 1,000     | 481    | 51.9%           | 0                     | 240                        | 0                           | 11                  | 225       | 43         | 0                |
| older        | shrubland   | PINE                                | 1,000     | 730    | 27.0%           | 0                     | 238                        | 0                           | 14                  | 16        | 2          | 0                |
| older        | shrubland   | RICO                                | 1,000     | 643    | 35.7%           | 0                     | 197                        | 0                           | 1                   | 159       | 0          | 0                |
| older        | shrubland   | WALKER                              | 1,000     | 879    | 12.1%           | 0                     | 47                         | 0                           | 52                  | 22        | 0          | 0                |
| older        | shrubland   | WILLIAMS                            | 1,000     | 969    | 3.1%            | 0                     | 14                         | 0                           | 15                  | 2         | 0          | 0                |
| older        | shrubland   | WITCH                               | 1,000     | 332    | 66.8%           | 0                     | 479                        | 0                           | 109                 | 80        | 0          | 0                |
| recent       | forest      | CARR                                | 1,000     | 920    | 8.0%            | 7                     | 10                         | 0                           | 50                  | 13        | 0          | 0                |
| recent       | forest      | CASTLE                              | 1,000     | 854    | 14.6%           | 0                     | 33                         | 0                           | 5                   | 108       | 0          | 0                |
| recent       | forest      | CREEK                               | 1,000     | 830    | 17.0%           | 2                     | 84                         | 0                           | 5                   | 75        | 4          | 0                |
| recent       | forest      | DELTA                               | 1,000     | 981    | 1.9%            | 0                     | 2                          | 0                           | 10                  | 7         | 0          | 0                |
| recent       | forest      | DONNELL                             | 1,000     | 943    | 5.7%            | 0                     | 13                         | 0                           | 4                   | 39        | 1          | 0                |
| recent       | forest      | EL DORADO                           | 1,000     | 871    | 12.9%           | 3                     | 48                         | 0                           | 15                  | 58        | 5          | 0                |
| recent       | forest      | FERGUSON                            | 1,000     | 962    | 3.8%            | 0                     | 17                         | 0                           | 1                   | 20        | 0          | 0                |
| recent       | forest      | HIRZ                                | 1,000     | 996    | 0.4%            | 0                     | 1                          | 0                           | 1                   | 2         | 0          | 0                |
| recent       | forest      | NORTH COMPLEX                       | 1,000     | 965    | 3.5%            | 0                     | 17                         | 0                           | 4                   | 11        | 3          | 0                |
| recent       | forest      | RED SALMON COMPLEX                  | 1,000     | 960    | 4.0%            | 0                     | 4                          | 0                           | 30                  | 6         | 0          | 0                |
| recent       | shrubland   | ALAMO                               | 1,000     | 583    | 41.7%           | 0                     | 381                        | 0                           | 26                  | 10        | 0          | 0                |
| recent       | shrubland   | APPLE                               | 1,000     | 714    | 28.6%           | 9                     | 152                        | 0                           | 40                  | 77        | 8          | 0                |
| recent       | shrubland   | BOBCAT                              | 1,000     | 746    | 25.4%           | 0                     | 117                        | 0                           | 28                  | 97        | 12         | 0                |
| recent       | shrubland   | COUNTY                              | 1,000     | 932    | 6.8%            | 0                     | 17                         | 0                           | 6                   | 41        | 4          | 0                |
| recent       | shrubland   | HOLY                                | 1,000     | 740    | 26.0%           | 0                     | 130                        | 0                           | 54                  | 73        | 3          | 0                |
| recent       | shrubland   | LAKE                                | 1,000     | 752    | 24.8%           | 0                     | 77                         | 0                           | 30                  | 138       | 3          | 0                |
| recent       | shrubland   | RANCH                               | 1,000     | 882    | 11.8%           | 0                     | 63                         | 0                           | 38                  | 15        | 2          | 0                |
| recent       | shrubland   | THOMAS                              | 1,000     | 708    | 29.2%           | 19                    | 211                        | 0                           | 29                  | 33        | 0          | 0                |

**By fire, control points**

| fire_group   | veg_group   | fire_name                           | sampled   | kept   | dropped share   | baseline_incomplete   | baseline_nonpositive_nbr   | baseline_nonpositive_ndvi   | developed_or_farm   | low_nbr   | low_ndvi   | private_forest   |
|:-------------|:------------|:------------------------------------|:----------|:-------|:----------------|:----------------------|:---------------------------|:----------------------------|:--------------------|:----------|:-----------|:-----------------|
| older        | forest      | AMERICAN RIVER COMPLEX (GOVERNMENT) | 1,000     | 967    | 3.3%            | 0                     | 16                         | 0                           | 4                   | 13        | 0          | 0                |
| older        | forest      | CORRAL                              | 1,000     | 248    | 75.2%           | 0                     | 628                        | 0                           | 0                   | 124       | 0          | 0                |
| older        | forest      | CUB COMPLEX (CUB)                   | 1,000     | 987    | 1.3%            | 0                     | 1                          | 0                           | 8                   | 3         | 1          | 0                |
| older        | forest      | HAT CREEK COMPLEX (SUGARLOAF)       | 1,000     | 841    | 15.9%           | 0                     | 63                         | 0                           | 7                   | 88        | 1          | 0                |
| older        | forest      | HONEYDEW                            | 1,000     | 947    | 5.3%            | 0                     | 18                         | 0                           | 29                  | 6         | 0          | 0                |
| older        | forest      | KNIGHT                              | 1,000     | 979    | 2.1%            | 0                     | 8                          | 0                           | 1                   | 11        | 1          | 0                |
| older        | forest      | LIME COMPLEX (LIME)                 | 1,000     | 919    | 8.1%            | 0                     | 0                          | 0                           | 71                  | 10        | 0          | 0                |
| older        | forest      | POWER                               | 1,000     | 912    | 8.8%            | 0                     | 42                         | 0                           | 6                   | 39        | 1          | 0                |
| older        | forest      | SHEEP COMPLEX                       | 1,000     | 884    | 11.6%           | 0                     | 57                         | 0                           | 2                   | 57        | 0          | 0                |
| older        | shrubland   | BULL                                | 1,000     | 745    | 25.5%           | 0                     | 121                        | 0                           | 16                  | 118       | 0          | 0                |
| older        | shrubland   | COYOTE                              | 1,000     | 322    | 67.8%           | 0                     | 603                        | 0                           | 20                  | 51        | 4          | 0                |
| older        | shrubland   | LA BREA                             | 1,000     | 559    | 44.1%           | 0                     | 401                        | 0                           | 23                  | 17        | 0          | 0                |
| older        | shrubland   | MILLARD                             | 1,000     | 280    | 72.0%           | 1                     | 501                        | 0                           | 81                  | 87        | 50         | 0                |
| older        | shrubland   | PINE                                | 1,000     | 437    | 56.3%           | 0                     | 509                        | 0                           | 42                  | 12        | 0          | 0                |
| older        | shrubland   | RICO                                | 1,000     | 456    | 54.4%           | 0                     | 258                        | 0                           | 8                   | 262       | 16         | 0                |
| older        | shrubland   | WALKER                              | 1,000     | 746    | 25.4%           | 0                     | 142                        | 0                           | 37                  | 73        | 2          | 0                |
| older        | shrubland   | WILLIAMS                            | 1,000     | 524    | 47.6%           | 0                     | 47                         | 0                           | 395                 | 29        | 5          | 0                |
| older        | shrubland   | WITCH                               | 1,000     | 245    | 75.5%           | 0                     | 217                        | 0                           | 471                 | 63        | 4          | 0                |
| recent       | forest      | CARR                                | 1,000     | 842    | 15.8%           | 114                   | 5                          | 0                           | 33                  | 4         | 2          | 0                |
| recent       | forest      | CASTLE                              | 1,000     | 670    | 33.0%           | 80                    | 71                         | 0                           | 2                   | 172       | 5          | 0                |
| recent       | forest      | CREEK                               | 1,000     | 623    | 37.7%           | 224                   | 45                         | 0                           | 4                   | 99        | 5          | 0                |
| recent       | forest      | DELTA                               | 1,000     | 948    | 5.2%            | 0                     | 6                          | 0                           | 39                  | 7         | 0          | 0                |
| recent       | forest      | DONNELL                             | 1,000     | 760    | 24.0%           | 17                    | 38                         | 26                          | 2                   | 117       | 40         | 0                |
| recent       | forest      | EL DORADO                           | 1,000     | 827    | 17.3%           | 19                    | 52                         | 0                           | 51                  | 46        | 5          | 0                |
| recent       | forest      | FERGUSON                            | 1,000     | 967    | 3.3%            | 0                     | 9                          | 0                           | 10                  | 14        | 0          | 0                |
| recent       | forest      | HIRZ                                | 1,000     | 991    | 0.9%            | 0                     | 0                          | 0                           | 8                   | 1         | 0          | 0                |
| recent       | forest      | NORTH COMPLEX                       | 1,000     | 974    | 2.6%            | 0                     | 4                          | 0                           | 16                  | 4         | 2          | 0                |
| recent       | forest      | RED SALMON COMPLEX                  | 1,000     | 934    | 6.6%            | 0                     | 0                          | 0                           | 61                  | 3         | 2          | 0                |
| recent       | shrubland   | ALAMO                               | 1,000     | 242    | 75.8%           | 0                     | 434                        | 0                           | 284                 | 40        | 0          | 0                |
| recent       | shrubland   | APPLE                               | 1,000     | 452    | 54.8%           | 29                    | 228                        | 0                           | 149                 | 124       | 18         | 0                |
| recent       | shrubland   | BOBCAT                              | 1,000     | 482    | 51.8%           | 0                     | 268                        | 0                           | 132                 | 103       | 15         | 0                |
| recent       | shrubland   | COUNTY                              | 1,000     | 718    | 28.2%           | 0                     | 29                         | 0                           | 187                 | 45        | 21         | 0                |
| recent       | shrubland   | HOLY                                | 1,000     | 478    | 52.2%           | 0                     | 303                        | 0                           | 158                 | 51        | 10         | 0                |
| recent       | shrubland   | LAKE                                | 1,000     | 433    | 56.7%           | 0                     | 242                        | 0                           | 24                  | 298       | 3          | 0                |
| recent       | shrubland   | RANCH                               | 1,000     | 685    | 31.5%           | 0                     | 152                        | 0                           | 93                  | 70        | 0          | 0                |
| recent       | shrubland   | THOMAS                              | 1,000     | 415    | 58.5%           | 17                    | 214                        | 0                           | 250                 | 103       | 1          | 0                |

## Valid summers behind the screening means

The 6-summer screening means (years -6 to -1) use the valid summers among the 6; a kept point always has its 3 baseline summers valid, so 3 to 6 count.

| valid_screening_summers   | kept_burned   | kept_controls   | share   |
|:--------------------------|:--------------|:----------------|:--------|
| 3                         | 2             | 1               | 0.0%    |
| 4                         | 273           | 135             | 0.8%    |
| 5                         | 981           | 875             | 3.4%    |
| 6                         | 28,392        | 23,428          | 95.8%   |

## Land ownership of kept points

From the CAL FIRE public land ownership layer (extract/point_ownership.py; added after the review of the built data). `private` is land outside the layer plus non-profit conservancies and trusts. Building the sampling areas removed land outside the layer from forest fires only, so the 168 private points kept in forest fires are all on non-profit land. Shares are within each fire vegetation group.

| fire_veg_group   | owner_group    | kept_burned   | kept_burned share   | kept_controls   | kept_controls share   |
|:-----------------|:---------------|:--------------|:--------------------|:----------------|:----------------------|
| forest           | forest_service | 15,260        | 86.0%               | 13,403          | 82.6%                 |
| forest           | other_federal  | 2,278         | 12.8%               | 2,605           | 16.1%                 |
| forest           | private        | 94            | 0.5%                | 74              | 0.5%                  |
| forest           | state_local    | 115           | 0.6%                | 138             | 0.9%                  |
| shrubland        | forest_service | 6,361         | 53.4%               | 4,188           | 51.0%                 |
| shrubland        | other_federal  | 1,230         | 10.3%               | 1,013           | 12.3%                 |
| shrubland        | private        | 3,605         | 30.3%               | 2,675           | 32.5%                 |
| shrubland        | state_local    | 705           | 5.9%                | 343             | 4.2%                  |

## Area removed before sampling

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
| older        | forest      | 9       | 7,684  | 248        | 337.0                | 100.0             |
| older        | shrubland   | 9       | 4,314  | 245        | 255.9                | 100.0             |
| recent       | forest      | 10      | 8,536  | 623        | 538.7                | 233.2             |
| recent       | shrubland   | 8       | 3,905  | 242        | 272.6                | 102.5             |
| all          |             | 36      | 24,439 | 242        | 328.1                | 100.0             |

| fire_group   | veg_group   | fire_name                           | sampled   | kept   | effective_n   | share_to_target   |
|:-------------|:------------|:------------------------------------|:----------|:-------|:--------------|:------------------|
| older        | forest      | AMERICAN RIVER COMPLEX (GOVERNMENT) | 1,000     | 967    | 775.0         | 1.000             |
| older        | forest      | CORRAL                              | 1,000     | 248    | 194.6         | 1.000             |
| older        | forest      | CUB COMPLEX (CUB)                   | 1,000     | 987    | 826.0         | 1.000             |
| older        | forest      | HAT CREEK COMPLEX (SUGARLOAF)       | 1,000     | 841    | 368.0         | 1.000             |
| older        | forest      | HONEYDEW                            | 1,000     | 947    | 213.9         | 1.000             |
| older        | forest      | KNIGHT                              | 1,000     | 979    | 100.0         | 0.834             |
| older        | forest      | LIME COMPLEX (LIME)                 | 1,000     | 919    | 359.6         | 1.000             |
| older        | forest      | POWER                               | 1,000     | 912    | 273.8         | 1.000             |
| older        | forest      | SHEEP COMPLEX                       | 1,000     | 884    | 337.0         | 1.000             |
| older        | shrubland   | BULL                                | 1,000     | 745    | 100.0         | 0.993             |
| older        | shrubland   | COYOTE                              | 1,000     | 322    | 212.0         | 1.000             |
| older        | shrubland   | LA BREA                             | 1,000     | 559    | 496.5         | 1.000             |
| older        | shrubland   | MILLARD                             | 1,000     | 280    | 100.0         | 0.878             |
| older        | shrubland   | PINE                                | 1,000     | 437    | 297.8         | 1.000             |
| older        | shrubland   | RICO                                | 1,000     | 456    | 387.5         | 1.000             |
| older        | shrubland   | WALKER                              | 1,000     | 746    | 255.9         | 1.000             |
| older        | shrubland   | WILLIAMS                            | 1,000     | 524    | 259.3         | 1.000             |
| older        | shrubland   | WITCH                               | 1,000     | 245    | 161.3         | 1.000             |
| recent       | forest      | CARR                                | 1,000     | 842    | 752.0         | 1.000             |
| recent       | forest      | CASTLE                              | 1,000     | 670    | 542.6         | 1.000             |
| recent       | forest      | CREEK                               | 1,000     | 623    | 508.6         | 1.000             |
| recent       | forest      | DELTA                               | 1,000     | 948    | 725.0         | 1.000             |
| recent       | forest      | DONNELL                             | 1,000     | 760    | 233.2         | 1.000             |
| recent       | forest      | EL DORADO                           | 1,000     | 827    | 369.7         | 1.000             |
| recent       | forest      | FERGUSON                            | 1,000     | 967    | 337.3         | 1.000             |
| recent       | forest      | HIRZ                                | 1,000     | 991    | 661.5         | 1.000             |
| recent       | forest      | NORTH COMPLEX                       | 1,000     | 974    | 599.9         | 1.000             |
| recent       | forest      | RED SALMON COMPLEX                  | 1,000     | 934    | 534.8         | 1.000             |
| recent       | shrubland   | ALAMO                               | 1,000     | 242    | 231.1         | 1.000             |
| recent       | shrubland   | APPLE                               | 1,000     | 452    | 319.3         | 1.000             |
| recent       | shrubland   | BOBCAT                              | 1,000     | 482    | 314.1         | 1.000             |
| recent       | shrubland   | COUNTY                              | 1,000     | 718    | 379.9         | 1.000             |
| recent       | shrubland   | HOLY                                | 1,000     | 478    | 230.8         | 1.000             |
| recent       | shrubland   | LAKE                                | 1,000     | 433    | 102.5         | 1.000             |
| recent       | shrubland   | RANCH                               | 1,000     | 685    | 474.5         | 1.000             |
| recent       | shrubland   | THOMAS                              | 1,000     | 415    | 197.0         | 1.000             |

## Control points inside another study fire's perimeter

1,251 controls (999 kept) lie inside a different study fire's perimeter; none lies inside its own. The sampling-area step (extract/prepare_sampling_areas.py) reported these overlapping pairs and changed no geometry. Inside an earlier fire: it burned more than 10 years before, which the ring rule allows. Inside a later fire: the control stays in the trend until that fire ends its natural record (`record_ended_by_it`; by the date rule of stg_points, an event on or before August 31 of a year ends the record after the previous summer, a later one after that year's summer), then drops out. The SQL test controls_outside_perimeters checks both.

| control_of   | inside_perimeter_of   | that_fire_is   | years_apart   | controls   | kept   | record_ended_by_it   |
|:-------------|:----------------------|:---------------|:--------------|:-----------|:-------|:---------------------|
| WALKER       | RANCH                 | later          | 10.1          | 282        | 215    | 282                  |
| PINE         | LAKE                  | later          | 16.1          | 251        | 226    | 251                  |
| LAKE         | PINE                  | earlier        | -16.1         | 235        | 141    | 0                    |
| APPLE        | MILLARD               | earlier        | -14.1         | 174        | 132    | 0                    |
| MILLARD      | APPLE                 | later          | 14.1          | 84         | 83     | 84                   |
| BOBCAT       | WILLIAMS              | earlier        | -18.0         | 74         | 70     | 0                    |
| LA BREA      | ALAMO                 | later          | 7.9           | 69         | 59     | 69                   |
| WILLIAMS     | BOBCAT                | later          | 18.0          | 48         | 47     | 48                   |
| RANCH        | WALKER                | earlier        | -10.1         | 34         | 26     | 0                    |

## Natural records ended by reburn or management

Kept points whose natural record ends before the last summer (2026). When a reburn and a management event end it in the same summer, the earlier date wins and ties count as management. `event_after_last_summer`: an event that would end the record only after the 2026 summer; the record is whole, so stg_points gives censor_reason `none` and the recovery rule end_of_data (set after the review of the built data). Events dated on or before the fire's ignition date are ignored (set after the same review): 1 sampled point(s), 0 of them kept.

| fire_group   | point_type   | kept_points   | ended_by_reburn   | ended_by_management   | event_after_last_summer   |
|:-------------|:-------------|:--------------|:------------------|:----------------------|:--------------------------|
| older        | burned       | 14,309        | 4.9%              | 6.2%                  | 5                         |
| older        | control      | 11,998        | 32.0%             | 6.2%                  | 28                        |
| recent       | burned       | 15,339        | 6.3%              | 1.7%                  | 15                        |
| recent       | control      | 12,441        | 17.6%             | 1.1%                  | 0                         |

## Gap summers (fewer than 3 clear scenes)

Share of kept points' natural summers in the pre-trend, baseline and post-fire periods with fewer than 3 clear scenes. Gaps are skipped, never filled. Many come from smoke, so they aren't random.

| fire_group   | summers   | gap_share   |
|:-------------|:----------|:------------|
| older        | 595,810   | 0.4%        |
| recent       | 349,157   | 0.7%        |

**By summer**

| summer_year   | summers   | all   | older   | recent   |
|:--------------|:----------|:------|:--------|:---------|
| 1,997         | 2,401     | 0.0%  | 0.0%    |          |
| 1,998         | 5,499     | 0.0%  | 0.0%    |          |
| 1,999         | 7,374     | 3.2%  | 3.2%    |          |
| 2,000         | 9,234     | 1.0%  | 1.0%    |          |
| 2,001         | 9,234     | 0.0%  | 0.0%    |          |
| 2,002         | 18,276    | 0.0%  | 0.0%    |          |
| 2,003         | 22,370    | 0.0%  | 0.0%    |          |
| 2,004         | 24,948    | 0.0%  | 0.0%    |          |
| 2,005         | 26,066    | 0.0%  | 0.0%    |          |
| 2,006         | 23,940    | 0.0%  | 0.0%    |          |
| 2,007         | 25,769    | 0.0%  | 0.0%    |          |
| 2,008         | 17,263    | 0.0%  | 0.0%    |          |
| 2,009         | 20,596    | 0.0%  | 0.0%    |          |
| 2,010         | 22,267    | 0.0%  | 0.0%    |          |
| 2,011         | 25,977    | 0.0%  | 0.0%    | 0.0%     |
| 2,012         | 38,686    | 2.2%  | 1.8%    | 2.8%     |
| 2,013         | 40,171    | 1.0%  | 1.6%    | 0.0%     |
| 2,014         | 47,757    | 0.4%  | 0.4%    | 0.3%     |
| 2,015         | 51,210    | 3.8%  | 2.4%    | 5.0%     |
| 2,016         | 50,894    | 0.9%  | 0.3%    | 1.3%     |
| 2,017         | 49,970    | 0.3%  | 0.0%    | 0.5%     |
| 2,018         | 38,552    | 0.0%  | 0.0%    | 0.0%     |
| 2,019         | 50,266    | 0.0%  | 0.1%    | 0.0%     |
| 2,020         | 40,820    | 0.0%  | 0.0%    | 0.0%     |
| 2,021         | 47,180    | 0.8%  | 0.9%    | 0.8%     |
| 2,022         | 46,727    | 0.1%  | 0.2%    | 0.0%     |
| 2,023         | 46,573    | 0.0%  | 0.0%    | 0.0%     |
| 2,024         | 46,021    | 0.0%  | 0.0%    | 0.0%     |
| 2,025         | 44,568    | 0.0%  | 0.0%    | 0.0%     |
| 2,026         | 44,358    | 0.0%  | 0.0%    | 0.0%     |

**By fire**

| fire_group   | fire_name                           | summers   | gap_share   |
|:-------------|:------------------------------------|:----------|:------------|
| older        | AMERICAN RIVER COMPLEX (GOVERNMENT) | 40,543    | 0.0%        |
| older        | BULL                                | 22,480    | 0.0%        |
| older        | CORRAL                              | 22,122    | 0.0%        |
| older        | COYOTE                              | 26,061    | 0.7%        |
| older        | CUB COMPLEX (CUB)                   | 42,946    | 0.0%        |
| older        | HAT CREEK COMPLEX (SUGARLOAF)       | 33,663    | 0.0%        |
| older        | HONEYDEW                            | 55,339    | 2.3%        |
| older        | KNIGHT                              | 44,284    | 0.0%        |
| older        | LA BREA                             | 29,733    | 0.2%        |
| older        | LIME COMPLEX (LIME)                 | 40,834    | 0.1%        |
| older        | MILLARD                             | 17,674    | 2.0%        |
| older        | PINE                                | 30,450    | 0.0%        |
| older        | POWER                               | 42,436    | 0.0%        |
| older        | RICO                                | 28,568    | 0.1%        |
| older        | SHEEP COMPLEX                       | 34,205    | 0.2%        |
| older        | WALKER                              | 32,973    | 0.0%        |
| older        | WILLIAMS                            | 37,377    | 0.0%        |
| older        | WITCH                               | 14,122    | 0.8%        |
| recent       | ALAMO                               | 12,375    | 0.0%        |
| recent       | APPLE                               | 13,974    | 5.8%        |
| recent       | BOBCAT                              | 14,519    | 0.0%        |
| recent       | CARR                                | 24,264    | 0.3%        |
| recent       | CASTLE                              | 17,404    | 0.0%        |
| recent       | COUNTY                              | 15,902    | 0.0%        |
| recent       | CREEK                               | 17,254    | 1.1%        |
| recent       | DELTA                               | 26,457    | 0.0%        |
| recent       | DONNELL                             | 23,371    | 0.2%        |
| recent       | EL DORADO                           | 19,608    | 5.8%        |
| recent       | FERGUSON                            | 25,928    | 0.0%        |
| recent       | HIRZ                                | 27,383    | 0.5%        |
| recent       | HOLY                                | 16,316    | 0.0%        |
| recent       | LAKE                                | 14,029    | 0.0%        |
| recent       | NORTH COMPLEX                       | 22,054    | 0.0%        |
| recent       | RANCH                               | 20,377    | 0.3%        |
| recent       | RED SALMON COMPLEX                  | 21,250    | 0.0%        |
| recent       | THOMAS                              | 16,692    | 0.6%        |

## Control-years left out of the control trend (index at or below 0)

Kept controls' valid, natural summers can't be logged when the index is at or below 0, so they are left out of that index's trend fit. In all, 1,344 of 407,171 control-summers (0.33%) for NBR and 9 for NDVI. Fires with any:

| fire_group   | fire_name                     | control_summers   | nbr_at_or_below_0   | ndvi_at_or_below_0   | nbr_share   |
|:-------------|:------------------------------|:------------------|:--------------------|:---------------------|:------------|
| older        | BULL                          | 12,844            | 26                  | 0                    | 0.20%       |
| older        | CORRAL                        | 5,774             | 22                  | 0                    | 0.38%       |
| older        | COYOTE                        | 9,002             | 54                  | 0                    | 0.60%       |
| older        | HAT CREEK COMPLEX (SUGARLOAF) | 16,309            | 5                   | 0                    | 0.03%       |
| older        | HONEYDEW                      | 26,478            | 28                  | 0                    | 0.11%       |
| older        | KNIGHT                        | 21,518            | 1                   | 0                    | 0.00%       |
| older        | LA BREA                       | 11,856            | 269                 | 0                    | 2.27%       |
| older        | LIME COMPLEX (LIME)           | 19,317            | 4                   | 0                    | 0.02%       |
| older        | MILLARD                       | 5,325             | 7                   | 0                    | 0.13%       |
| older        | PINE                          | 10,138            | 120                 | 0                    | 1.18%       |
| older        | RICO                          | 11,840            | 362                 | 0                    | 3.06%       |
| older        | SHEEP COMPLEX                 | 13,292            | 2                   | 2                    | 0.02%       |
| older        | WALKER                        | 12,804            | 155                 | 0                    | 1.21%       |
| older        | WILLIAMS                      | 10,978            | 12                  | 0                    | 0.11%       |
| older        | WITCH                         | 5,872             | 46                  | 0                    | 0.78%       |
| recent       | ALAMO                         | 3,629             | 6                   | 0                    | 0.17%       |
| recent       | APPLE                         | 5,166             | 4                   | 0                    | 0.08%       |
| recent       | BOBCAT                        | 5,583             | 6                   | 0                    | 0.11%       |
| recent       | CARR                          | 11,447            | 1                   | 0                    | 0.01%       |
| recent       | CASTLE                        | 7,410             | 3                   | 0                    | 0.04%       |
| recent       | COUNTY                        | 7,530             | 103                 | 0                    | 1.37%       |
| recent       | CREEK                         | 7,208             | 2                   | 2                    | 0.03%       |
| recent       | DELTA                         | 12,859            | 1                   | 0                    | 0.01%       |
| recent       | DONNELL                       | 10,495            | 0                   | 3                    | 0.00%       |
| recent       | EL DORADO                     | 8,667             | 20                  | 0                    | 0.23%       |
| recent       | HIRZ                          | 13,356            | 1                   | 0                    | 0.01%       |
| recent       | HOLY                          | 6,284             | 7                   | 0                    | 0.11%       |
| recent       | LAKE                          | 5,168             | 13                  | 0                    | 0.25%       |
| recent       | NORTH COMPLEX                 | 10,615            | 2                   | 0                    | 0.02%       |
| recent       | RANCH                         | 8,081             | 38                  | 0                    | 0.47%       |
| recent       | THOMAS                        | 6,075             | 24                  | 2                    | 0.40%       |

## Thresholds by years-since-fire bin

Per bin: each fire's weighted 10th percentile of control RI (tau_f), partially pooled toward its vegetation group's pool in that bin (tau_pool, the weighted 10th percentile of the group's control RI; decided after the methods check of the warehouse build). `sigma2_between` is one value per bin, from each fire's distance to its group's mean tau_f (n - 2). `single_median` is the median of the one pooled threshold per fire from sql/intermediate_models.py (int_thresholds, pooled the same way), kept as the comparison. A fire with no control-summers in a bin has no row for it (recent fires stop at 6-10).

| idx   | bin   | veg_group   | fires   | median_tau_f   | median_tau_pooled   | tau_pool   | sigma2_between   | min_w_f   | max_w_f   | min_controls   | single_median   |
|:------|:------|:------------|:--------|:---------------|:--------------------|:-----------|:-----------------|:----------|:----------|:---------------|:----------------|
| nbr   | 1-5   | forest      | 19      | 0.913          | 0.913               | 0.913      | 0.01128          | 0.954     | 0.999     | 248            | 0.901           |
| nbr   | 1-5   | shrubland   | 17      | 0.763          | 0.762               | 0.738      | 0.01128          | 0.193     | 0.989     | 242            | 0.709           |
| nbr   | 6-10  | forest      | 19      | 0.895          | 0.896               | 0.899      | 0.01529          | 0.957     | 0.999     | 245            | 0.901           |
| nbr   | 6-10  | shrubland   | 17      | 0.688          | 0.685               | 0.677      | 0.01529          | 0.557     | 0.994     | 242            | 0.709           |
| nbr   | 11-15 | forest      | 9       | 0.907          | 0.906               | 0.893      | 0.00358          | 0.171     | 0.998     | 245            | 0.901           |
| nbr   | 11-15 | shrubland   | 9       | 0.659          | 0.654               | 0.649      | 0.00358          | 0.200     | 0.857     | 172            | 0.709           |
| nbr   | 16+   | forest      | 9       | 0.864          | 0.865               | 0.892      | 0.00639          | 0.307     | 0.997     | 226            | 0.901           |
| nbr   | 16+   | shrubland   | 9       | 0.673          | 0.674               | 0.678      | 0.00639          | 0.385     | 0.945     | 105            | 0.709           |
| ndvi  | 1-5   | forest      | 19      | 0.958          | 0.958               | 0.959      | 0.00015          | 0.306     | 0.976     | 248            | 0.954           |
| ndvi  | 1-5   | shrubland   | 17      | 0.924          | 0.925               | 0.927      | 0.00015          | 0.551     | 0.963     | 242            | 0.914           |
| ndvi  | 6-10  | forest      | 19      | 0.950          | 0.950               | 0.952      | 0.00021          | 0.578     | 0.988     | 245            | 0.954           |
| ndvi  | 6-10  | shrubland   | 17      | 0.907          | 0.910               | 0.913      | 0.00021          | 0.525     | 0.964     | 242            | 0.914           |
| ndvi  | 11-15 | forest      | 9       | 0.947          | 0.947               | 0.947      | 0.00000          | 0.000     | 0.000     | 245            | 0.954           |
| ndvi  | 11-15 | shrubland   | 9       | 0.900          | 0.905               | 0.905      | 0.00000          | 0.000     | 0.000     | 172            | 0.914           |
| ndvi  | 16+   | forest      | 9       | 0.934          | 0.939               | 0.945      | 0.00014          | 0.082     | 0.868     | 226            | 0.954           |
| ndvi  | 16+   | shrubland   | 9       | 0.907          | 0.905               | 0.903      | 0.00014          | 0.096     | 0.855     | 105            | 0.914           |

**Fire-bins with fewer than 30 controls**

None.

## Recovery outcomes and censoring

Kept burned points. Recovery is ruled out in an observed summer below its threshold or followed by an observed summer below its own, and in a gap summer only when the next observed summer is below its threshold; E is the earliest summer where it isn't (set after the review of the built data). `exact`: recovered with a known year (E is the recovery year). `interval`: recovered between E, a gap summer, and the recovery year. `right_*`: not recovered, right-censored at E - 1, by reason: `gap` when E is a gap summer, else whatever ended the natural record, else end_of_data. Rows of each table sum to 100%.

**By index and severity**

| idx   | severity_class   | severity_label   | points   | exact   | interval   | right_end_of_data   | right_reburn   | right_management   | right_gap   |
|:------|:-----------------|:-----------------|:---------|:--------|:-----------|:--------------------|:---------------|:-------------------|:------------|
| nbr   | 1                | unburned to low  | 6,025    | 73.1%   | 0.2%       | 21.5%               | 3.8%           | 1.4%               | 0.0%        |
| nbr   | 2                | low              | 6,887    | 50.0%   | 0.1%       | 43.0%               | 4.5%           | 2.4%               | 0.0%        |
| nbr   | 3                | moderate         | 8,022    | 42.7%   | 0.2%       | 49.5%               | 3.8%           | 3.7%               | 0.0%        |
| nbr   | 4                | high             | 8,714    | 39.8%   | 0.3%       | 51.6%               | 2.8%           | 5.5%               | 0.0%        |
| ndvi  | 1                | unburned to low  | 6,025    | 70.9%   | 0.2%       | 23.3%               | 4.2%           | 1.4%               | 0.0%        |
| ndvi  | 2                | low              | 6,887    | 42.5%   | 0.2%       | 49.7%               | 5.2%           | 2.4%               | 0.0%        |
| ndvi  | 3                | moderate         | 8,022    | 33.6%   | 0.3%       | 58.1%               | 4.1%           | 3.7%               | 0.1%        |
| ndvi  | 4                | high             | 8,714    | 32.4%   | 0.4%       | 58.7%               | 3.0%           | 5.5%               | 0.0%        |

**By index and fire group**

| idx   | fire_group   | points   | exact   | interval   | right_end_of_data   | right_reburn   | right_management   | right_gap   |
|:------|:-------------|:---------|:--------|:-----------|:--------------------|:---------------|:-------------------|:------------|
| nbr   | older        | 14,309   | 70.5%   | 0.4%       | 21.9%               | 1.6%           | 5.5%               | 0.0%        |
| nbr   | recent       | 15,339   | 30.3%   | 0.0%       | 62.5%               | 5.7%           | 1.5%               | 0.0%        |
| ndvi  | older        | 14,309   | 61.8%   | 0.6%       | 29.8%               | 2.1%           | 5.6%               | 0.1%        |
| ndvi  | recent       | 15,339   | 25.2%   | 0.1%       | 67.3%               | 5.8%           | 1.5%               | 0.0%        |

**By fire (NBR)**, with the share of points with no observed year-3 summer

| fire_group   | fire_name                           | points   | no_observed_y3   | exact   | interval   | right_end_of_data   | right_reburn   | right_management   | right_gap   |
|:-------------|:------------------------------------|:---------|:-----------------|:--------|:-----------|:--------------------|:---------------|:-------------------|:------------|
| older        | AMERICAN RIVER COMPLEX (GOVERNMENT) | 995      | 13.0%            | 40.6%   | 0.0%       | 41.9%               | 2.8%           | 14.7%              | 0.0%        |
| older        | BULL                                | 440      | 0.0%             | 79.5%   | 0.0%       | 20.2%               | 0.2%           | 0.0%               | 0.0%        |
| older        | CORRAL                              | 782      | 18.5%            | 46.7%   | 0.0%       | 34.8%               | 0.0%           | 18.5%              | 0.0%        |
| older        | COYOTE                              | 586      | 0.0%             | 95.7%   | 0.2%       | 4.1%                | 0.0%           | 0.0%               | 0.0%        |
| older        | CUB COMPLEX (CUB)                   | 988      | 1.2%             | 51.7%   | 0.0%       | 47.0%               | 0.0%           | 1.3%               | 0.0%        |
| older        | HAT CREEK COMPLEX (SUGARLOAF)       | 841      | 11.1%            | 52.2%   | 0.0%       | 32.6%               | 0.7%           | 14.5%              | 0.0%        |
| older        | HONEYDEW                            | 984      | 0.0%             | 48.3%   | 3.3%       | 48.3%               | 0.0%           | 0.0%               | 0.2%        |
| older        | KNIGHT                              | 998      | 0.8%             | 82.7%   | 0.0%       | 16.9%               | 0.2%           | 0.2%               | 0.0%        |
| older        | LA BREA                             | 784      | 5.9%             | 93.1%   | 0.9%       | 5.7%                | 0.1%           | 0.1%               | 0.0%        |
| older        | LIME COMPLEX (LIME)                 | 954      | 6.7%             | 50.2%   | 0.1%       | 41.0%               | 1.4%           | 7.3%               | 0.0%        |
| older        | MILLARD                             | 481      | 0.0%             | 88.8%   | 2.5%       | 5.8%                | 2.5%           | 0.0%               | 0.4%        |
| older        | PINE                                | 730      | 0.0%             | 97.1%   | 0.0%       | 2.7%                | 0.1%           | 0.0%               | 0.0%        |
| older        | POWER                               | 963      | 26.9%            | 54.7%   | 0.0%       | 12.5%               | 3.1%           | 29.7%              | 0.0%        |
| older        | RICO                                | 643      | 0.0%             | 100.0%  | 0.0%       | 0.0%                | 0.0%           | 0.0%               | 0.0%        |
| older        | SHEEP COMPLEX                       | 960      | 0.1%             | 65.8%   | 0.3%       | 32.7%               | 0.9%           | 0.2%               | 0.0%        |
| older        | WALKER                              | 879      | 0.0%             | 95.6%   | 0.0%       | 0.8%                | 3.6%           | 0.0%               | 0.0%        |
| older        | WILLIAMS                            | 969      | 7.2%             | 90.0%   | 0.0%       | 0.4%                | 9.1%           | 0.5%               | 0.0%        |
| older        | WITCH                               | 332      | 0.6%             | 90.1%   | 2.1%       | 7.2%                | 0.0%           | 0.6%               | 0.0%        |
| recent       | ALAMO                               | 583      | 0.0%             | 75.3%   | 0.0%       | 24.7%               | 0.0%           | 0.0%               | 0.0%        |
| recent       | APPLE                               | 714      | 0.4%             | 16.0%   | 0.3%       | 83.2%               | 0.4%           | 0.0%               | 0.1%        |
| recent       | BOBCAT                              | 746      | 0.3%             | 17.7%   | 0.0%       | 81.9%               | 0.0%           | 0.4%               | 0.0%        |
| recent       | CARR                                | 920      | 0.9%             | 34.6%   | 0.0%       | 62.8%               | 2.2%           | 0.4%               | 0.0%        |
| recent       | CASTLE                              | 854      | 4.4%             | 30.2%   | 0.0%       | 61.0%               | 3.4%           | 5.4%               | 0.0%        |
| recent       | COUNTY                              | 932      | 71.7%            | 26.9%   | 0.0%       | 1.4%                | 71.7%          | 0.0%               | 0.0%        |
| recent       | CREEK                               | 830      | 1.6%             | 24.3%   | 0.2%       | 72.3%               | 0.6%           | 2.5%               | 0.0%        |
| recent       | DELTA                               | 981      | 2.2%             | 21.5%   | 0.0%       | 76.0%               | 2.2%           | 0.2%               | 0.0%        |
| recent       | DONNELL                             | 943      | 5.2%             | 19.5%   | 0.0%       | 75.1%               | 0.2%           | 5.2%               | 0.0%        |
| recent       | EL DORADO                           | 871      | 0.0%             | 9.3%    | 0.0%       | 90.7%               | 0.0%           | 0.0%               | 0.0%        |
| recent       | FERGUSON                            | 962      | 1.9%             | 49.4%   | 0.0%       | 44.5%               | 4.9%           | 1.2%               | 0.0%        |
| recent       | HIRZ                                | 996      | 0.5%             | 30.6%   | 0.0%       | 68.9%               | 0.5%           | 0.0%               | 0.0%        |
| recent       | HOLY                                | 740      | 0.1%             | 52.7%   | 0.0%       | 39.5%               | 7.6%           | 0.3%               | 0.0%        |
| recent       | LAKE                                | 752      | 3.2%             | 21.0%   | 0.0%       | 74.2%               | 0.0%           | 4.8%               | 0.0%        |
| recent       | NORTH COMPLEX                       | 965      | 2.3%             | 18.9%   | 0.0%       | 77.8%               | 0.6%           | 2.7%               | 0.0%        |
| recent       | RANCH                               | 882      | 0.8%             | 57.9%   | 0.0%       | 40.8%               | 0.2%           | 1.0%               | 0.0%        |
| recent       | RED SALMON COMPLEX                  | 960      | 0.3%             | 11.9%   | 0.0%       | 86.6%               | 0.3%           | 1.2%               | 0.0%        |
| recent       | THOMAS                              | 708      | 0.3%             | 46.6%   | 0.0%       | 52.4%               | 0.0%           | 1.0%               | 0.0%        |

## Year-15 status, older fires

Points of recent fires are all `too_recent`. `spans_15`: the recovery interval [E, R] has E <= 15 < R. `censored_before_15`: not recovered and censored before year 15, by reburn, management or a gap (or rarely at the end of the data, when no summer after year 15 is observed).

| year15_status       | nbr   | ndvi   |
|:--------------------|:------|:-------|
| censored_before_15  | 1,009 | 1,074  |
| not_recovered_by_15 | 3,912 | 5,344  |
| recovered_by_15     | 9,386 | 7,888  |
| spans_15            | 2     | 3      |

## Burned points with no observed year-3 summer

Year 3 is unobserved when it is a gap or comes after the natural record ended.

| fire_group   | burned_points   | no_observed_y3   | gap_in_y3   | record_ended_before_y3   |
|:-------------|:----------------|:-----------------|:------------|:-------------------------|
| older        | 14,309          | 5.8%             | 0.3%        | 5.5%                     |
| recent       | 15,339          | 5.8%             | 0.0%        | 5.8%                     |
| all          | 29,648          | 5.8%             | 0.2%        | 5.6%                     |

## Disturbance flags (robustness input only)

Kept points flagged after year 2 for an NBR recovery-index drop of at least 0.2 that stays down the next observed summer while the fire's control trend moves less than 0.05. The main marts don't censor on it.

| fire_group   | veg_group   | point_type   | kept_points   | flagged   | median_flag_year   |
|:-------------|:------------|:-------------|:--------------|:----------|:-------------------|
| all          |             | burned       | 29,648        | 5.1%      | 9.0                |
| all          |             | control      | 24,439        | 7.0%      | 7.0                |
| older        | forest      | burned       | 8,465         | 4.0%      | 9.0                |
| older        | forest      | control      | 7,684         | 5.9%      | 8.0                |
| older        | shrubland   | burned       | 5,844         | 16.8%     | 13.0               |
| older        | shrubland   | control      | 4,314         | 19.2%     | 7.0                |
| recent       | forest      | burned       | 9,282         | 1.8%      | 4.0                |
| recent       | forest      | control      | 8,536         | 3.7%      | 5.0                |
| recent       | shrubland   | burned       | 6,057         | 0.5%      | 7.0                |
| recent       | shrubland   | control      | 3,905         | 2.8%      | 7.0                |

## Recovery under one threshold per fire (comparison)

The same 2-summer rule run against the single pooled threshold per fire from sql/intermediate_models.py (int_thresholds) in every year instead of the binned thresholds. `changed_status`: recovered under one version and not the other.

| idx   | fire_group   | burned_points   | recovered_binned_only   | recovered_single_only   | both_other_year   | year15_status_changed   | changed_status   | changed_share   |
|:------|:-------------|:----------------|:------------------------|:------------------------|:------------------|:------------------------|:-----------------|:----------------|
| nbr   | all          | 29,648          | 799                     | 145                     | 2,933             | 564                     | 944              | 3.2%            |
| nbr   | older        | 14,309          | 601                     | 71                      | 2,549             | 564                     | 672              | 4.7%            |
| nbr   | recent       | 15,339          | 198                     | 74                      | 384               | 0                       | 272              | 1.8%            |
| ndvi  | all          | 29,648          | 684                     | 130                     | 2,433             | 630                     | 814              | 2.7%            |
| ndvi  | older        | 14,309          | 518                     | 64                      | 2,123             | 630                     | 582              | 4.1%            |
| ndvi  | recent       | 15,339          | 166                     | 66                      | 310               | 0                       | 232              | 1.5%            |
