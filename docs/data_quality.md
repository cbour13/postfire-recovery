# Data quality report

Written by `sql/build_data_quality.py` from `data/warehouse.duckdb` on Nov 08, 2026; `run_sql.py` rebuilds it after every SQL test passes. Do not edit by hand. The last summer in the data is 2026. Shares of points are plain counts, not area-weighted.

## Rows at each layer

Every table in the warehouse.

| layer        | table                     | rows      |
|:-------------|:--------------------------|:----------|
| Raw          | raw_class_areas           | 144       |
| Raw          | raw_facts_codes           | 106       |
| Raw          | raw_fires_list            | 36        |
| Raw          | raw_fires_table           | 36        |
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
| Intermediate | int_control_weights       | 24,431    |
| Intermediate | int_disturbance_flags     | 54,079    |
| Intermediate | int_point_year_judged     | 1,404,122 |
| Intermediate | int_point_year_ri         | 940,189   |
| Intermediate | int_recovery              | 59,296    |
| Intermediate | int_recovery_single       | 59,296    |
| Intermediate | int_ri_nbr_change         | 940,189   |
| Intermediate | int_thresholds            | 72        |
| Intermediate | int_thresholds_binned     | 216       |
| Intermediate | int_year_bins             | 4         |
| Marts        | mart_fire_summary         | 36        |
| Marts        | mart_point_recovery       | 29,648    |
| Marts        | mart_point_year           | 1,026,535 |

## Points dropped, and why

Each point gets the first screen it fails (stg_point_screen). A point dropped from one index is dropped from both. Reasons: `baseline_incomplete` (fewer than 3 valid baseline summers), `baseline_nonpositive_*` (a baseline summer at or below 0), `low_nbr` / `low_ndvi` (6-summer pre-fire mean NBR below 0.1 or NDVI below 0.2), `developed_or_farm` (NLCD 21 to 24, 81, 82).

| reason                    | burned   | burned share   | control   | control share   |
|:--------------------------|:---------|:---------------|:----------|:----------------|
| kept                      | 29,648   | 82.4%          | 24,431    | 67.9%           |
| baseline_incomplete       | 40       | 0.1%           | 501       | 1.4%            |
| baseline_nonpositive_nbr  | 3,699    | 10.3%          | 5,732     | 15.9%           |
| baseline_nonpositive_ndvi | 0        | 0.0%           | 26        | 0.1%            |
| developed_or_farm         | 724      | 2.0%           | 2,724     | 7.6%            |
| low_nbr                   | 1,794    | 5.0%           | 2,369     | 6.6%            |
| low_ndvi                  | 95       | 0.3%           | 217       | 0.6%            |

**By vegetation group and fire group, burned points**

| fire_group   | veg_group   | sampled   | kept   | dropped share   | baseline_incomplete   | baseline_nonpositive_nbr   | baseline_nonpositive_ndvi   | developed_or_farm   | low_nbr   | low_ndvi   |
|:-------------|:------------|:----------|:-------|:----------------|:----------------------|:---------------------------|:----------------------------|:--------------------|:----------|:-----------|
| older        | forest      | 9,000     | 8,468  | 5.9%            | 0                     | 232                        | 0                           | 104                 | 195       | 1          |
| older        | shrubland   | 9,000     | 5,844  | 35.1%           | 0                     | 2,090                      | 0                           | 244                 | 777       | 45         |
| recent       | forest      | 10,000    | 9,282  | 7.2%            | 12                    | 229                        | 0                           | 125                 | 339       | 13         |
| recent       | shrubland   | 8,000     | 6,054  | 24.3%           | 28                    | 1,148                      | 0                           | 251                 | 483       | 36         |

**By vegetation group and fire group, control points**

| fire_group   | veg_group   | sampled   | kept   | dropped share   | baseline_incomplete   | baseline_nonpositive_nbr   | baseline_nonpositive_ndvi   | developed_or_farm   | low_nbr   | low_ndvi   |
|:-------------|:------------|:----------|:-------|:----------------|:----------------------|:---------------------------|:----------------------------|:--------------------|:----------|:-----------|
| older        | forest      | 9,000     | 7,685  | 14.6%           | 0                     | 833                        | 0                           | 128                 | 352       | 2          |
| older        | shrubland   | 9,000     | 4,313  | 52.1%           | 1                     | 2,799                      | 0                           | 1,093               | 717       | 77         |
| recent       | forest      | 10,000    | 8,537  | 14.6%           | 454                   | 230                        | 26                          | 226                 | 466       | 61         |
| recent       | shrubland   | 8,000     | 3,896  | 51.3%           | 46                    | 1,870                      | 0                           | 1,277               | 834       | 77         |

**By fire, burned points**

| fire_group   | veg_group   | fire_name                           | sampled   | kept   | dropped share   | baseline_incomplete   | baseline_nonpositive_nbr   | baseline_nonpositive_ndvi   | developed_or_farm   | low_nbr   | low_ndvi   |
|:-------------|:------------|:------------------------------------|:----------|:-------|:----------------|:----------------------|:---------------------------|:----------------------------|:--------------------|:----------|:-----------|
| older        | forest      | AMERICAN RIVER COMPLEX (GOVERNMENT) | 1,000     | 995    | 0.5%            | 0                     | 0                          | 0                           | 2                   | 3         | 0          |
| older        | forest      | CORRAL                              | 1,000     | 782    | 21.8%           | 0                     | 116                        | 0                           | 0                   | 102       | 0          |
| older        | forest      | CUB COMPLEX (CUB)                   | 1,000     | 990    | 1.0%            | 0                     | 0                          | 0                           | 7                   | 2         | 1          |
| older        | forest      | HAT CREEK COMPLEX (SUGARLOAF)       | 1,000     | 841    | 15.9%           | 0                     | 80                         | 0                           | 33                  | 46        | 0          |
| older        | forest      | HONEYDEW                            | 1,000     | 984    | 1.6%            | 0                     | 1                          | 0                           | 5                   | 10        | 0          |
| older        | forest      | KNIGHT                              | 1,000     | 999    | 0.1%            | 0                     | 0                          | 0                           | 0                   | 1         | 0          |
| older        | forest      | LIME COMPLEX (LIME)                 | 1,000     | 954    | 4.6%            | 0                     | 1                          | 0                           | 44                  | 1         | 0          |
| older        | forest      | POWER                               | 1,000     | 963    | 3.7%            | 0                     | 23                         | 0                           | 0                   | 14        | 0          |
| older        | forest      | SHEEP COMPLEX                       | 1,000     | 960    | 4.0%            | 0                     | 11                         | 0                           | 13                  | 16        | 0          |
| older        | shrubland   | BULL                                | 1,000     | 440    | 56.0%           | 0                     | 364                        | 0                           | 20                  | 172       | 4          |
| older        | shrubland   | COYOTE                              | 1,000     | 586    | 41.4%           | 0                     | 309                        | 0                           | 15                  | 90        | 0          |
| older        | shrubland   | LA BREA                             | 1,000     | 784    | 21.6%           | 0                     | 202                        | 0                           | 7                   | 7         | 0          |
| older        | shrubland   | MILLARD                             | 1,000     | 481    | 51.9%           | 0                     | 240                        | 0                           | 11                  | 229       | 39         |
| older        | shrubland   | PINE                                | 1,000     | 730    | 27.0%           | 0                     | 238                        | 0                           | 14                  | 16        | 2          |
| older        | shrubland   | RICO                                | 1,000     | 643    | 35.7%           | 0                     | 197                        | 0                           | 1                   | 159       | 0          |
| older        | shrubland   | WALKER                              | 1,000     | 879    | 12.1%           | 0                     | 47                         | 0                           | 52                  | 22        | 0          |
| older        | shrubland   | WILLIAMS                            | 1,000     | 969    | 3.1%            | 0                     | 14                         | 0                           | 15                  | 2         | 0          |
| older        | shrubland   | WITCH                               | 1,000     | 332    | 66.8%           | 0                     | 479                        | 0                           | 109                 | 80        | 0          |
| recent       | forest      | CARR                                | 1,000     | 920    | 8.0%            | 7                     | 10                         | 0                           | 50                  | 13        | 0          |
| recent       | forest      | CASTLE                              | 1,000     | 854    | 14.6%           | 0                     | 33                         | 0                           | 5                   | 108       | 0          |
| recent       | forest      | CREEK                               | 1,000     | 830    | 17.0%           | 2                     | 84                         | 0                           | 5                   | 75        | 4          |
| recent       | forest      | DELTA                               | 1,000     | 981    | 1.9%            | 0                     | 2                          | 0                           | 10                  | 7         | 0          |
| recent       | forest      | DONNELL                             | 1,000     | 943    | 5.7%            | 0                     | 13                         | 0                           | 4                   | 39        | 1          |
| recent       | forest      | EL DORADO                           | 1,000     | 871    | 12.9%           | 3                     | 48                         | 0                           | 15                  | 58        | 5          |
| recent       | forest      | FERGUSON                            | 1,000     | 962    | 3.8%            | 0                     | 17                         | 0                           | 1                   | 20        | 0          |
| recent       | forest      | HIRZ                                | 1,000     | 996    | 0.4%            | 0                     | 1                          | 0                           | 1                   | 2         | 0          |
| recent       | forest      | NORTH COMPLEX                       | 1,000     | 965    | 3.5%            | 0                     | 17                         | 0                           | 4                   | 11        | 3          |
| recent       | forest      | RED SALMON COMPLEX                  | 1,000     | 960    | 4.0%            | 0                     | 4                          | 0                           | 30                  | 6         | 0          |
| recent       | shrubland   | ALAMO                               | 1,000     | 583    | 41.7%           | 0                     | 381                        | 0                           | 26                  | 10        | 0          |
| recent       | shrubland   | APPLE                               | 1,000     | 714    | 28.6%           | 9                     | 152                        | 0                           | 40                  | 77        | 8          |
| recent       | shrubland   | BOBCAT                              | 1,000     | 746    | 25.4%           | 0                     | 117                        | 0                           | 28                  | 97        | 12         |
| recent       | shrubland   | COUNTY                              | 1,000     | 929    | 7.1%            | 0                     | 17                         | 0                           | 6                   | 40        | 8          |
| recent       | shrubland   | HOLY                                | 1,000     | 740    | 26.0%           | 0                     | 130                        | 0                           | 54                  | 73        | 3          |
| recent       | shrubland   | LAKE                                | 1,000     | 752    | 24.8%           | 0                     | 77                         | 0                           | 30                  | 138       | 3          |
| recent       | shrubland   | RANCH                               | 1,000     | 882    | 11.8%           | 0                     | 63                         | 0                           | 38                  | 15        | 2          |
| recent       | shrubland   | THOMAS                              | 1,000     | 708    | 29.2%           | 19                    | 211                        | 0                           | 29                  | 33        | 0          |

**By fire, control points**

| fire_group   | veg_group   | fire_name                           | sampled   | kept   | dropped share   | baseline_incomplete   | baseline_nonpositive_nbr   | baseline_nonpositive_ndvi   | developed_or_farm   | low_nbr   | low_ndvi   |
|:-------------|:------------|:------------------------------------|:----------|:-------|:----------------|:----------------------|:---------------------------|:----------------------------|:--------------------|:----------|:-----------|
| older        | forest      | AMERICAN RIVER COMPLEX (GOVERNMENT) | 1,000     | 967    | 3.3%            | 0                     | 16                         | 0                           | 4                   | 13        | 0          |
| older        | forest      | CORRAL                              | 1,000     | 248    | 75.2%           | 0                     | 628                        | 0                           | 0                   | 124       | 0          |
| older        | forest      | CUB COMPLEX (CUB)                   | 1,000     | 988    | 1.2%            | 0                     | 1                          | 0                           | 8                   | 3         | 0          |
| older        | forest      | HAT CREEK COMPLEX (SUGARLOAF)       | 1,000     | 841    | 15.9%           | 0                     | 63                         | 0                           | 7                   | 88        | 1          |
| older        | forest      | HONEYDEW                            | 1,000     | 947    | 5.3%            | 0                     | 18                         | 0                           | 29                  | 6         | 0          |
| older        | forest      | KNIGHT                              | 1,000     | 979    | 2.1%            | 0                     | 8                          | 0                           | 1                   | 12        | 0          |
| older        | forest      | LIME COMPLEX (LIME)                 | 1,000     | 919    | 8.1%            | 0                     | 0                          | 0                           | 71                  | 10        | 0          |
| older        | forest      | POWER                               | 1,000     | 912    | 8.8%            | 0                     | 42                         | 0                           | 6                   | 39        | 1          |
| older        | forest      | SHEEP COMPLEX                       | 1,000     | 884    | 11.6%           | 0                     | 57                         | 0                           | 2                   | 57        | 0          |
| older        | shrubland   | BULL                                | 1,000     | 745    | 25.5%           | 0                     | 121                        | 0                           | 16                  | 118       | 0          |
| older        | shrubland   | COYOTE                              | 1,000     | 322    | 67.8%           | 0                     | 603                        | 0                           | 20                  | 52        | 3          |
| older        | shrubland   | LA BREA                             | 1,000     | 559    | 44.1%           | 0                     | 401                        | 0                           | 23                  | 17        | 0          |
| older        | shrubland   | MILLARD                             | 1,000     | 280    | 72.0%           | 1                     | 501                        | 0                           | 81                  | 92        | 45         |
| older        | shrubland   | PINE                                | 1,000     | 437    | 56.3%           | 0                     | 509                        | 0                           | 42                  | 12        | 0          |
| older        | shrubland   | RICO                                | 1,000     | 455    | 54.5%           | 0                     | 258                        | 0                           | 8                   | 262       | 17         |
| older        | shrubland   | WALKER                              | 1,000     | 746    | 25.4%           | 0                     | 142                        | 0                           | 37                  | 73        | 2          |
| older        | shrubland   | WILLIAMS                            | 1,000     | 524    | 47.6%           | 0                     | 47                         | 0                           | 395                 | 29        | 5          |
| older        | shrubland   | WITCH                               | 1,000     | 245    | 75.5%           | 0                     | 217                        | 0                           | 471                 | 62        | 5          |
| recent       | forest      | CARR                                | 1,000     | 842    | 15.8%           | 114                   | 5                          | 0                           | 33                  | 4         | 2          |
| recent       | forest      | CASTLE                              | 1,000     | 670    | 33.0%           | 80                    | 71                         | 0                           | 2                   | 172       | 5          |
| recent       | forest      | CREEK                               | 1,000     | 623    | 37.7%           | 224                   | 45                         | 0                           | 4                   | 99        | 5          |
| recent       | forest      | DELTA                               | 1,000     | 948    | 5.2%            | 0                     | 6                          | 0                           | 39                  | 7         | 0          |
| recent       | forest      | DONNELL                             | 1,000     | 761    | 23.9%           | 17                    | 38                         | 26                          | 2                   | 116       | 40         |
| recent       | forest      | EL DORADO                           | 1,000     | 827    | 17.3%           | 19                    | 52                         | 0                           | 51                  | 46        | 5          |
| recent       | forest      | FERGUSON                            | 1,000     | 967    | 3.3%            | 0                     | 9                          | 0                           | 10                  | 14        | 0          |
| recent       | forest      | HIRZ                                | 1,000     | 991    | 0.9%            | 0                     | 0                          | 0                           | 8                   | 1         | 0          |
| recent       | forest      | NORTH COMPLEX                       | 1,000     | 974    | 2.6%            | 0                     | 4                          | 0                           | 16                  | 4         | 2          |
| recent       | forest      | RED SALMON COMPLEX                  | 1,000     | 934    | 6.6%            | 0                     | 0                          | 0                           | 61                  | 3         | 2          |
| recent       | shrubland   | ALAMO                               | 1,000     | 242    | 75.8%           | 0                     | 434                        | 0                           | 284                 | 40        | 0          |
| recent       | shrubland   | APPLE                               | 1,000     | 452    | 54.8%           | 29                    | 228                        | 0                           | 149                 | 124       | 18         |
| recent       | shrubland   | BOBCAT                              | 1,000     | 482    | 51.8%           | 0                     | 268                        | 0                           | 132                 | 103       | 15         |
| recent       | shrubland   | COUNTY                              | 1,000     | 709    | 29.1%           | 0                     | 29                         | 0                           | 187                 | 45        | 30         |
| recent       | shrubland   | HOLY                                | 1,000     | 478    | 52.2%           | 0                     | 303                        | 0                           | 158                 | 51        | 10         |
| recent       | shrubland   | LAKE                                | 1,000     | 433    | 56.7%           | 0                     | 242                        | 0                           | 24                  | 298       | 3          |
| recent       | shrubland   | RANCH                               | 1,000     | 685    | 31.5%           | 0                     | 152                        | 0                           | 93                  | 70        | 0          |
| recent       | shrubland   | THOMAS                              | 1,000     | 415    | 58.5%           | 17                    | 214                        | 0                           | 250                 | 103       | 1          |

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
| older        | forest      | 9       | 7,685  | 248        | 337.0                | 100.0             |
| older        | shrubland   | 9       | 4,313  | 245        | 256.0                | 100.0             |
| recent       | forest      | 10      | 8,537  | 623        | 538.7                | 233.0             |
| recent       | shrubland   | 8       | 3,896  | 242        | 272.6                | 102.5             |
| all          |             | 36      | 24,431 | 242        | 328.1                | 100.0             |

| fire_group   | veg_group   | fire_name                           | sampled   | kept   | effective_n   | share_to_target   |
|:-------------|:------------|:------------------------------------|:----------|:-------|:--------------|:------------------|
| older        | forest      | AMERICAN RIVER COMPLEX (GOVERNMENT) | 1,000     | 967    | 775.0         | 1.000             |
| older        | forest      | CORRAL                              | 1,000     | 248    | 194.6         | 1.000             |
| older        | forest      | CUB COMPLEX (CUB)                   | 1,000     | 988    | 827.4         | 1.000             |
| older        | forest      | HAT CREEK COMPLEX (SUGARLOAF)       | 1,000     | 841    | 368.0         | 1.000             |
| older        | forest      | HONEYDEW                            | 1,000     | 947    | 214.2         | 1.000             |
| older        | forest      | KNIGHT                              | 1,000     | 979    | 100.0         | 0.835             |
| older        | forest      | LIME COMPLEX (LIME)                 | 1,000     | 919    | 359.6         | 1.000             |
| older        | forest      | POWER                               | 1,000     | 912    | 273.8         | 1.000             |
| older        | forest      | SHEEP COMPLEX                       | 1,000     | 884    | 337.0         | 1.000             |
| older        | shrubland   | BULL                                | 1,000     | 745    | 100.0         | 0.993             |
| older        | shrubland   | COYOTE                              | 1,000     | 322    | 211.3         | 1.000             |
| older        | shrubland   | LA BREA                             | 1,000     | 559    | 496.8         | 1.000             |
| older        | shrubland   | MILLARD                             | 1,000     | 280    | 100.0         | 0.878             |
| older        | shrubland   | PINE                                | 1,000     | 437    | 297.8         | 1.000             |
| older        | shrubland   | RICO                                | 1,000     | 455    | 385.2         | 1.000             |
| older        | shrubland   | WALKER                              | 1,000     | 746    | 256.0         | 1.000             |
| older        | shrubland   | WILLIAMS                            | 1,000     | 524    | 259.9         | 1.000             |
| older        | shrubland   | WITCH                               | 1,000     | 245    | 161.4         | 1.000             |
| recent       | forest      | CARR                                | 1,000     | 842    | 752.0         | 1.000             |
| recent       | forest      | CASTLE                              | 1,000     | 670    | 542.6         | 1.000             |
| recent       | forest      | CREEK                               | 1,000     | 623    | 508.6         | 1.000             |
| recent       | forest      | DELTA                               | 1,000     | 948    | 725.0         | 1.000             |
| recent       | forest      | DONNELL                             | 1,000     | 761    | 233.0         | 1.000             |
| recent       | forest      | EL DORADO                           | 1,000     | 827    | 369.7         | 1.000             |
| recent       | forest      | FERGUSON                            | 1,000     | 967    | 337.3         | 1.000             |
| recent       | forest      | HIRZ                                | 1,000     | 991    | 661.5         | 1.000             |
| recent       | forest      | NORTH COMPLEX                       | 1,000     | 974    | 599.9         | 1.000             |
| recent       | forest      | RED SALMON COMPLEX                  | 1,000     | 934    | 534.8         | 1.000             |
| recent       | shrubland   | ALAMO                               | 1,000     | 242    | 231.1         | 1.000             |
| recent       | shrubland   | APPLE                               | 1,000     | 452    | 319.3         | 1.000             |
| recent       | shrubland   | BOBCAT                              | 1,000     | 482    | 314.1         | 1.000             |
| recent       | shrubland   | COUNTY                              | 1,000     | 709    | 375.7         | 1.000             |
| recent       | shrubland   | HOLY                                | 1,000     | 478    | 230.8         | 1.000             |
| recent       | shrubland   | LAKE                                | 1,000     | 433    | 102.5         | 1.000             |
| recent       | shrubland   | RANCH                               | 1,000     | 685    | 474.5         | 1.000             |
| recent       | shrubland   | THOMAS                              | 1,000     | 415    | 197.0         | 1.000             |

## Control points inside another study fire's perimeter

1,251 controls (999 kept) lie inside a different study fire's perimeter; none lies inside its own. Day 1 reported these overlapping pairs and changed no geometry. Inside an earlier fire: it burned more than 10 years before, which the ring rule allows. Inside a later fire: the control stays in the trend until that fire ends its natural record (`record_ended_by_it`, Part A date rule), then drops out. The SQL test controls_outside_perimeters checks both (decided Nov 8).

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

Kept points whose natural record ends before the last summer (2026). When a reburn and a management event end it in the same summer, the earlier date wins and ties count as management. `event_after_last_summer`: management dated after the 2026 summer; those records run to the end of the data and count as end_of_data (decided Nov 8).

| fire_group   | point_type   | kept_points   | ended_by_reburn   | ended_by_management   | event_after_last_summer   |
|:-------------|:-------------|:--------------|:------------------|:----------------------|:--------------------------|
| older        | burned       | 14,312        | 4.9%              | 6.2%                  | 5                         |
| older        | control      | 11,998        | 32.0%             | 6.2%                  | 28                        |
| recent       | burned       | 15,336        | 6.3%              | 1.7%                  | 15                        |
| recent       | control      | 12,433        | 17.6%             | 1.1%                  | 0                         |

## Gap summers (fewer than 3 clear scenes)

Share of kept points' natural summers in the pre-trend, baseline and post-fire periods with fewer than 3 clear scenes. Gaps are skipped, never filled. Many come from smoke, so they aren't random.

| fire_group   | summers   | gap_share   |
|:-------------|:----------|:------------|
| older        | 595,873   | 0.4%        |
| recent       | 349,017   | 0.7%        |

**By summer**

| summer_year   | summers   | all   | older   | recent   |
|:--------------|:----------|:------|:--------|:---------|
| 1,997         | 2,401     | 0.0%  | 0.0%    |          |
| 1,998         | 5,499     | 0.0%  | 0.0%    |          |
| 1,999         | 7,374     | 3.2%  | 3.2%    |          |
| 2,000         | 9,233     | 1.0%  | 1.0%    |          |
| 2,001         | 9,233     | 0.0%  | 0.0%    |          |
| 2,002         | 18,278    | 0.0%  | 0.0%    |          |
| 2,003         | 22,373    | 0.0%  | 0.0%    |          |
| 2,004         | 24,951    | 0.0%  | 0.0%    |          |
| 2,005         | 26,069    | 0.0%  | 0.0%    |          |
| 2,006         | 23,944    | 0.0%  | 0.0%    |          |
| 2,007         | 25,772    | 0.0%  | 0.0%    |          |
| 2,008         | 17,263    | 0.0%  | 0.0%    |          |
| 2,009         | 20,598    | 0.0%  | 0.0%    |          |
| 2,010         | 22,270    | 0.0%  | 0.0%    |          |
| 2,011         | 25,980    | 0.0%  | 0.0%    | 0.0%     |
| 2,012         | 38,678    | 2.2%  | 1.8%    | 2.8%     |
| 2,013         | 40,163    | 1.0%  | 1.6%    | 0.0%     |
| 2,014         | 47,749    | 0.4%  | 0.4%    | 0.3%     |
| 2,015         | 51,202    | 3.8%  | 2.4%    | 5.0%     |
| 2,016         | 50,886    | 0.9%  | 0.3%    | 1.3%     |
| 2,017         | 49,962    | 0.3%  | 0.0%    | 0.5%     |
| 2,018         | 38,555    | 0.0%  | 0.0%    | 0.0%     |
| 2,019         | 50,258    | 0.0%  | 0.1%    | 0.0%     |
| 2,020         | 40,814    | 0.0%  | 0.0%    | 0.0%     |
| 2,021         | 47,173    | 0.8%  | 0.9%    | 0.8%     |
| 2,022         | 46,720    | 0.1%  | 0.2%    | 0.0%     |
| 2,023         | 46,566    | 0.0%  | 0.0%    | 0.0%     |
| 2,024         | 46,014    | 0.0%  | 0.0%    | 0.0%     |
| 2,025         | 44,561    | 0.0%  | 0.0%    | 0.0%     |
| 2,026         | 44,351    | 0.0%  | 0.0%    | 0.0%     |

**By fire**

| fire_group   | fire_name                           | summers   | gap_share   |
|:-------------|:------------------------------------|:----------|:------------|
| older        | AMERICAN RIVER COMPLEX (GOVERNMENT) | 40,543    | 0.0%        |
| older        | BULL                                | 22,480    | 0.0%        |
| older        | CORRAL                              | 22,122    | 0.0%        |
| older        | COYOTE                              | 26,061    | 0.7%        |
| older        | CUB COMPLEX (CUB)                   | 43,012    | 0.0%        |
| older        | HAT CREEK COMPLEX (SUGARLOAF)       | 33,663    | 0.0%        |
| older        | HONEYDEW                            | 55,339    | 2.3%        |
| older        | KNIGHT                              | 44,307    | 0.0%        |
| older        | LA BREA                             | 29,733    | 0.2%        |
| older        | LIME COMPLEX (LIME)                 | 40,834    | 0.1%        |
| older        | MILLARD                             | 17,674    | 2.0%        |
| older        | PINE                                | 30,450    | 0.0%        |
| older        | POWER                               | 42,436    | 0.0%        |
| older        | RICO                                | 28,542    | 0.1%        |
| older        | SHEEP COMPLEX                       | 34,205    | 0.2%        |
| older        | WALKER                              | 32,973    | 0.0%        |
| older        | WILLIAMS                            | 37,377    | 0.0%        |
| older        | WITCH                               | 14,122    | 0.8%        |
| recent       | ALAMO                               | 12,375    | 0.0%        |
| recent       | APPLE                               | 13,974    | 5.8%        |
| recent       | BOBCAT                              | 14,519    | 0.0%        |
| recent       | CARR                                | 24,264    | 0.3%        |
| recent       | CASTLE                              | 17,404    | 0.0%        |
| recent       | COUNTY                              | 15,748    | 0.0%        |
| recent       | CREEK                               | 17,254    | 1.1%        |
| recent       | DELTA                               | 26,457    | 0.0%        |
| recent       | DONNELL                             | 23,385    | 0.2%        |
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

Kept controls' valid, natural summers can't be logged when the index is at or below 0, so they are left out of that index's trend fit. In all, 1,471 of 407,051 control-summers (0.36%) for NBR and 9 for NDVI. Fires with any:

| fire_group   | fire_name                     | control_summers   | nbr_at_or_below_0   | ndvi_at_or_below_0   | nbr_share   |
|:-------------|:------------------------------|:------------------|:--------------------|:---------------------|:------------|
| older        | BULL                          | 12,844            | 26                  | 0                    | 0.20%       |
| older        | CORRAL                        | 5,774             | 22                  | 0                    | 0.38%       |
| older        | COYOTE                        | 9,002             | 68                  | 0                    | 0.76%       |
| older        | HAT CREEK COMPLEX (SUGARLOAF) | 16,309            | 6                   | 0                    | 0.04%       |
| older        | HONEYDEW                      | 26,478            | 30                  | 0                    | 0.11%       |
| older        | KNIGHT                        | 21,518            | 2                   | 0                    | 0.01%       |
| older        | LA BREA                       | 11,856            | 272                 | 0                    | 2.29%       |
| older        | LIME COMPLEX (LIME)           | 19,317            | 4                   | 0                    | 0.02%       |
| older        | MILLARD                       | 5,325             | 9                   | 0                    | 0.17%       |
| older        | PINE                          | 10,138            | 127                 | 0                    | 1.25%       |
| older        | RICO                          | 11,814            | 435                 | 0                    | 3.68%       |
| older        | SHEEP COMPLEX                 | 13,292            | 2                   | 2                    | 0.02%       |
| older        | WALKER                        | 12,804            | 168                 | 0                    | 1.31%       |
| older        | WILLIAMS                      | 10,978            | 13                  | 0                    | 0.12%       |
| older        | WITCH                         | 5,872             | 59                  | 0                    | 1.00%       |
| recent       | ALAMO                         | 3,629             | 6                   | 0                    | 0.17%       |
| recent       | APPLE                         | 5,166             | 4                   | 0                    | 0.08%       |
| recent       | BOBCAT                        | 5,583             | 6                   | 0                    | 0.11%       |
| recent       | CARR                          | 11,447            | 1                   | 0                    | 0.01%       |
| recent       | CASTLE                        | 7,410             | 3                   | 0                    | 0.04%       |
| recent       | COUNTY                        | 7,404             | 98                  | 0                    | 1.32%       |
| recent       | CREEK                         | 7,208             | 2                   | 2                    | 0.03%       |
| recent       | DELTA                         | 12,859            | 1                   | 0                    | 0.01%       |
| recent       | DONNELL                       | 10,509            | 1                   | 3                    | 0.01%       |
| recent       | EL DORADO                     | 8,667             | 20                  | 0                    | 0.23%       |
| recent       | HIRZ                          | 13,356            | 1                   | 0                    | 0.01%       |
| recent       | HOLY                          | 6,284             | 8                   | 0                    | 0.13%       |
| recent       | LAKE                          | 5,168             | 13                  | 0                    | 0.25%       |
| recent       | NORTH COMPLEX                 | 10,615            | 2                   | 0                    | 0.02%       |
| recent       | RANCH                         | 8,081             | 38                  | 0                    | 0.47%       |
| recent       | THOMAS                        | 6,075             | 24                  | 2                    | 0.40%       |

## Thresholds by years-since-fire bin

Per bin: each fire's weighted 10th percentile of control RI (tau_f), partially pooled toward the bin's pool (tau_pooled). `single_median` is the median of Part B's one pooled threshold per fire (int_thresholds), kept as the comparison. A fire with no control-summers in a bin has no row for it (recent fires stop at 6-10).

| idx   | bin   | fires   | median_tau_f   | median_tau_pooled   | tau_pool   | sigma2_between   | min_w_f   | max_w_f   | min_controls   | single_median   |
|:------|:------|:--------|:---------------|:--------------------|:-----------|:-----------------|:----------|:----------|:---------------|:----------------|
| nbr   | 1-5   | 36      | 0.837          | 0.837               | 0.850      | 0.02808          | 0.355     | 1.000     | 242            | 0.828           |
| nbr   | 6-10  | 36      | 0.831          | 0.831               | 0.827      | 0.02809          | 0.688     | 1.000     | 242            | 0.828           |
| nbr   | 11-15 | 18      | 0.742          | 0.765               | 0.803      | 0.01511          | 0.442     | 0.999     | 172            | 0.828           |
| nbr   | 16+   | 18      | 0.738          | 0.746               | 0.792      | 0.01436          | 0.508     | 0.998     | 105            | 0.828           |
| ndvi  | 1-5   | 36      | 0.945          | 0.945               | 0.948      | 0.00035          | 0.568     | 0.991     | 242            | 0.934           |
| ndvi  | 6-10  | 36      | 0.937          | 0.937               | 0.937      | 0.00056          | 0.656     | 0.998     | 242            | 0.934           |
| ndvi  | 11-15 | 18      | 0.914          | 0.919               | 0.927      | 0.00049          | 0.169     | 0.989     | 172            | 0.934           |
| ndvi  | 16+   | 18      | 0.910          | 0.916               | 0.927      | 0.00043          | 0.287     | 0.990     | 105            | 0.934           |

**Fire-bins with fewer than 30 controls**

None.

## Recovery outcomes and censoring

Kept burned points. `exact`: recovered with a known year. `interval`: recovered, but a gap before the recovery year leaves its timing as an interval. `right_*`: not recovered, right-censored at the last summer where recovery is ruled out, by reason (whatever ended the natural record, else end_of_data). Rows of each table sum to 100%.

**By index and severity**

| idx   | severity_class   | severity_label   | points   | exact   | interval   | right_end_of_data   | right_reburn   | right_management   |
|:------|:-----------------|:-----------------|:---------|:--------|:-----------|:--------------------|:---------------|:-------------------|
| nbr   | 1                | unburned to low  | 6,027    | 73.4%   | 0.1%       | 21.3%               | 3.8%           | 1.4%               |
| nbr   | 2                | low              | 6,887    | 50.2%   | 0.1%       | 42.8%               | 4.6%           | 2.3%               |
| nbr   | 3                | moderate         | 8,021    | 42.7%   | 0.2%       | 49.6%               | 3.8%           | 3.7%               |
| nbr   | 4                | high             | 8,713    | 39.3%   | 0.3%       | 52.2%               | 2.8%           | 5.5%               |
| ndvi  | 1                | unburned to low  | 6,027    | 71.6%   | 0.1%       | 22.6%               | 4.2%           | 1.4%               |
| ndvi  | 2                | low              | 6,887    | 43.5%   | 0.1%       | 48.9%               | 5.2%           | 2.4%               |
| ndvi  | 3                | moderate         | 8,021    | 34.7%   | 0.2%       | 57.1%               | 4.2%           | 3.7%               |
| ndvi  | 4                | high             | 8,713    | 34.7%   | 0.2%       | 56.5%               | 3.0%           | 5.5%               |

**By index and fire group**

| idx   | fire_group   | points   | exact   | interval   | right_end_of_data   | right_reburn   | right_management   |
|:------|:-------------|:---------|:--------|:-----------|:--------------------|:---------------|:-------------------|
| nbr   | older        | 14,312   | 70.4%   | 0.3%       | 22.1%               | 1.6%           | 5.5%               |
| nbr   | recent       | 15,336   | 30.3%   | 0.0%       | 62.6%               | 5.6%           | 1.5%               |
| ndvi  | older        | 14,312   | 64.5%   | 0.3%       | 27.4%               | 2.2%           | 5.6%               |
| ndvi  | recent       | 15,336   | 25.4%   | 0.0%       | 67.2%               | 5.8%           | 1.5%               |

**By fire (NBR)**, with the share of points with no observed year-3 summer

| fire_group   | fire_name                           | points   | no_observed_y3   | exact   | interval   | right_end_of_data   | right_reburn   | right_management   |
|:-------------|:------------------------------------|:---------|:-----------------|:--------|:-----------|:--------------------|:---------------|:-------------------|
| older        | AMERICAN RIVER COMPLEX (GOVERNMENT) | 995      | 13.0%            | 38.6%   | 0.0%       | 43.9%               | 2.8%           | 14.7%              |
| older        | BULL                                | 440      | 0.0%             | 75.2%   | 0.0%       | 24.5%               | 0.2%           | 0.0%               |
| older        | CORRAL                              | 782      | 18.5%            | 51.7%   | 0.0%       | 29.8%               | 0.0%           | 18.5%              |
| older        | COYOTE                              | 586      | 0.0%             | 95.7%   | 0.2%       | 4.1%                | 0.0%           | 0.0%               |
| older        | CUB COMPLEX (CUB)                   | 990      | 1.2%             | 52.3%   | 0.0%       | 46.4%               | 0.0%           | 1.3%               |
| older        | HAT CREEK COMPLEX (SUGARLOAF)       | 841      | 11.1%            | 52.8%   | 0.0%       | 32.2%               | 0.7%           | 14.3%              |
| older        | HONEYDEW                            | 984      | 0.0%             | 49.9%   | 2.7%       | 47.4%               | 0.0%           | 0.0%               |
| older        | KNIGHT                              | 999      | 0.8%             | 83.2%   | 0.0%       | 16.4%               | 0.2%           | 0.2%               |
| older        | LA BREA                             | 784      | 5.9%             | 92.7%   | 0.5%       | 6.4%                | 0.3%           | 0.1%               |
| older        | LIME COMPLEX (LIME)                 | 954      | 6.7%             | 49.6%   | 0.0%       | 41.5%               | 1.6%           | 7.3%               |
| older        | MILLARD                             | 481      | 0.0%             | 87.3%   | 1.5%       | 8.3%                | 2.9%           | 0.0%               |
| older        | PINE                                | 730      | 0.0%             | 95.9%   | 0.0%       | 4.0%                | 0.1%           | 0.0%               |
| older        | POWER                               | 963      | 26.9%            | 55.2%   | 0.0%       | 12.1%               | 3.0%           | 29.6%              |
| older        | RICO                                | 643      | 0.0%             | 100.0%  | 0.0%       | 0.0%                | 0.0%           | 0.0%               |
| older        | SHEEP COMPLEX                       | 960      | 0.1%             | 66.0%   | 0.3%       | 32.5%               | 0.9%           | 0.2%               |
| older        | WALKER                              | 879      | 0.0%             | 93.3%   | 0.0%       | 2.4%                | 4.3%           | 0.0%               |
| older        | WILLIAMS                            | 969      | 7.2%             | 89.6%   | 0.0%       | 0.8%                | 9.1%           | 0.5%               |
| older        | WITCH                               | 332      | 0.6%             | 90.1%   | 2.1%       | 7.2%                | 0.0%           | 0.6%               |
| recent       | ALAMO                               | 583      | 0.0%             | 75.3%   | 0.0%       | 24.7%               | 0.0%           | 0.0%               |
| recent       | APPLE                               | 714      | 0.4%             | 15.5%   | 0.3%       | 83.8%               | 0.4%           | 0.0%               |
| recent       | BOBCAT                              | 746      | 0.3%             | 17.6%   | 0.0%       | 82.0%               | 0.0%           | 0.4%               |
| recent       | CARR                                | 920      | 0.9%             | 34.7%   | 0.0%       | 62.7%               | 2.2%           | 0.4%               |
| recent       | CASTLE                              | 854      | 4.4%             | 30.2%   | 0.0%       | 61.0%               | 3.4%           | 5.4%               |
| recent       | COUNTY                              | 929      | 71.7%            | 26.7%   | 0.0%       | 1.6%                | 71.7%          | 0.0%               |
| recent       | CREEK                               | 830      | 1.6%             | 24.6%   | 0.1%       | 72.2%               | 0.6%           | 2.5%               |
| recent       | DELTA                               | 981      | 2.2%             | 21.6%   | 0.0%       | 75.9%               | 2.2%           | 0.2%               |
| recent       | DONNELL                             | 943      | 5.2%             | 19.6%   | 0.0%       | 75.0%               | 0.2%           | 5.2%               |
| recent       | EL DORADO                           | 871      | 0.0%             | 9.3%    | 0.0%       | 90.7%               | 0.0%           | 0.0%               |
| recent       | FERGUSON                            | 962      | 1.9%             | 49.4%   | 0.0%       | 44.5%               | 4.9%           | 1.2%               |
| recent       | HIRZ                                | 996      | 0.5%             | 30.7%   | 0.0%       | 68.8%               | 0.5%           | 0.0%               |
| recent       | HOLY                                | 740      | 0.1%             | 52.4%   | 0.0%       | 39.7%               | 7.6%           | 0.3%               |
| recent       | LAKE                                | 752      | 3.2%             | 21.0%   | 0.0%       | 74.2%               | 0.0%           | 4.8%               |
| recent       | NORTH COMPLEX                       | 965      | 2.3%             | 18.9%   | 0.0%       | 77.8%               | 0.6%           | 2.7%               |
| recent       | RANCH                               | 882      | 0.8%             | 57.8%   | 0.0%       | 40.9%               | 0.2%           | 1.0%               |
| recent       | RED SALMON COMPLEX                  | 960      | 0.3%             | 11.9%   | 0.0%       | 86.6%               | 0.3%           | 1.2%               |
| recent       | THOMAS                              | 708      | 0.3%             | 45.8%   | 0.0%       | 53.2%               | 0.0%           | 1.0%               |

## Year-15 status, older fires

Points of recent fires are all `too_recent`. `spans_15`: the recovery interval includes year 15 but ends after it. `censored_before_15`: not recovered and censored before year 15 (by reburn or management, or rarely at the end of the data when the last summers are gaps).

| year15_status       | nbr   | ndvi   |
|:--------------------|:------|:-------|
| censored_before_15  | 1,012 | 1,065  |
| not_recovered_by_15 | 3,956 | 5,053  |
| recovered_by_15     | 9,344 | 8,194  |

## Burned points with no observed year-3 summer

Year 3 is unobserved when it is a gap or comes after the natural record ended.

| fire_group   | burned_points   | no_observed_y3   | gap_in_y3   | record_ended_before_y3   |
|:-------------|:----------------|:-----------------|:------------|:-------------------------|
| older        | 14,312          | 5.8%             | 0.3%        | 5.5%                     |
| recent       | 15,336          | 5.8%             | 0.0%        | 5.8%                     |
| all          | 29,648          | 5.8%             | 0.2%        | 5.6%                     |

## Disturbance flags (robustness input only)

Kept points flagged after year 2 for an NBR recovery-index drop of at least 0.2 that stays down the next observed summer while the fire's control trend moves less than 0.05. The main marts don't censor on it.

| fire_group   | veg_group   | point_type   | kept_points   | flagged   | median_flag_year   |
|:-------------|:------------|:-------------|:--------------|:----------|:-------------------|
| all          |             | burned       | 29,648        | 5.0%      | 9.0                |
| all          |             | control      | 24,431        | 6.4%      | 6.0                |
| older        | forest      | burned       | 8,468         | 4.3%      | 9.0                |
| older        | forest      | control      | 7,685         | 7.1%      | 8.0                |
| older        | shrubland   | burned       | 5,844         | 15.9%     | 14.0               |
| older        | shrubland   | control      | 4,313         | 14.0%     | 7.0                |
| recent       | forest      | burned       | 9,282         | 1.8%      | 4.0                |
| recent       | forest      | control      | 8,537         | 3.7%      | 5.0                |
| recent       | shrubland   | burned       | 6,054         | 0.5%      | 7.0                |
| recent       | shrubland   | control      | 3,896         | 2.7%      | 7.0                |

## Recovery under one threshold per fire (comparison)

The same 2-summer rule run against Part B's single pooled threshold per fire (int_thresholds) in every year instead of the binned thresholds. `changed_status`: recovered under one version and not the other.

| idx   | fire_group   | burned_points   | recovered_binned_only   | recovered_single_only   | both_other_year   | year15_status_changed   | changed_status   | changed_share   |
|:------|:-------------|:----------------|:------------------------|:------------------------|:------------------|:------------------------|:-----------------|:----------------|
| nbr   | all          | 29,648          | 855                     | 159                     | 2,982             | 624                     | 1,014            | 3.4%            |
| nbr   | older        | 14,312          | 650                     | 88                      | 2,612             | 624                     | 738              | 5.2%            |
| nbr   | recent       | 15,336          | 205                     | 71                      | 370               | 0                       | 276              | 1.8%            |
| ndvi  | all          | 29,648          | 736                     | 124                     | 2,824             | 624                     | 860              | 2.9%            |
| ndvi  | older        | 14,312          | 566                     | 58                      | 2,509             | 624                     | 624              | 4.4%            |
| ndvi  | recent       | 15,336          | 170                     | 66                      | 315               | 0                       | 236              | 1.5%            |
