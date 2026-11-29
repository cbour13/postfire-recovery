# Reference list for the post-fire recovery project

Compiled Nov 18, 2026 from every paper, method source and data product discussed while planning the project.

How to read the status column:

- **Checked:** the citation was confirmed on the publisher's or indexer's page on Nov 18.
- **Standard:** a widely cited reference given from the planning chat's knowledge. It was not re-checked online, because the citation database was not reachable. Spot-check the DOI when adding it.

Rule for this project (Nov 17): methods are cited; no other study's numbers or results are copied. Papers in section D are cited in words only, for context.

## A. Methods used in the analysis

| Reference | Used for | Status |
|---|---|---|
| Martín-Ortiz, P., Iranzo, C., Borini Alves, D., Montorio, R., & Pérez-Cabello, F. (2026). Effect of baseline definition on post-fire resilience metrics derived from Landsat time series in *Pinus halepensis*. *Remote Sensing*, 18(9), 1352. https://doi.org/10.3390/rs18091352 | Empirical recovery threshold, persistence requirement, comparison of baselines | Checked (read in full Nov 17) |
| Chen, S., Wang, J., Liu, Q., Liang, X., Liu, R., Qin, P., Yuan, J., Wei, J., Yuan, S., Huang, H., & Gong, P. (2024). Global 30 m seamless data cube (2000–2022) of land surface reflectance generated from Landsat 5, 7, 8, and 9 and MODIS Terra constellations. *Earth System Science Data*, 16(11), 5449–5475. https://doi.org/10.5194/essd-16-5449-2024 | Per-band calibration between Landsat sensors (adapted for NDVI) | Checked |
| Roy, D. P., Kovalskyy, V., Zhang, H., Vermote, E. F., Yan, L., Kumar, S. S., & Egorov, A. V. (2016). Characterization of Landsat-7 to Landsat-8 reflective wavelength and normalized difference vegetation index continuity. *Remote Sensing of Environment*, 185, 57–70. https://doi.org/10.1016/j.rse.2015.12.024 | Band coefficients inside the stored NDVI, kept only in the labelled stored-NDVI comparison build | Checked |
| Roy, D. P., Zhang, H. K., Ju, J., Gomez-Dans, J. L., Lewis, P. E., Schaaf, C. B., Sun, Q., Li, J., Huang, H., & Kovalskyy, V. (2016). A general method to normalize Landsat reflectance data to nadir BRDF adjusted reflectance. *Remote Sensing of Environment*, 176, 255–271. https://doi.org/10.1016/j.rse.2016.01.023 | BRDF normalization, tested in two band candidates and not adopted | Standard |
| Ju, J., Zhou, Q., Freitag, B., Roy, D., Zhang, H., Sridhar, M., Mandel, J., Arab, S., Schmidt, G. L., Crawford, C., Gascon, F., Strobl, P., Masek, J. G., & Neigh, C. (2025). The Harmonized Landsat and Sentinel-2 version 2.0 surface reflectance dataset. *Remote Sensing of Environment*, 324, 114723. https://doi.org/10.1016/j.rse.2025.114723 | Normalization target for the BRDF candidates | Checked |
| Ju, J., Neigh, C., Sridhar, M., Claverie, M., Skakun, S., Roger, J.-C., Vermote, E., Dungan, J., & Ashokkumar, L. Harmonized Landsat and Sentinel-2 (HLS) Product User Guide, Version 2.0 (last updated April 2026). NASA LP DAAC. https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf | Normalization target for the BRDF candidates | Checked |
| Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing agreement between two methods of clinical measurement. *The Lancet*, 327(8476), 307–310. https://doi.org/10.1016/S0140-6736(86)90837-8 | NBR calibration: the difference between the two satellites set against their mean (the paper plots the difference against the mean; it fits no regression, as its text on the authors' page, https://www-users.york.ac.uk/~mb55/meas/ba.htm, read Nov 22, shows) | Standard |
| Bland, J. M., & Altman, D. G. (1999). Measuring agreement in method comparison studies. *Statistical Methods in Medical Research*, 8, 135–160. | NBR calibration: the difference regressed on the mean (added Nov 22 at Christian's instruction) | Checked Nov 22 on the authors' own pages. The details (authors, year, title, journal, volume 8, pages 135–160; no issue or DOI given) are from their bibliography, https://www-users.york.ac.uk/~mb55/meas/comref.htm. The attribution of the regression method is from https://www-users.york.ac.uk/~mb55/meas/glucose.htm, which says "A better fit can be found by using a regression method (Bland and Altman 1999)" and then regresses the difference on the average. The paper's full text is not on the authors' site and was not read |
| Key, C. H., & Benson, N. C. (2006). Landscape assessment (LA): Sampling and analysis methods. In D. C. Lutes et al. (Eds.), *FIREMON: Fire Effects Monitoring and Inventory System* (Gen. Tech. Rep. RMRS-GTR-164-CD, pp. LA-1–LA-55). USDA Forest Service, Rocky Mountain Research Station. | NBR definition | Standard |
| Rouse, J. W., Haas, R. H., Schell, J. A., & Deering, D. W. (1974). Monitoring vegetation systems in the Great Plains with ERTS. In *Third Earth Resources Technology Satellite-1 Symposium* (NASA SP-351, Vol. 1, pp. 309–317). NASA. | NDVI definition | Standard |
| Hainmueller, J. (2012). Entropy balancing for causal effects: A multivariate reweighting method to produce balanced samples in observational studies. *Political Analysis*, 20(1), 25–46. https://doi.org/10.1093/pan/mpr025 | Control weights | Standard |
| Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217–1241. https://doi.org/10.1214/aos/1176347265 | Spatial block bootstrap | Standard |
| Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. *The Review of Economics and Statistics*, 90(3), 414–427. https://doi.org/10.1162/rest.90.3.414 | Wild cluster bootstrap | Standard |
| Webb, M. D. (2023). Reworking wild bootstrap-based inference for clustered errors. *Canadian Journal of Economics*, 56(3), 839–858. (First circulated as Queen's Economics Department Working Paper 1315, 2014.) | Webb six-point weights | Checked |
| Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). Robust inference with multiway clustering. *Journal of Business & Economic Statistics*, 29(2), 238–249. https://doi.org/10.1198/jbes.2010.07136 | Two-way clustered errors in the rain model | Standard |
| Bell, R. M., & McCaffrey, D. F. (2002). Bias reduction in standard errors for linear regression with multi-stage samples. *Survey Methodology*, 28(2), 169–181. | CR2 standard errors | Standard |
| Pustejovsky, J. E., & Tipton, E. (2018). Small-sample methods for cluster-robust variance estimation and hypothesis testing in fixed effects models. *Journal of Business & Economic Statistics*, 36(4), 672–683. https://doi.org/10.1080/07350015.2016.1247004 | CR2 with small-sample tests | Standard |
| Conley, T. G. (1999). GMM estimation with cross sectional dependence. *Journal of Econometrics*, 92(1), 1–45. https://doi.org/10.1016/S0304-4076(98)00084-0 | Spatial (Conley) standard errors | Standard |
| Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70. | Holm adjustment | Standard |
| Kaplan, E. L., & Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*, 53(282), 457–481. https://doi.org/10.1080/01621459.1958.10501452 | Time to recovery | Standard |
| Robins, J. M., & Finkelstein, D. M. (2000). Correcting for noncompliance and dependent censoring in an AIDS clinical trial with inverse probability of censoring weighted (IPCW) log-rank tests. *Biometrics*, 56(3), 779–788. https://doi.org/10.1111/j.0006-341X.2000.00779.x | Censoring weights | Standard |
| Prentice, R. L., & Gloeckler, L. A. (1978). Regression analysis of grouped survival data with application to breast cancer data. *Biometrics*, 34(1), 57–67. https://doi.org/10.2307/2529588 | Discrete-time hazard model | Standard |
| Rambachan, A., & Roth, J. (2023). A more credible approach to parallel trends. *The Review of Economic Studies*, 90(5), 2555–2591. https://doi.org/10.1093/restud/rdad018 | Sensitivity bounds (HonestDiD) | Standard |
| Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics*, 35(1), 73–101. https://doi.org/10.1214/aoms/1177703732 | Huber regression check | Standard |
| Knapp, G., & Hartung, J. (2003). Improved tests for a random effects meta-regression with a single covariate. *Statistics in Medicine*, 22(17), 2693–2710. https://doi.org/10.1002/sim.1482 | Random-effects stage 2 | Standard |
| Viechtbauer, W. (2010). Conducting meta-analyses in R with the metafor package. *Journal of Statistical Software*, 36(3), 1–48. https://doi.org/10.18637/jss.v036.i03 | Random-effects stage 2 (software) | Standard |
| Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). *Crop evapotranspiration: Guidelines for computing crop water requirements* (FAO Irrigation and Drainage Paper 56). FAO. | Reference evapotranspiration in the rain model | Standard |
| Spencer, J. W. (1971). Fourier series representation of the position of the sun. *Search*, 2(5), 172. | Solar position in the BRDF code | Standard |
| Roujean, J.-L., Leroy, M., & Deschamps, P.-Y. (1992). A bidirectional reflectance model of the Earth's surface for the correction of remote sensing data. *Journal of Geophysical Research: Atmospheres*, 97(D18), 20455–20468. https://doi.org/10.1029/92JD01411 | BRDF kernels | Standard |
| Lucht, W., Schaaf, C. B., & Strahler, A. H. (2000). An algorithm for the retrieval of albedo from space using semiempirical BRDF models. *IEEE Transactions on Geoscience and Remote Sensing*, 38(2), 977–998. https://doi.org/10.1109/36.841980 | BRDF kernels | Standard |
| Strahler, A. H., Muller, J.-P., Lucht, W., Schaaf, C. B., Tsang, T., Gao, F., Li, X., Lewis, P., & Barnsley, M. J. (1999). MODIS BRDF/Albedo Product: Algorithm Theoretical Basis Document, Version 5.0. NASA EOS-MODIS. https://lpdaac.usgs.gov/documents/97/MCD43_ATBD.pdf | Kernel formulas in extract/brdf.py | Checked |
| Kennedy, R. E., Yang, Z., & Cohen, W. B. (2010). Detecting trends in forest disturbance and recovery using yearly Landsat time series: 1. LandTrendr — Temporal segmentation algorithms. *Remote Sensing of Environment*, 114(12), 2897–2910. https://doi.org/10.1016/j.rse.2010.07.008 | LandTrendr cross-check | Standard |
| Kennedy, R. E., Yang, Z., Gorelick, N., Braaten, J., Cavalcante, L., Cohen, W. B., & Healey, S. (2018). Implementation of the LandTrendr algorithm on Google Earth Engine. *Remote Sensing*, 10(5), 691. https://doi.org/10.3390/rs10050691 | LandTrendr on Earth Engine | Checked |
| Pickell, P. D., Hermosilla, T., Frazier, R. J., Coops, N. C., & Wulder, M. A. (2016). Forest recovery trends derived from Landsat time series for North American boreal forests. *International Journal of Remote Sensing*, 37(1), 138–149. | 80%-of-pre-fire recovery rule in the LandTrendr cross-check | Checked (no DOI on the page) |

## B. Model methods

| Reference | Used for | Status |
|---|---|---|
| Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth. | One-standard-error rule | Standard |
| Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer. | One-standard-error rule, cross-validation | Standard |
| Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239–281. https://doi.org/10.1023/A:1024068626366 | Corrected resampled t-test | Standard |
| Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of significance tests for comparing learning algorithms. In *Advances in Knowledge Discovery and Data Mining (PAKDD 2004)*, Lecture Notes in Computer Science 3056 (pp. 3–12). Springer. | Repeated cross-validation test | Standard |
| Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324 | Permutation importance | Standard |
| Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. | Logistic, L2 logistic and histogram gradient boosting | Standard |

## C. Data products

Cite each from its official landing page, with the exact version and access date already recorded in the project. Papers are given where a standard one exists.

| Product | Reference | Status |
|---|---|---|
| MTBS perimeters and severity mosaics (Earth Engine copy from the USDA Forest Service) | Eidenshink, J., Schwind, B., Brewer, K., Zhu, Z.-L., Quayle, B., & Howard, S. (2007). A project for monitoring trends in burn severity. *Fire Ecology*, 3(1), 3–21. https://doi.org/10.4996/fireecology.0301003 | Standard. Use it for the two MTBS statements (classes come from the NBR drop; class 1 is "unburned to low"), and confirm the class wording against the mosaic metadata. |
| Landsat Collection 2 Level-2 and Level-1 angle bands | U.S. Geological Survey landing page and product guide, version as recorded | From project records |
| gridMET | Abatzoglou, J. T. (2013). Development of gridded surface meteorological data for ecological applications and modelling. *International Journal of Climatology*, 33(1), 121–131. https://doi.org/10.1002/joc.3413 | Standard |
| PRISM 1991–2020 normals | PRISM Climate Group, Oregon State University, https://prism.oregonstate.edu, with the data date recorded in the project | From project records |
| CSRL soil properties, 800 m | Walkinshaw, M., O'Geen, A. T., & Beaudette, D. E. (2020). Soil Properties. California Soil Resource Lab. https://casoilresource.lawr.ucdavis.edu/soil-properties/ (aggregated from USDA-NCSS soil survey data, SSURGO backfilled with STATSGO) | Checked |
| NLCD 2019 | USGS / MRLC NLCD 2019 data release, version as recorded | From project records |
| SRTM elevation | Farr, T. G., et al. (2007). The Shuttle Radar Topography Mission. *Reviews of Geophysics*, 45(2), RG2004. https://doi.org/10.1029/2005RG000183 | Standard |
| JRC Global Surface Water | Pekel, J.-F., Cottam, A., Gorelick, N., & Belward, A. S. (2016). High-resolution mapping of global surface water and its long-term changes. *Nature*, 540, 418–422. https://doi.org/10.1038/nature20584 | Standard |
| MODIS MCD43A4 Version 6.1 | NASA LP DAAC. https://doi.org/10.5067/MODIS/MCD43A4.061 | Checked |
| CAL FIRE perimeters; land ownership | CAL FIRE FRAP landing pages, version as recorded | From project records |
| USDA Forest Service FACTS | Forest Service landing page, extract date as recorded | From project records |
| PAD-US 4.1 | U.S. Geological Survey (USGS) Gap Analysis Project (GAP), 2024, Protected Areas Database of the United States (PAD-US) 4.1: U.S. Geological Survey (USGS), https://doi.org/10.5066/P96WBCHS (the same file dates version 4.1 "Revised - March 2025") | Checked against the file on disk (`data/external/padus/VersHist-PAD-US.txt`) |
| TIGER state boundary | U.S. Census Bureau, vintage as recorded | From project records |
| EPA Level III ecoregions | Omernik, J. M., & Griffith, G. E. (2014). Ecoregions of the conterminous United States: Evolution of a hierarchical spatial framework. *Environmental Management*, 54(6), 1249–1266. https://doi.org/10.1007/s00267-014-0364-1 | Standard |
| Google Earth Engine | Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment*, 202, 18–27. https://doi.org/10.1016/j.rse.2017.06.031 | Standard |

## D. Published findings discussed for context (words only, no numbers)

| Reference | Discussed for | Status |
|---|---|---|
| Stewart, J. A. E., van Mantgem, P. J., Young, D. J. N., Shive, K. L., Preisler, H. K., Das, A. J., Stephenson, N. L., Keeley, J. E., Safford, H. D., Wright, M. C., Welch, K. R., & Thorne, J. H. (2021). Effects of postfire climate and seed availability on postfire conifer regeneration. *Ecological Applications*, 31(3), e02280. https://doi.org/10.1002/eap.2280 | Post-fire moisture and regeneration | Checked |
| Celebrezze, J. V., Franz, M. C., Andrus, R. A., Stahl, A. T., Steen-Adams, M., & Meddens, A. J. H. (2024). A fast spectral recovery does not necessarily indicate post-fire forest recovery. *Fire Ecology*, 20, 54. https://doi.org/10.1186/s42408-024-00288-6 | Whether NBR's recovery separates regrowing forest from shrubs; evidence from outside California (Blue Mountains, Oregon and Washington) | Checked (main text read in full Nov 29; supplement not read) |
| Bright, B. C., Hudak, A. T., Kennedy, R. E., Braaten, J. D., & Henareh Khalyani, A. (2019). Examining post-fire vegetation recovery with Landsat time series analysis in three western North American forest types. *Fire Ecology*, 15, 8. https://doi.org/10.1186/s42408-018-0021-9 | Climate and Landsat-measured recovery | Checked (read in full Nov 22) |
| Stevens-Rumann, C. S., Kemp, K. B., Higuera, P. E., Harvey, B. J., Rother, M. T., Donato, D. C., Morgan, P., & Veblen, T. T. (2018). Evidence for declining forest resilience to wildfires under climate change. *Ecology Letters*, 21(2), 243–252. https://doi.org/10.1111/ele.12889 | Declining regeneration in recent fires | Standard |
| Hislop, S., Jones, S., Soto-Berelov, M., Skidmore, A., Haywood, A., & Nguyen, T. H. (2018). Using Landsat spectral indices in time-series to assess wildfire disturbance and recovery. *Remote Sensing*, 10(3), 460. https://doi.org/10.3390/rs10030460 | NDVI showing recovery sooner than NBR | Checked (read in full Nov 22) |

## Statements with no source

Keep these out unless a source is found:

- Replanting usually happens 1 to 3 years after a fire (old model card).
- Landsat's published nominal crossing time of 10:00 (cite the USGS Landsat mission page if kept).
- The northness index: cos(aspect) x sin(slope), as computed; no standard source.
- "The 0.005 tolerance was stricter than published practice" is Christian's own statement of Nov 16, and is attributed to him as such.
