"""c-factor BRDF normalization of Landsat reflectance (for candidates 2 and 4,
the normalized ones, of the band-level calibration in the amendment to my
written plan for the second round of analysis, kept outside the repository),
after Roy et al. (2016), "A general method to normalize
Landsat reflectance data to nadir BRDF adjusted reflectance", Remote Sensing
of Environment 176, 255-271, read from the PDF on Nov 13, 2026.

Model, Roy Eq. (1) (RossThick-LiSparse-Reciprocal, Roujean et al. 1992; Lucht
et al. 2000): rho(band, sun, view) = f_iso + f_vol K_vol + f_geo K_geo, with
the kernels as defined in the MODIS BRDF/Albedo ATBD (Strahler et al., 1999,
section 2.2, read Nov 13): RossThick K_vol = [(pi/2 - xi) cos xi + sin xi] /
(cos theta_s + cos theta_v) - pi/4, cos xi = cos theta_s cos theta_v + sin
theta_s sin theta_v cos phi; LiSparse-Reciprocal K_geo = O - sec theta_s' -
sec theta_v' + (1 + cos xi') sec theta_s' sec theta_v' / 2, with O = (t - sin
t cos t)(sec theta_s' + sec theta_v') / pi, cos t = (h/b) sqrt(D^2 + (tan
theta_s' tan theta_v' sin phi)^2) / (sec theta_s' + sec theta_v') clamped to
[-1, 1], D = sqrt(tan^2 theta_s' + tan^2 theta_v' - 2 tan theta_s' tan
theta_v' cos phi), theta' = arctan((b/r) tan theta), h/b = 2 and b/r = 1 as in
MODIS processing.

Normalization, Roy Eq. (6): NBAR = c x rho_observed, with c from Eq. (7), c =
rho_model(target) / rho_model(observed); at nadir view the azimuth drops out.
Coefficients: Roy's Table 5 (global 12-month fixed MODIS parameters), red, NIR
and SWIR2, in calibration/brdf_roy2016.csv; Table 4 of Ju, Neigh, et al.,
Harmonized Landsat and Sentinel-2 (HLS) Product User Guide, Version 2.0,
prints the same numbers.

Target geometry (chosen before any band fit, following section 4.4 of Ju, Neigh, et
al., Harmonized Landsat and Sentinel-2 (HLS) Product User Guide, Version 2.0):
nadir view, and the solar zenith predicted for the Landsat overpass at each
point's latitude and date. How it is computed:
  * Overpass time: Landsat 8 and 9 cross the equator on the descending node
    at 10:11 mean local solar time, the crossing observed in this project's
    scene export. For a circular
    sun-synchronous orbit of inclination i = 98.2 degrees, the descending
    pass reaches latitude phi at argument w = -arcsin(sin phi / sin i) before
    the node and atan(cos i tan w) degrees of longitude east of it, so its
    mean local solar time is the node time plus that angle over 15 degrees
    per hour (Earth's rotation during the ten minutes to the node changes
    this by under 0.03 minutes and is ignored). At 37 N this gives 10:36.
  * Solar zenith: true solar time = mean local solar time + the equation of
    time; hour angle H = 15 (true solar time - 12) degrees; declination and
    the equation of time from Spencer's (1971) Fourier series in the day of
    year; cos z = sin phi sin delta + cos phi cos delta cos H.
  The export's per-pixel SZA at the actual acquisition times lets this solar
  position code be checked against USGS's angles (scene_export's report).

References (docs/references_checked.md):
  Roy, D. P., Zhang, H. K., Ju, J., Gomez-Dans, J. L., Lewis, P. E., Schaaf, C. B., Sun, Q.,
    Li, J., Huang, H., & Kovalskyy, V. (2016). A general method to normalize Landsat reflectance
    data to nadir BRDF adjusted reflectance. Remote Sensing of Environment, 176, 255–271.
    https://doi.org/10.1016/j.rse.2016.01.023
  Roujean, J.-L., Leroy, M., & Deschamps, P.-Y. (1992). A bidirectional reflectance model of
    the Earth's surface for the correction of remote sensing data. Journal of Geophysical
    Research: Atmospheres, 97(D18), 20455–20468. https://doi.org/10.1029/92JD01411
  Lucht, W., Schaaf, C. B., & Strahler, A. H. (2000). An algorithm for the retrieval of albedo
    from space using semiempirical BRDF models. IEEE Transactions on Geoscience and Remote
    Sensing, 38(2), 977–998. https://doi.org/10.1109/36.841980
  Strahler, A. H., Muller, J.-P., Lucht, W., Schaaf, C. B., Tsang, T., Gao, F., Li, X., Lewis,
    P., & Barnsley, M. J. (1999). MODIS BRDF/Albedo Product: Algorithm Theoretical Basis
    Document, Version 5.0. NASA EOS-MODIS. https://lpdaac.usgs.gov/documents/97/MCD43_ATBD.pdf
  Spencer, J. W. (1971). Fourier series representation of the position of the sun. Search,
    2(5), 172.
  Ju, J., Zhou, Q., Freitag, B., Roy, D., Zhang, H., Sridhar, M., Mandel, J., Arab, S.,
    Schmidt, G. L., Crawford, C., Gascon, F., Strobl, P., Masek, J. G., & Neigh, C. (2025). The
    Harmonized Landsat and Sentinel-2 version 2.0 surface reflectance dataset. Remote Sensing of
    Environment, 324, 114723. https://doi.org/10.1016/j.rse.2025.114723
  Ju, J., Neigh, C., Sridhar, M., Claverie, M., Skakun, S., Roger, J.-C., Vermote, E., Dungan,
    J., & Ashokkumar, L. Harmonized Landsat and Sentinel-2 (HLS) Product User Guide, Version 2.0
    (last updated April 2026). NASA LP DAAC.
    https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COEFFICIENTS_CSV = ROOT / "calibration" / "brdf_roy2016.csv"
H_B = 2.0          # crown height to centre-of-crown height ratio (MODIS processing)
B_R = 1.0          # crown vertical to horizontal radius ratio (spherical crowns)
NODE_LMST_H = 10.0 + 11.0 / 60.0   # 10:11, the Landsat 8 and 9 descending node observed in the
                                   # WITCH export
INCLINATION_DEG = 98.2       # Landsat sun-synchronous orbit
BANDS = ("red", "nir", "swir2")


def coefficients(path=COEFFICIENTS_CSV):
    """band -> (f_iso, f_geo, f_vol) from the tracked file."""
    t = pd.read_csv(path)
    return {r.band: (float(r.f_iso), float(r.f_geo), float(r.f_vol)) for r in t.itertuples()}


# ------------------------------------------------------------------ kernels
def kernels(theta_s, theta_v, phi):
    """RossThick K_vol and LiSparse-Reciprocal K_geo for sun zenith theta_s,
    view zenith theta_v and relative azimuth phi, all in degrees (arrays or
    scalars)."""
    ts, tv, ph = (np.radians(np.asarray(a, dtype=float)) for a in (theta_s, theta_v, phi))
    cos_xi = np.clip(np.cos(ts) * np.cos(tv) + np.sin(ts) * np.sin(tv) * np.cos(ph), -1.0, 1.0)
    xi = np.arccos(cos_xi)
    k_vol = ((np.pi / 2 - xi) * cos_xi + np.sin(xi)) / (np.cos(ts) + np.cos(tv)) - np.pi / 4

    tsp, tvp = np.arctan(B_R * np.tan(ts)), np.arctan(B_R * np.tan(tv))
    sec_s, sec_v = 1 / np.cos(tsp), 1 / np.cos(tvp)
    cos_xip = np.clip(np.cos(tsp) * np.cos(tvp) + np.sin(tsp) * np.sin(tvp) * np.cos(ph), -1.0, 1.0)
    d = np.sqrt(np.maximum(np.tan(tsp) ** 2 + np.tan(tvp) ** 2 - 2 * np.tan(tsp) * np.tan(tvp) * np.cos(ph), 0.0))
    cos_t = np.clip(H_B * np.sqrt(d ** 2 + (np.tan(tsp) * np.tan(tvp) * np.sin(ph)) ** 2) / (sec_s + sec_v), -1.0, 1.0)
    t = np.arccos(cos_t)
    overlap = (t - np.sin(t) * np.cos(t)) * (sec_s + sec_v) / np.pi
    k_geo = overlap - sec_s - sec_v + 0.5 * (1 + cos_xip) * sec_s * sec_v
    return k_vol, k_geo


def modelled(band, theta_s, theta_v, phi, coef=None):
    """Roy Eq. (1) for one band."""
    f_iso, f_geo, f_vol = (coef or coefficients())[band]
    k_vol, k_geo = kernels(theta_s, theta_v, phi)
    return f_iso + f_vol * k_vol + f_geo * k_geo


def c_factor(band, obs_sun, obs_view, obs_phi, target_sun, target_view=0.0, target_phi=0.0, coef=None):
    """Roy Eq. (7): modelled reflectance at the target geometry over the
    modelled reflectance at the observed one."""
    coef = coef or coefficients()
    return modelled(band, target_sun, target_view, target_phi, coef) / modelled(band, obs_sun, obs_view, obs_phi, coef)


def normalize(bands, obs_sun, obs_view, obs_phi, target_sun, coef=None):
    """NBAR for each band in `bands` (band -> reflectance array): the observed
    reflectance times its c-factor, nadir view at the target solar zenith."""
    coef = coef or coefficients()
    return {b: np.asarray(v, dtype=float) * c_factor(b, obs_sun, obs_view, obs_phi, target_sun, coef=coef)
            for b, v in bands.items()}


def relative_azimuth(sun_azimuth, view_azimuth):
    """|difference| folded into 0 to 180 degrees."""
    d = np.abs(np.asarray(sun_azimuth, dtype=float) - np.asarray(view_azimuth, dtype=float)) % 360.0
    return np.where(d > 180.0, 360.0 - d, d)


# ------------------------------------------------------------------ the target solar zenith
def overpass_lmst_h(latitude_deg, node_lmst_h=NODE_LMST_H, inclination_deg=INCLINATION_DEG):
    """Mean local solar time (hours) of the descending pass at a latitude."""
    phi, i = np.radians(np.asarray(latitude_deg, dtype=float)), np.radians(inclination_deg)
    w = -np.arcsin(np.clip(np.sin(phi) / np.sin(i), -1.0, 1.0))      # argument before the descending node
    east_of_node = np.degrees(np.arctan(np.cos(i) * np.tan(w)))      # degrees of longitude east of the node
    return node_lmst_h + east_of_node / 15.0


def _gamma(day_of_year):
    return 2 * np.pi * (np.asarray(day_of_year, dtype=float) - 1) / 365.0


def declination_deg(day_of_year):
    """Spencer (1971) series, in degrees."""
    g = _gamma(day_of_year)
    rad = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    return np.degrees(rad)


def equation_of_time_min(day_of_year):
    """Spencer (1971) series, true solar time minus mean solar time, minutes."""
    g = _gamma(day_of_year)
    return 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                     - 0.040849 * np.sin(2 * g))


def zenith_from_hour_angle(latitude_deg, declination, hour_angle_deg):
    phi, d, h = (np.radians(np.asarray(a, dtype=float)) for a in (latitude_deg, declination, hour_angle_deg))
    cos_z = np.clip(np.sin(phi) * np.sin(d) + np.cos(phi) * np.cos(d) * np.cos(h), -1.0, 1.0)
    return np.degrees(np.arccos(cos_z))


def solar_zenith_deg(latitude_deg, day_of_year, local_mean_solar_time_h):
    """Solar zenith at a latitude, day of year and mean local solar time."""
    true_solar_h = np.asarray(local_mean_solar_time_h, dtype=float) + equation_of_time_min(day_of_year) / 60.0
    hour_angle = 15.0 * (true_solar_h - 12.0)
    return zenith_from_hour_angle(latitude_deg, declination_deg(day_of_year), hour_angle)


def target_solar_zenith(latitude_deg, dates):
    """The normalization's solar zenith: the predicted value at the nominal
    Landsat overpass for each point's latitude and date."""
    doy = pd.DatetimeIndex(np.atleast_1d(pd.to_datetime(dates))).dayofyear.to_numpy()
    z = solar_zenith_deg(latitude_deg, doy, overpass_lmst_h(latitude_deg))
    return float(z[0]) if np.ndim(z) and z.size == 1 and np.ndim(latitude_deg) == 0 else z
