"""Landsat ETM+ to OLI surface reflectance harmonization.

Roy, D.P., Kovalskyy, V., Zhang, H.K., Vermote, E.F., Yan, L., Kumar, S.S.,
Egorov, A. (2016). Characterization of Landsat-7 to Landsat-8 reflective
wavelength and normalized difference vegetation index continuity. Remote
Sensing of Environment 185, 57-70. Table 2 (surface reflectance), for each
band OLI = intercept + slope x ETM+, on reflectance scaled 0 to 1:

  ols  ordinary least squares of OLI on ETM+, the paper's "transformation
       functions"; the transform used for the export (decided)
  rma  reduced major axis, the paper's symmetric line; computed in the
       harmonization check only, reported alongside (decided)

Applied to Landsat 5 and 7 red, NIR and SWIR2 after the Collection 2 scaling
and before any index or summer median; Landsat 5 TM is treated like ETM+.
Landsat 8 and 9 are never changed.

harmonize_values works on numbers or numpy arrays (for tests and checks);
harmonize_image builds the same transform in Earth Engine. scaled_reflectance
is the export's per-scene scaling and cloud mask, shared so the check and the
export mask scenes the same way.
"""
import ee

EE_PROJECT = "postfire-recovery-512320"
BANDS = ("red", "nir", "swir2")
# (slope, intercept) per band, as printed in Table 2.
COEFFICIENTS = {
    "ols": {"red": (0.9047, 0.0061), "nir": (0.8462, 0.0412), "swir2": (0.9071, 0.0172)},
    "rma": {"red": (0.9825, -0.0022), "nir": (1.0073, -0.0021), "swir2": (0.9949, 0.0029)},
}
ETM_LIKE = ("L5", "L7")       # harmonized
OLI_LIKE = ("L8", "L9")       # left as they are
SENSORS = {
    "L5": {"collection": "LANDSAT/LT05/C02/T1_L2", "red": "SR_B3", "nir": "SR_B4", "swir2": "SR_B7"},
    "L7": {"collection": "LANDSAT/LE07/C02/T1_L2", "red": "SR_B3", "nir": "SR_B4", "swir2": "SR_B7"},
    "L8": {"collection": "LANDSAT/LC08/C02/T1_L2", "red": "SR_B4", "nir": "SR_B5", "swir2": "SR_B7"},
    "L9": {"collection": "LANDSAT/LC09/C02/T1_L2", "red": "SR_B4", "nir": "SR_B5", "swir2": "SR_B7"},
}


def _check(sensor, method):
    if sensor not in ETM_LIKE + OLI_LIKE:
        raise ValueError(f"unknown sensor {sensor!r}")
    if method not in COEFFICIENTS:
        raise ValueError(f"unknown method {method!r}")


def harmonize_values(bands, sensor, method="ols"):
    """bands: band -> reflectance (number or array). A new dict; Landsat 8 and 9
    values are returned as they came."""
    _check(sensor, method)
    if sensor in OLI_LIKE:
        return {b: bands[b] for b in BANDS}
    return {b: COEFFICIENTS[method][b][0] * bands[b] + COEFFICIENTS[method][b][1] for b in BANDS}


def nbr(nir, swir2):
    return (nir - swir2) / (nir + swir2)


def ndvi(red, nir):
    return (nir - red) / (nir + red)


def harmonize_image(refl, sensor, method="ols"):
    """refl: an ee.Image with bands red, nir and swir2 (0 to 1). Landsat 8 and 9
    come back as the same image."""
    _check(sensor, method)
    if sensor in OLI_LIKE:
        return refl
    slopes = ee.Image.constant([COEFFICIENTS[method][b][0] for b in BANDS]).rename(list(BANDS))
    intercepts = ee.Image.constant([COEFFICIENTS[method][b][1] for b in BANDS]).rename(list(BANDS))
    return refl.select(list(BANDS)).multiply(slopes).add(intercepts)


def scaled_reflectance(image, sensor):
    """Red, NIR and SWIR2 surface reflectance of one scene, scaled to 0 to 1
    (x 0.0000275, then -0.2), with pixels flagged in QA_PIXEL bits 1 to 4
    (dilated cloud, cirrus, cloud, cloud shadow) masked, and kept only where all
    three bands are present: the export's rule (extract/ndvi_annual.py)."""
    spec = SENSORS[sensor]
    clear = image.select("QA_PIXEL").bitwiseAnd(0b11110).eq(0)
    refl = (image.select([spec["red"], spec["nir"], spec["swir2"]], list(BANDS))
            .multiply(0.0000275).add(-0.2).updateMask(clear))
    return refl.updateMask(refl.mask().reduce(ee.Reducer.min()))


def image_indices(refl, suffix=""):
    """NDVI and NBR of an ee.Image with bands red, nir and swir2, computed as the
    export does."""
    red, nir = refl.select("red"), refl.select("nir")
    return ee.Image.cat([nir.subtract(red).divide(nir.add(red)).rename("ndvi" + suffix),
                         refl.normalizedDifference(["nir", "swir2"]).rename("nbr" + suffix)])
