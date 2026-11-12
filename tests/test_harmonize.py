"""ETM+ to OLI harmonization (extract/harmonize.py).

Known answer, Landsat 7 red 0.1, NIR 0.3, SWIR2 0.1 (raw NDVI and NBR both
0.2 / 0.4 = 0.5), worked by hand from Roy et al. (2016) Table 2,
OLI = intercept + slope x ETM+:

  OLS  red   0.0061 + 0.9047 x 0.1 = 0.09657
       NIR   0.0412 + 0.8462 x 0.3 = 0.29506
       SWIR2 0.0172 + 0.9071 x 0.1 = 0.10791
       NBR  = (0.29506 - 0.10791) / (0.29506 + 0.10791) = 0.18715 / 0.40297 = 0.4644266
       NDVI = (0.29506 - 0.09657) / (0.29506 + 0.09657) = 0.19849 / 0.39163 = 0.5068304
  RMA  red   -0.0022 + 0.9825 x 0.1 = 0.09605
       NIR   -0.0021 + 1.0073 x 0.3 = 0.30009
       SWIR2  0.0029 + 0.9949 x 0.1 = 0.10239
       NBR  = 0.19770 / 0.40248 = 0.4912045
       NDVI = 0.20404 / 0.39614 = 0.5150704

Landsat 5 gets the same transform; Landsat 8 and 9 come back unchanged.
The Earth Engine test runs the server-side transform on a constant image and
must give the same numbers; it runs only with pytest --ee, and is skipped
(with the reason shown) when Earth Engine can't be initialized.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extract"))
import harmonize as hz  # noqa: E402

RAW = {"red": 0.1, "nir": 0.3, "swir2": 0.1}
OLS = {"red": 0.09657, "nir": 0.29506, "swir2": 0.10791}
RMA = {"red": 0.09605, "nir": 0.30009, "swir2": 0.10239}
OLS_NBR, OLS_NDVI = 0.4644266, 0.5068304
RMA_NBR, RMA_NDVI = 0.4912045, 0.5150704


@pytest.mark.parametrize("sensor", ["L5", "L7"])
@pytest.mark.parametrize("method, bands, nbr, ndvi", [("ols", OLS, OLS_NBR, OLS_NDVI),
                                                       ("rma", RMA, RMA_NBR, RMA_NDVI)])
def test_known_answer(sensor, method, bands, nbr, ndvi):
    out = hz.harmonize_values(RAW, sensor, method)
    for b in hz.BANDS:
        assert out[b] == pytest.approx(bands[b], abs=1e-12)
    assert hz.nbr(out["nir"], out["swir2"]) == pytest.approx(nbr, abs=1e-7)
    assert hz.ndvi(out["red"], out["nir"]) == pytest.approx(ndvi, abs=1e-7)


def test_raw_indices():
    assert hz.nbr(0.3, 0.1) == pytest.approx(0.5)
    assert hz.ndvi(0.1, 0.3) == pytest.approx(0.5)


@pytest.mark.parametrize("sensor", ["L8", "L9"])
@pytest.mark.parametrize("method", ["ols", "rma"])
def test_landsat_8_and_9_untouched(sensor, method):
    arrays = {"red": np.array([0.05, 0.1]), "nir": np.array([0.2, 0.3]),
              "swir2": np.array([0.08, 0.1])}
    out = hz.harmonize_values(arrays, sensor, method)
    for b in hz.BANDS:
        np.testing.assert_array_equal(out[b], arrays[b])


def test_works_on_arrays():
    out = hz.harmonize_values({b: np.array([v, v]) for b, v in RAW.items()}, "L7", "ols")
    np.testing.assert_allclose(out["nir"], [0.29506, 0.29506], atol=1e-12)


def test_unknown_sensor_or_method():
    with pytest.raises(ValueError):
        hz.harmonize_values(RAW, "L4", "ols")
    with pytest.raises(ValueError):
        hz.harmonize_values(RAW, "L7", "tutorial")


def test_coefficients_are_table_2():
    """The constants as printed in Roy et al. (2016) Table 2 (slope, intercept)."""
    assert hz.COEFFICIENTS["ols"] == {"red": (0.9047, 0.0061), "nir": (0.8462, 0.0412),
                                      "swir2": (0.9071, 0.0172)}
    assert hz.COEFFICIENTS["rma"] == {"red": (0.9825, -0.0022), "nir": (1.0073, -0.0021),
                                      "swir2": (0.9949, 0.0029)}


@pytest.fixture(scope="module")
def ee(request):
    if not request.config.getoption("--ee"):
        pytest.skip("Earth Engine tests run only with pytest --ee")
    try:
        import ee as ee_module
        ee_module.Initialize(project=hz.EE_PROJECT)
    except Exception as error:  # no network or no credentials
        pytest.skip(f"Earth Engine not available: {error}")
    return ee_module


def sample_constant(ee, values):
    image = ee.Image.constant([values[b] for b in hz.BANDS]).rename(list(hz.BANDS))
    return image, ee.Geometry.Point([-120.0, 38.0])


def first(ee, image, point):
    return image.reduceRegion(ee.Reducer.first(), point, 30).getInfo()


@pytest.mark.parametrize("method, bands", [("ols", OLS), ("rma", RMA)])
def test_earth_engine_known_answer(ee, method, bands):
    image, point = sample_constant(ee, RAW)
    out = first(ee, hz.harmonize_image(image, "L7", method), point)
    for b in hz.BANDS:
        assert out[b] == pytest.approx(bands[b], abs=1e-7)


@pytest.mark.parametrize("sensor", ["L8", "L9"])
def test_earth_engine_landsat_8_and_9_untouched(ee, sensor):
    image, point = sample_constant(ee, RAW)
    out = first(ee, hz.harmonize_image(image, sensor, "ols"), point)
    for b in hz.BANDS:
        assert out[b] == pytest.approx(RAW[b], abs=1e-12)
