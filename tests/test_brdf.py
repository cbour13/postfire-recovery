"""extract/brdf.py: the c-factor BRDF normalization of Roy et al. (2016), RSE
176, Eq. (1) and Eq. (7), with the RossThick and LiSparse-Reciprocal kernels
as defined in the MODIS BRDF/Albedo ATBD (Strahler et al., 1999; h/b = 2,
b/r = 1) and the fixed coefficients of Roy's Table 5 (calibration/
brdf_roy2016.csv). The normalization target, chosen before any band fit,
follows HLS v2.0: nadir view, solar zenith at Landsat's nominal overpass time
for the point's latitude and date. Written before the code.

Hand-worked (angles in degrees):
  Kernels at nadir sun and nadir view: both 0, so the modelled reflectance is
    f_iso.
  Sun 30 degrees, nadir view, any azimuth: the phase angle is 30 degrees;
    K_vol = [(pi/2 - 0.523599) 0.866025 + 0.5] / (0.866025 + 1) - pi/4
          = 1.406909 / 1.866025 - 0.785398 = -0.031443.
    K_geo with primed angles equal to the angles (b/r = 1): D = tan 30 =
    0.577350; cos t = 2 x 0.577350 / (1.154701 + 1) = 0.535898, t = 1.005224,
    sin t = 0.844283; O = (t - sin t cos t)(sec 30 + sec 0) / pi
          = 0.552775 x 2.154701 / pi = 0.379129;
    K_geo = O - sec 30 - sec 0 + 0.5 (1 + cos 30) sec 30 sec 0
          = 0.379129 - 2.154701 + 1.077350 = -0.698221.
  Sun 30, view 7.5, relative azimuth 0 (principal plane, phase angle 22.5):
    K_vol = (1.178097 x 0.923880 + 0.382683) / 1.857470 - 0.785398 = 0.00660;
    D = sqrt(0.333333 + 0.017332 - 0.152021) = 0.445695, cos t = 0.412045,
    t = 1.146146, O = 0.530717, K_geo = 0.530717 - 2.163330 + 1.120337
    = -0.51228 (worked to about 1e-4). The kernels are reciprocal: swapping
    the sun and view angles leaves them unchanged.
  c-factor, observed sun 30 and nadir view, target nadir sun and view:
    red   0.1690 / (0.1690 - 0.0574 x 0.031443 - 0.0227 x 0.698221) = 1.116649
    NIR   0.3093 / (0.3093 - 0.1535 x 0.031443 - 0.0330 x 0.698221) = 1.099022
    SWIR2 0.2658 / (0.2658 - 0.0639 x 0.031443 - 0.0387 x 0.698221) = 1.122611
    and a red reflectance of 0.1 becomes 0.1116649. Observed equal to target
    gives c = 1 exactly.
  Overpass: at the equator the descending node is at 10:00 mean local solar
    time; at 37 N, with inclination 98.2, the pass is east of the node by
    atan(cos 98.2 x tan(-37.45)) = 6.235 degrees, 24.9 minutes later: 10.415 h.
  Solar geometry: at hour angle 0 the zenith is |latitude - declination|
    (37 N, declination 0: 37; declination 23.44: 13.56); at the equator with
    declination 0 and hour angle 30 the zenith is 30. Declination on day 172
    (June 21) is 23.44 within 0.1; the equation of time is about -14.2 minutes
    on day 42 and about +16.4 on day 307, within 1 minute.
  Relative azimuth: |120 - 300| folds to 180; |10 - 350| folds to 20.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import brdf  # noqa: E402


def test_coefficients_come_from_the_tracked_file():
    table = pd.read_csv(ROOT / "calibration" / "brdf_roy2016.csv")
    assert list(table["band"]) == ["red", "nir", "swir2"]
    c = brdf.coefficients()
    assert c["red"] == (0.1690, 0.0227, 0.0574)
    assert c["nir"] == (0.3093, 0.0330, 0.1535)
    assert c["swir2"] == (0.2658, 0.0387, 0.0639)
    assert brdf.H_B == 2.0 and brdf.B_R == 1.0


def test_kernels_at_nadir_are_zero():
    k_vol, k_geo = brdf.kernels(0.0, 0.0, 0.0)
    assert k_vol == pytest.approx(0.0, abs=1e-12) and k_geo == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("phi", [0.0, 90.0, 180.0])
def test_kernels_sun_30_nadir_view_by_hand(phi):
    k_vol, k_geo = brdf.kernels(30.0, 0.0, phi)
    assert k_vol == pytest.approx(-0.031443, abs=2e-5)
    assert k_geo == pytest.approx(-0.698221, abs=2e-5)


def test_kernels_principal_plane_and_reciprocity():
    k_vol, k_geo = brdf.kernels(30.0, 7.5, 0.0)
    assert k_vol == pytest.approx(0.00660, abs=5e-4)
    assert k_geo == pytest.approx(-0.51228, abs=5e-4)
    assert brdf.kernels(30.0, 7.5, 60.0) == pytest.approx(brdf.kernels(7.5, 30.0, 60.0))
    assert brdf.kernels(30.0, 7.5, 0.0) != pytest.approx(brdf.kernels(30.0, 7.5, 180.0))


def test_c_factor_by_hand():
    assert brdf.c_factor("red", 30.0, 0.0, 0.0, 0.0) == pytest.approx(1.116649, abs=1e-4)
    assert brdf.c_factor("nir", 30.0, 0.0, 0.0, 0.0) == pytest.approx(1.099022, abs=1e-4)
    assert brdf.c_factor("swir2", 30.0, 0.0, 0.0, 0.0) == pytest.approx(1.122611, abs=1e-4)
    assert brdf.c_factor("red", 30.0, 5.0, 90.0, 30.0, 5.0, 90.0) == pytest.approx(1.0)
    assert brdf.normalize({"red": np.array([0.1])}, 30.0, 0.0, 0.0, 0.0)["red"] == pytest.approx(0.1116649, abs=1e-5)


def test_overpass_local_time_by_hand():
    # Worked for a 10:00 node: the equator at 10:00, 37 N 24.9 minutes later.
    assert brdf.overpass_lmst_h(0.0, node_lmst_h=10.0) == pytest.approx(10.0)
    assert brdf.overpass_lmst_h(37.0, node_lmst_h=10.0) == pytest.approx(10.415, abs=0.01)
    # The default node is 10:11 (the Landsat 8 and 9 crossing observed in the
    # one-fire export): everything 11 minutes later.
    assert brdf.NODE_LMST_H == pytest.approx(10.0 + 11.0 / 60.0)
    assert brdf.overpass_lmst_h(0.0) == pytest.approx(10.0 + 11.0 / 60.0)
    assert brdf.overpass_lmst_h(37.0) == pytest.approx(10.415 + 11.0 / 60.0, abs=0.01)
    assert brdf.overpass_lmst_h(37.0) > brdf.overpass_lmst_h(0.0)


def test_solar_geometry_by_hand():
    assert brdf.zenith_from_hour_angle(37.0, 0.0, 0.0) == pytest.approx(37.0)
    assert brdf.zenith_from_hour_angle(37.0, 23.44, 0.0) == pytest.approx(13.56)
    assert brdf.zenith_from_hour_angle(0.0, 0.0, 30.0) == pytest.approx(30.0)
    assert brdf.declination_deg(172) == pytest.approx(23.44, abs=0.1)
    assert brdf.equation_of_time_min(42) == pytest.approx(-14.2, abs=1.0)
    assert brdf.equation_of_time_min(307) == pytest.approx(16.4, abs=1.0)
    june = brdf.target_solar_zenith(37.0, pd.Timestamp("2015-06-21"))
    december = brdf.target_solar_zenith(37.0, pd.Timestamp("2015-12-21"))
    assert 20.0 < june < 35.0 and 60.0 < december < 75.0


def test_relative_azimuth_folds():
    assert brdf.relative_azimuth(120.0, 300.0) == pytest.approx(180.0)
    assert brdf.relative_azimuth(10.0, 350.0) == pytest.approx(20.0)
    assert brdf.relative_azimuth(np.array([0.0, 200.0]), np.array([90.0, 10.0])).tolist() == pytest.approx([90.0, 170.0])
