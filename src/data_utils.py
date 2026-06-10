"""
data_utils.py
Utility functions for loading and preprocessing wind forecast data.
"""

import numpy as np
import pathlib

# ── paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = pathlib.Path(r"C:\thesis")
DATA_DIR    = BASE_DIR / "data"
ERA5_DIR    = BASE_DIR / "MF-WPN" / "data" / "test"
HRES_DIR    = DATA_DIR / "hres_raw"
RESULTS_DIR = BASE_DIR / "results"

# Northeast China bounding box
LAT_MIN, LAT_MAX = 38, 54
LON_MIN, LON_MAX = 115, 135


# ── ERA5 loaders ──────────────────────────────────────────────────────────────
def load_era5_wind(split="test"):
    """Load ERA5 hub-height wind data.
    Returns u_wind, v_wind arrays of shape (T, 64, 80)
    """
    path = BASE_DIR / "MF-WPN" / "data" / split
    uv   = np.load(path / f"uv100_{split}.npy")
    return uv[:, 0, :, :], uv[:, 1, :, :]


def load_era5_meteo(split="test"):
    """Load ERA5 temperature and geopotential data.
    Returns temp, geopot arrays of shape (T, 64, 80)
    """
    path = BASE_DIR / "MF-WPN" / "data" / split
    zt   = np.load(path / f"1000zt_{split}.npy")
    return zt[:, 0, :, :], zt[:, 1, :, :]


def load_dem():
    """Load terrain elevation data. Shape: (64, 80)"""
    return np.load(
        BASE_DIR / "MF-WPN" / "data" / "test" / "DEM_northeast.npy"
    )


def compute_wind_speed(u, v):
    """Compute wind speed magnitude from u and v components."""
    return np.sqrt(u**2 + v**2)


def denormalize_wind(data, component="u"):
    """Convert normalized wind back to m/s using paper's parameters."""
    params = {
        "u": {"mean": 1.798767611343132,    "std": 4.007460181519746},
        "v": {"mean": -0.22582199192293773, "std": 4.547199114786244}
    }
    p = params[component]
    return data * p["std"] + p["mean"]


# ── HRES loaders ──────────────────────────────────────────────────────────────
def load_hres_grib(filepath):
    """Load HRES GRIB2 file and crop to Northeast China."""
    import cfgrib
    datasets = cfgrib.open_datasets(str(filepath))
    cropped  = []
    for ds in datasets:
        ds_ne = ds.sel(
            latitude=slice(LAT_MAX, LAT_MIN),
            longitude=slice(LON_MIN, LON_MAX)
        )
        cropped.append(ds_ne)
    return cropped


def extract_hres_wind(datasets, level=1000):
    """Extract u, v wind and geopotential at given pressure level."""
    for ds in datasets:
        if "u" in ds.data_vars and "isobaricInhPa" in ds.coords:
            ds_level = ds.sel(isobaricInhPa=level)
            return (
                ds_level["u"].values,
                ds_level["v"].values,
                ds_level["gh"].values
            )
    raise ValueError(f"Pressure level {level} hPa not found")


# ── Regridding ────────────────────────────────────────────────────────────────
def regrid_hres_to_era5(hres_data, era5_shape=(64, 80)):
    """
    Interpolate HRES data (40, 50) onto ERA5 grid (64, 80).
    Uses scipy zoom for fast bilinear-style interpolation.
    """
    from scipy.ndimage import zoom
    zoom_lat = era5_shape[0] / hres_data.shape[0]
    zoom_lon = era5_shape[1] / hres_data.shape[1]
    return zoom(hres_data, (zoom_lat, zoom_lon), order=1)


if __name__ == "__main__":
    print("Testing data_utils.py...")
    u, v   = load_era5_wind("test")
    print(f"✅ ERA5 wind: {u.shape}")
    t, g   = load_era5_meteo("test")
    print(f"✅ ERA5 meteo: {t.shape}")
    dem    = load_dem()
    print(f"✅ DEM: {dem.shape}")
    test   = regrid_hres_to_era5(np.zeros((40, 50)))
    print(f"✅ Regrid test: (40,50) → {test.shape}")
    print("\n✅ data_utils.py working correctly!")