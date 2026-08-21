"""
Cahill 2004 TDTR amplitude fitting for kappa_Al2O3
===================================================

Stack:
    Au / TBC_Au_AlO / AlO_x(target material) / TBC_AlO_Si / Si substrate

This script:
1. Loads separate Vin and Vout CSV files.
2. Calculates Vamp = sqrt(Vin^2 + Vout^2) for three datasets.
3. Defines time zero from the half-height point of the leading rise.
4. Uses only delay >= 200 ps for fitting.
5. Normalizes both experiment and simulation by V_amp(200 ps).
6. Optionally fits an additional scale coefficient for normalized V_amp.
7. Sweeps kappa_AlO and finds the best-fit value for each dataset.
8. Saves overlay plots, error-vs-kappa plots, and a summary CSV.

No negative-delay phase referencing or negative-delay baseline subtraction is used
in the fitting path. Additive background, if present, should be subtracted from
Vin and Vout before running this script.

Dependencies:
    numpy, matplotlib
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# USER INPUT
# =============================================================================
# -----------------------------------------------------------------------------
# File input
# -----------------------------------------------------------------------------
# Put the two CSV files in the same folder as this script, or set full paths.
# CSV format:
#   row 1: header, skipped
#   columns 1,3,5: time [s]
#   columns 2,4,6: Vin or Vout
# Python column indices below are 0-based.
VIN_CSV = "20260604_sample1_Vin.csv"
VOUT_CSV = "20260604_sample1_Vout.csv"
CSV_COLUMN_PAIRS = [(0, 1), (2, 3), (4, 5)]
DATASET_LABELS = ["dataset 1", "dataset 2", "dataset 3"]

# -----------------------------------------------------------------------------
# Laser / modulation settings
# -----------------------------------------------------------------------------
F_REP_HZ = 1008e3
F_MOD_HZ = 203e3

# -----------------------------------------------------------------------------
# Experimental post-processing
# -----------------------------------------------------------------------------
ZERO_DELAY_METHOD = "half_rise"  # "half_rise", "max_slope", or "manual"
# ZERO_DELAY_METHOD = "manual"  # "half_rise", "max_slope", or "manual"
MANUAL_T0_PS = [128, 128, 128]   # used only when ZERO_DELAY_METHOD = "manual"
RISE_SEARCH_END_PS = None        # None: search the first half of each trace
RISE_SMOOTH_POINTS = 9           # odd integer; use 1 to disable smoothing
FIT_START_PS = 300.0
FIT_END_PS = 100000
NORM_REF_PS = FIT_START_PS
NORM_NEAREST_MAX_DELTA_PS = 30.0

# -----------------------------------------------------------------------------
# kappa fitting
# -----------------------------------------------------------------------------
K_FIT_TARGET = "k_z"             # "k_z" or "isotropic"
K_ALO_MIN_W_MK = 1.0
K_ALO_MAX_W_MK = 10
K_ALO_GRID_POINTS = 21
FIT_RESIDUAL_MODE = "linear"     # "linear" or "log"
MAX_FIT_POINTS = 300             # decimate if the experimental trace is too dense

# Additional scale coefficient for normalized amplitude:
#   False: compare normalized curves directly; coefficient A is fixed at 1.
#   True : fit y_exp ≈ A * y_model for every kappa.
FIT_NORMALIZED_AMPLITUDE_SCALE = False

# -----------------------------------------------------------------------------
# Output / plotting
# -----------------------------------------------------------------------------
OUTPUT_DIR = "kappa_AlO_fit_output"
OUTPUT_FIT_SUMMARY_CSV = "kappa_AlO_fit_summary.csv"
OUTPUT_OVERLAY_ALL_PNG = "kappa_AlO_fit_overlay_all.png"
OUTPUT_OVERLAY_PREFIX = "kappa_AlO_fit_overlay_dataset"
OUTPUT_ERROR_ALL_PNG = "kappa_AlO_fit_error_vs_k_all.png"
OUTPUT_ERROR_PREFIX = "kappa_AlO_fit_error_vs_k_dataset"

SHOW_PLOTS = True                # show matplotlib figures on screen/console after saving
PLOT_FONT_SIZE = 20              # roughly double matplotlib's default font size
PLOT_DPI = 240

# Plot color control:
#   True : use the same base color for experimental points and fitted model line
#          belonging to the same dataset, but distinguish them by alpha/line width.
#   False: let matplotlib choose colors independently.
USE_SERIES_COLOR_FOR_EXP_AND_MODEL = True

# Optional fixed colors for datasets. Use None to rely on matplotlib's color cycle.
# Example: DATASET_COLORS = ["C0", "C1", "C2"]
DATASET_COLORS = None

# Same-series style control.
# Experimental points are intentionally lighter; model curves are darker/thicker.
EXP_MARKER_SIZE_SINGLE = 6
EXP_MARKER_SIZE_ALL = 5
EXP_ALPHA = 0.35
MODEL_LINEWIDTH_SINGLE = 5.0
MODEL_LINEWIDTH_ALL = 4.0
MODEL_ALPHA = 1.0

# Layer properties: thickness [m], k_r [W/m/K], k_z [W/m/K], C [J/m^3/K]
AU_THICKNESS_M = 70e-9
AU_K_R_W_MK = 200.0
AU_K_Z_W_MK = 200.0
AU_C_J_M3K = 2.49e6


# AU_THICKNESS_M = 100e-9
# AU_K_R_W_MK = 275.0
# AU_K_Z_W_MK = 275.0
# AU_C_J_M3K = 2.49e6

ALO_THICKNESS_M = 10e-9
ALO_K_R_W_MK = 4
ALO_K_Z_W_MK = 4
ALO_C_J_M3K = 2.21e6

SI_K_R_W_MK = 148
SI_K_Z_W_MK = 148
SI_C_J_M3K = 1.64e6

# Thermal boundary conductance [W/m^2/K]
# G_AU_ALO_W_M2K = 330e6 # AuTi - Sapphire R. Cheaito et al., PRB 91, 035432 (2015)
# G_ALO_SI_W_M2K = 172e6 # ALD Al2O3 - Si J. Gaskins et al., ECS J. Solid State Sci. Technol. 6 N189 (2017)

# # Thermal boundary conductance [W/m^2/K] --> Use only for 10 nm AlO
G_AU_ALO_W_M2K = 330e6 # AuTi - Sapphire R. Cheaito et al., PRB 91, 035432 (2015)
G_ALO_SI_W_M2K = 550e6 # ALD Al2O3 - Si Fig.5. DMM+Al disorder red, IHTC 14 Hopkins et al (2010)


# Pump/probe 1/e^2 intensity radii [m]
PUMP_RADIUS_M = 10.0e-6
PROBE_RADIUS_M = 7.0e-6

# Constant instrument-like conversion. Keep offsets zero after background subtraction.
PHASE_DEG = 0.0
SCALE = 1.0
VIN_OFFSET = 0.0
VOUT_OFFSET = 0.0
VOUT_SIGN = 1.0

# Numerical settings
N_Q = 32
SERIES_LIMIT_M = None
FMAX_HZ = None
# FMAX_HZ = SERIES_LIMIT_M * F_REP_HZ
CHUNK_SIZE = 2048

# True only if delay is made by advancing the pump beam.
PUMP_DELAY_STAGE = False


# =============================================================================
# MODEL
# =============================================================================

@dataclass(frozen=True)
class Layer:
    name: str
    thickness_m: float | None
    k_r_W_mK: float
    k_z_W_mK: float
    C_J_m3K: float


def validate_layer(layer: Layer, *, substrate: bool = False) -> None:
    if substrate and layer.thickness_m is not None:
        raise ValueError(f"{layer.name}: substrate thickness must be None.")
    if not substrate and (layer.thickness_m is None or layer.thickness_m <= 0.0):
        raise ValueError(f"{layer.name}: finite layer thickness must be positive.")
    if layer.k_r_W_mK <= 0.0 or layer.k_z_W_mK <= 0.0 or layer.C_J_m3K <= 0.0:
        raise ValueError(f"{layer.name}: k_r, k_z, and C must be positive.")


@lru_cache(maxsize=None)
def laguerre_nodes_weights(n_q: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights for integral_0^inf exp(-x) f(x) dx."""
    if n_q < 8:
        raise ValueError("N_Q should be at least 8.")
    return np.polynomial.laguerre.laggauss(n_q)


def thermal_wavevector(
    frequency_hz: np.ndarray,
    radial_wavevector_rad_m: np.ndarray,
    layer: Layer,
) -> np.ndarray:
    """Complex cross-plane thermal wavevector u(q,f)."""
    f = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
    q = np.asarray(radial_wavevector_rad_m, dtype=float)
    omega = 2.0 * np.pi * f[:, None]
    u = np.sqrt(
        (layer.k_r_W_mK * q[None, :] ** 2 + 1j * omega * layer.C_J_m3K)
        / layer.k_z_W_mK
    )
    return np.where(np.real(u) < 0.0, -u, u)


def admittance_above_interface(Y_below: np.ndarray, G_W_m2K: float) -> np.ndarray:
    """Move upward across a zero-heat-capacity thermal boundary conductance."""
    if np.isinf(G_W_m2K):
        return Y_below
    if G_W_m2K <= 0.0:
        raise ValueError("TBC must be positive or np.inf.")
    return G_W_m2K * Y_below / (G_W_m2K + Y_below)


def admittance_at_layer_top(
    Y_at_bottom: np.ndarray,
    u: np.ndarray,
    layer: Layer,
) -> np.ndarray:
    """Propagate thermal admittance from the bottom to the top of a finite layer."""
    if layer.thickness_m is None:
        raise ValueError(f"{layer.name}: finite layer thickness is missing.")
    gamma = layer.k_z_W_mK * u
    tanh_ud = np.tanh(u * layer.thickness_m)
    return gamma * (Y_at_bottom + gamma * tanh_ud) / (
        gamma + Y_at_bottom * tanh_ud
    )


def surface_thermal_impedance(
    frequency_hz: np.ndarray,
    radial_wavevector_rad_m: np.ndarray,
    finite_layers_top_to_bottom: Sequence[Layer],
    tbc_below_each_layer_W_m2K: Sequence[float],
    substrate: Layer,
) -> np.ndarray:
    """
    Surface thermal impedance Z(q,f) = T_surface / downward_heat_flux.

    The recursion is equivalent to Cahill's layered calculation, Eq. (14)-(18),
    but written as an admittance recursion.
    """
    if len(finite_layers_top_to_bottom) != len(tbc_below_each_layer_W_m2K):
        raise ValueError("Provide exactly one TBC below each finite layer.")

    validate_layer(substrate, substrate=True)
    for layer in finite_layers_top_to_bottom:
        validate_layer(layer, substrate=False)

    f = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
    q = np.asarray(radial_wavevector_rad_m, dtype=float)

    u_sub = thermal_wavevector(f, q, substrate)
    Y = substrate.k_z_W_mK * u_sub

    for layer, G_below in reversed(
        list(zip(finite_layers_top_to_bottom, tbc_below_each_layer_W_m2K))
    ):
        Y = admittance_above_interface(Y, G_below)
        u_layer = thermal_wavevector(f, q, layer)
        Y = admittance_at_layer_top(Y, u_layer, layer)

    return 1.0 / Y


def gaussian_frequency_response(
    frequency_hz: np.ndarray,
    pump_radius_m: float,
    probe_radius_m: float,
    finite_layers_top_to_bottom: Sequence[Layer],
    tbc_below_each_layer_W_m2K: Sequence[float],
    substrate: Layer,
    n_q: int,
) -> np.ndarray:
    """
    Probe-weighted surface temperature response DeltaT(f) per absorbed watt.

    This implements Cahill Eq. (9), after changing variables from k to
    q = 2*pi*k and using Gauss-Laguerre quadrature.
    """
    if pump_radius_m <= 0.0 or probe_radius_m <= 0.0:
        raise ValueError("Pump and probe radii must be positive.")

    f = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
    nodes, weights = laguerre_nodes_weights(n_q)

    w_eff_sq = pump_radius_m**2 + probe_radius_m**2
    q = np.sqrt(8.0 * nodes / w_eff_sq)

    Z = surface_thermal_impedance(
        frequency_hz=f,
        radial_wavevector_rad_m=q,
        finite_layers_top_to_bottom=finite_layers_top_to_bottom,
        tbc_below_each_layer_W_m2K=tbc_below_each_layer_W_m2K,
        substrate=substrate,
    )

    return (2.0 / (np.pi * w_eff_sq)) * (Z @ weights)


def cahill_tdtr_complex_response(
    delay_s: np.ndarray,
    repetition_rate_hz: float,
    modulation_frequency_hz: float,
    pump_radius_m: float,
    probe_radius_m: float,
    finite_layers_top_to_bottom: Sequence[Layer],
    tbc_below_each_layer_W_m2K: Sequence[float],
    substrate: Layer,
    *,
    n_q: int = 32,
    fmax_hz: float | None = None,
    series_limit_M: int | None = None,
    chunk_size: int = 2048,
    pump_delay_stage: bool = False,
) -> tuple[np.ndarray, int, float]:
    """
    Calculate complex lock-in response:
        S(delay) = Vin(delay) + i Vout(delay)

    The real and imaginary channels follow Cahill Eq. (19) and Eq. (20).
    """
    t = np.asarray(delay_s, dtype=float)
    if t.ndim != 1 or t.size == 0:
        raise ValueError("delay_s must be a nonempty one-dimensional array.")
    if repetition_rate_hz <= 0.0 or modulation_frequency_hz <= 0.0:
        raise ValueError("Frequencies must be positive.")
    if modulation_frequency_hz >= repetition_rate_hz:
        raise ValueError("This implementation assumes f_mod < f_rep.")
    if chunk_size < 1:
        raise ValueError("CHUNK_SIZE must be positive.")

    nonzero_t = np.abs(t[np.abs(t) > 0.0])
    if nonzero_t.size == 0:
        raise ValueError("At least one nonzero delay is required.")

    t_min = float(np.min(nonzero_t))
    if fmax_hz is None:
        fmax_hz = 10.0 / t_min
    if fmax_hz <= 0.0:
        raise ValueError("FMAX_HZ must be positive.")

    if series_limit_M is None:
        series_limit_M = int(np.ceil(fmax_hz / repetition_rate_hz))
    if series_limit_M < 0:
        raise ValueError("SERIES_LIMIT_M must be non-negative.")

    H_mod = gaussian_frequency_response(
        np.array([modulation_frequency_hz]),
        pump_radius_m,
        probe_radius_m,
        finite_layers_top_to_bottom,
        tbc_below_each_layer_W_m2K,
        substrate,
        n_q,
    )[0]

    window_mod = np.exp(-np.pi * (modulation_frequency_hz / fmax_hz) ** 2)
    Vin = np.full(t.shape, 2.0 * np.real(H_mod) * window_mod, dtype=float)
    Vout = np.full(t.shape, 2.0 * np.imag(H_mod), dtype=float)

    for start in range(1, series_limit_M + 1, chunk_size):
        stop = min(start + chunk_size, series_limit_M + 1)
        m = np.arange(start, stop, dtype=float)

        f_plus = m * repetition_rate_hz + modulation_frequency_hz
        f_minus = m * repetition_rate_hz - modulation_frequency_hz
        frequencies = np.concatenate([f_plus, f_minus])

        H = gaussian_frequency_response(
            frequencies,
            pump_radius_m,
            probe_radius_m,
            finite_layers_top_to_bottom,
            tbc_below_each_layer_W_m2K,
            substrate,
            n_q,
        )
        H_plus = H[: m.size]
        H_minus = H[m.size :]

        phase_m = np.exp(
            1j * 2.0 * np.pi * repetition_rate_hz * np.outer(t, m)
        )

        win_plus = np.exp(-np.pi * (f_plus / fmax_hz) ** 2)
        win_minus = np.exp(-np.pi * (f_minus / fmax_hz) ** 2)

        Vin += 2.0 * np.real(phase_m @ (H_plus * win_plus + H_minus * win_minus))
        Vout += 2.0 * np.imag(phase_m @ (H_plus - H_minus))

    S = Vin + 1j * Vout

    if pump_delay_stage:
        S *= np.exp(1j * 2.0 * np.pi * modulation_frequency_hz * t)

    return S, series_limit_M, fmax_hz


def apply_instrument_response(
    thermal_response: np.ndarray,
    phase_deg: float,
    scale: float,
    vin_offset: float,
    vout_offset: float,
    vout_sign: float,
) -> np.ndarray:
    """
    Apply a constant phase, scale, and optional offsets.

    For real data, use vin_offset/vout_offset only after separately measuring
    and subtracting additive backgrounds.
    """
    if vout_sign not in (-1.0, 1.0):
        raise ValueError("VOUT_SIGN must be +1.0 or -1.0.")
    rotated = scale * np.asarray(thermal_response) * np.exp(1j * np.deg2rad(phase_deg))
    Vin = np.real(rotated) + vin_offset
    Vout = vout_sign * np.imag(rotated) + vout_offset
    return Vin + 1j * Vout



def calculate_model_response_for_alo_k(
    delay_s: np.ndarray,
    alo_k_value_W_mK: float,
    *,
    sensitivity_target: str,
) -> tuple[np.ndarray, int, float]:
    """
    Recalculate the complex TDTR model after perturbing AlO thermal conductivity.

    sensitivity_target:
        "k_z"       -> perturb only AlO cross-plane thermal conductivity.
        "isotropic" -> perturb both AlO in-plane and cross-plane conductivities.
    """
    if alo_k_value_W_mK <= 0.0:
        raise ValueError("Perturbed AlO thermal conductivity must be positive.")

    if sensitivity_target == "k_z":
        alo_k_r = ALO_K_R_W_MK
        alo_k_z = alo_k_value_W_mK
    elif sensitivity_target == "isotropic":
        alo_k_r = alo_k_value_W_mK
        alo_k_z = alo_k_value_W_mK
    else:
        raise ValueError('SENSITIVITY_TARGET must be "k_z" or "isotropic".')

    Au = Layer(
        name="Au transducer",
        thickness_m=AU_THICKNESS_M,
        k_r_W_mK=AU_K_R_W_MK,
        k_z_W_mK=AU_K_Z_W_MK,
        C_J_m3K=AU_C_J_M3K,
    )
    AlO = Layer(
        name="AlO_x target material",
        thickness_m=ALO_THICKNESS_M,
        k_r_W_mK=alo_k_r,
        k_z_W_mK=alo_k_z,
        C_J_m3K=ALO_C_J_M3K,
    )
    Si = Layer(
        name="Si substrate",
        thickness_m=None,
        k_r_W_mK=SI_K_R_W_MK,
        k_z_W_mK=SI_K_Z_W_MK,
        C_J_m3K=SI_C_J_M3K,
    )

    return cahill_tdtr_complex_response(
        delay_s=delay_s,
        repetition_rate_hz=F_REP_HZ,
        modulation_frequency_hz=F_MOD_HZ,
        pump_radius_m=PUMP_RADIUS_M,
        probe_radius_m=PROBE_RADIUS_M,
        finite_layers_top_to_bottom=[Au, AlO],
        tbc_below_each_layer_W_m2K=[G_AU_ALO_W_M2K, G_ALO_SI_W_M2K],
        substrate=Si,
        n_q=N_Q,
        fmax_hz=FMAX_HZ,
        series_limit_M=SERIES_LIMIT_M,
        chunk_size=CHUNK_SIZE,
        pump_delay_stage=PUMP_DELAY_STAGE,
    )


def finite_difference_log_sensitivity(
    y_plus: np.ndarray,
    y_minus: np.ndarray,
    p_plus: float,
    p_minus: float,
) -> np.ndarray:
    """
    Central finite-difference log sensitivity:
        S_p(t) = d ln y(t) / d ln p
               ≈ [ln y_plus(t) - ln y_minus(t)] / [ln p_plus - ln p_minus]
    """
    eps = np.finfo(float).tiny
    yp = np.maximum(np.asarray(y_plus, dtype=float), eps)
    ym = np.maximum(np.asarray(y_minus, dtype=float), eps)
    return (np.log(yp) - np.log(ym)) / (np.log(p_plus) - np.log(p_minus))


# =============================================================================
# EXPERIMENTAL AMPLITUDE FITTING FUNCTIONS
# =============================================================================

def configure_matplotlib() -> None:
    """Apply publication-style plotting settings."""
    plt.rcParams.update(
        {
            "font.size": PLOT_FONT_SIZE,
            "axes.labelsize": PLOT_FONT_SIZE,
            "axes.titlesize": PLOT_FONT_SIZE,
            "xtick.labelsize": PLOT_FONT_SIZE * 0.85,
            "ytick.labelsize": PLOT_FONT_SIZE * 0.85,
            "legend.fontsize": PLOT_FONT_SIZE * 0.75,
        }
    )


def finish_figure(fig: plt.Figure, out_path: Path) -> None:
    """Save a figure and either keep it open for display or close it."""
    fig.tight_layout()
    fig.savefig(out_path, dpi=PLOT_DPI)
    if not SHOW_PLOTS:
        plt.close(fig)


def v_amp_norm_label() -> str:
    return rf"$V_{{\mathrm{{amp}}}}/V_{{\mathrm{{amp}}}}({NORM_REF_PS:.0f} ps)$"


def dataset_color(dataset_index: int) -> str | None:
    """Return a fixed color for a dataset, or None to use matplotlib defaults."""
    if DATASET_COLORS is None:
        return None
    if dataset_index < len(DATASET_COLORS):
        return DATASET_COLORS[dataset_index]
    return None


def safe_file_stem(path_like: str | Path) -> str:
    """Return a filesystem-safe stem for putting input file names in outputs."""
    stem = Path(path_like).stem
    stem = re.sub(r"[^0-9A-Za-z._-]+", "_", stem)
    return stem.strip("_") or "input"


def output_prefix() -> str:
    """Prefix output files with the input Vin/Vout file names to avoid mixing runs."""
    return f"{safe_file_stem(VIN_CSV)}__{safe_file_stem(VOUT_CSV)}"


def output_name(base_name: str) -> str:
    return f"{output_prefix()}__{base_name}"


def _as_2d_array(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a[None, :]
    return a


def load_tdtr_csv_pair(
    vin_csv: str | Path,
    vout_csv: str | Path,
    column_pairs: Sequence[tuple[int, int]],
) -> list[dict[str, np.ndarray]]:
    """Load separate Vin and Vout CSV files and return three datasets."""
    vin_data = _as_2d_array(np.genfromtxt(vin_csv, delimiter=",", skip_header=1))
    vout_data = _as_2d_array(np.genfromtxt(vout_csv, delimiter=",", skip_header=1))

    datasets: list[dict[str, np.ndarray]] = []
    for i, (time_col, signal_col) in enumerate(column_pairs):
        if time_col >= vin_data.shape[1] or signal_col >= vin_data.shape[1]:
            raise ValueError(f"Vin CSV does not contain columns {time_col+1}, {signal_col+1}.")
        if time_col >= vout_data.shape[1] or signal_col >= vout_data.shape[1]:
            raise ValueError(f"Vout CSV does not contain columns {time_col+1}, {signal_col+1}.")

        t_vin_s = vin_data[:, time_col]
        vin = vin_data[:, signal_col]
        t_vout_s = vout_data[:, time_col]
        vout = vout_data[:, signal_col]

        finite_vin = np.isfinite(t_vin_s) & np.isfinite(vin)
        finite_vout = np.isfinite(t_vout_s) & np.isfinite(vout)
        t_vin_s = t_vin_s[finite_vin]
        vin = vin[finite_vin]
        t_vout_s = t_vout_s[finite_vout]
        vout = vout[finite_vout]

        order_vin = np.argsort(t_vin_s)
        order_vout = np.argsort(t_vout_s)
        t_vin_s = t_vin_s[order_vin]
        vin = vin[order_vin]
        t_vout_s = t_vout_s[order_vout]
        vout = vout[order_vout]

        if t_vin_s.size < 5 or t_vout_s.size < 5:
            raise ValueError(f"Dataset {i+1}: too few finite points.")

        # Use the Vin time axis as the common axis. If Vout time is slightly different,
        # interpolate Vout onto Vin time.
        if t_vin_s.size != t_vout_s.size or not np.allclose(t_vin_s, t_vout_s, rtol=0, atol=1e-18):
            if t_vin_s.min() < t_vout_s.min() or t_vin_s.max() > t_vout_s.max():
                common = (t_vin_s >= t_vout_s.min()) & (t_vin_s <= t_vout_s.max())
                t_vin_s = t_vin_s[common]
                vin = vin[common]
            vout = np.interp(t_vin_s, t_vout_s, vout)

        vamp = np.sqrt(vin**2 + vout**2)
        datasets.append(
            {
                "index": np.array([i]),
                "time_s_raw": t_vin_s,
                "vin": vin,
                "vout": vout,
                "vamp": vamp,
            }
        )
    return datasets


def moving_average(y: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average with edge padding."""
    y = np.asarray(y, dtype=float)
    if window <= 1:
        return y.copy()
    if window % 2 == 0:
        window += 1
    window = min(window, y.size if y.size % 2 == 1 else y.size - 1)
    if window <= 1:
        return y.copy()
    pad = window // 2
    y_pad = np.pad(y, pad_width=pad, mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(y_pad, kernel, mode="valid")


def estimate_t0_half_rise_ps(t_ps: np.ndarray, y: np.ndarray) -> tuple[float, dict[str, float]]:
    """
    Estimate time zero as the half-height point of the leading rise.

    This is a practical TDTR time-zero definition for amplitude-only fitting.
    The fit itself starts at >=200 ps, so it is usually insensitive to small
    uncertainty in the electronic/optical response around zero delay.
    """
    t_ps = np.asarray(t_ps, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(t_ps)
    t_ps = t_ps[order]
    y = y[order]
    y_smooth = moving_average(y, RISE_SMOOTH_POINTS)

    if RISE_SEARCH_END_PS is None:
        search_mask = np.arange(t_ps.size) <= max(4, t_ps.size // 2)
    else:
        search_mask = t_ps <= float(RISE_SEARCH_END_PS)
    if np.count_nonzero(search_mask) < 5:
        search_mask = np.ones_like(t_ps, dtype=bool)

    idx_all = np.flatnonzero(search_mask)
    t_search = t_ps[idx_all]
    y_search = y_smooth[idx_all]

    dy_dt = np.gradient(y_search, t_search)
    idx_slope_local = int(np.argmax(dy_dt))
    idx_slope = int(idx_all[idx_slope_local])

    # Peak after the maximum-slope point in the search window.
    y_after = y_search[idx_slope_local:]
    idx_peak_local = idx_slope_local + int(np.argmax(y_after))
    idx_peak = int(idx_all[idx_peak_local])

    # Baseline before the rising edge. If there are too few pre-rise points,
    # use the low percentile before the peak.
    pre_end_local = max(1, idx_slope_local)
    baseline = float(np.median(y_search[:pre_end_local]))
    low_percentile = float(np.percentile(y_search[: idx_peak_local + 1], 5))
    baseline = min(baseline, low_percentile)
    peak = float(y_smooth[idx_peak])
    half = baseline + 0.5 * (peak - baseline)

    # Select the upward crossing closest to the maximum-slope point.
    y_prepeak = y_smooth[: idx_peak + 1]
    t_prepeak = t_ps[: idx_peak + 1]
    crossing_candidates = np.flatnonzero((y_prepeak[:-1] <= half) & (y_prepeak[1:] >= half))
    if crossing_candidates.size == 0:
        # Fallback: use maximum-slope point.
        t0 = float(t_ps[idx_slope])
        method_used = "max_slope_fallback"
    else:
        j = int(crossing_candidates[np.argmin(np.abs(crossing_candidates - idx_slope))])
        y0, y1 = y_smooth[j], y_smooth[j + 1]
        t0p, t1p = t_ps[j], t_ps[j + 1]
        if y1 == y0:
            t0 = float(t0p)
        else:
            t0 = float(t0p + (half - y0) * (t1p - t0p) / (y1 - y0))
        method_used = "half_rise"

    info = {
        "baseline": baseline,
        "peak": peak,
        "half_height": half,
        "t_max_slope_ps": float(t_ps[idx_slope]),
        "t_peak_ps": float(t_ps[idx_peak]),
        "method_code": 0.0 if method_used == "half_rise" else 1.0,
    }
    return t0, info


def estimate_t0_ps(t_ps: np.ndarray, y: np.ndarray, dataset_index: int) -> tuple[float, dict[str, float]]:
    if ZERO_DELAY_METHOD == "manual":
        return float(MANUAL_T0_PS[dataset_index]), {"method_code": 2.0}
    if ZERO_DELAY_METHOD == "max_slope":
        ys = moving_average(y, RISE_SMOOTH_POINTS)
        dy_dt = np.gradient(ys, t_ps)
        idx = int(np.argmax(dy_dt))
        return float(t_ps[idx]), {"method_code": 1.0, "t_max_slope_ps": float(t_ps[idx])}
    if ZERO_DELAY_METHOD == "half_rise":
        return estimate_t0_half_rise_ps(t_ps, y)
    raise ValueError('ZERO_DELAY_METHOD must be "half_rise", "max_slope", or "manual".')


def value_at_reference(t_ps: np.ndarray, y: np.ndarray, ref_ps: float) -> float:
    """Return y(ref_ps) by interpolation, with a nearest-point fallback."""
    t_ps = np.asarray(t_ps, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(t_ps) & np.isfinite(y)
    t_ps = t_ps[finite]
    y = y[finite]
    order = np.argsort(t_ps)
    t_ps = t_ps[order]
    y = y[order]

    if t_ps.min() <= ref_ps <= t_ps.max():
        return float(np.interp(ref_ps, t_ps, y))

    nearest = int(np.argmin(np.abs(t_ps - ref_ps)))
    delta = abs(t_ps[nearest] - ref_ps)
    if delta <= NORM_NEAREST_MAX_DELTA_PS:
        print(
            f"Warning: {ref_ps:.1f} ps is outside the trace. "
            f"Using nearest point {t_ps[nearest]:.1f} ps for normalization."
        )
        return float(y[nearest])
    raise ValueError(
        f"Cannot normalize at {ref_ps:.1f} ps. Trace range is "
        f"{t_ps.min():.1f} to {t_ps.max():.1f} ps."
    )


def decimate_for_fit(t_ps: np.ndarray, y: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    if max_points is None or max_points <= 0 or t_ps.size <= max_points:
        return t_ps, y
    idx = np.unique(np.linspace(0, t_ps.size - 1, max_points).round().astype(int))
    return t_ps[idx], y[idx]


def prepare_experimental_datasets() -> list[dict[str, np.ndarray | float | dict[str, float]]]:
    datasets = load_tdtr_csv_pair(VIN_CSV, VOUT_CSV, CSV_COLUMN_PAIRS)
    prepared = []
    for i, d in enumerate(datasets):
        t_raw_ps = d["time_s_raw"] * 1.0e12
        vamp = d["vamp"]
        t0_ps, t0_info = estimate_t0_ps(t_raw_ps, vamp, i)
        delay_ps = t_raw_ps - t0_ps

        fit_mask = (
            np.isfinite(delay_ps)
            & np.isfinite(vamp)
            & (delay_ps >= FIT_START_PS)
            & (delay_ps <= FIT_END_PS)
        )
        if np.count_nonzero(fit_mask) < 5:
            raise ValueError(
                f"Dataset {i+1}: fewer than 5 points remain in the fitting window "
                f"{FIT_START_PS:.1f}-{FIT_END_PS:.1f} ps after time-zero correction."
            )

        ref = value_at_reference(delay_ps, vamp, NORM_REF_PS)
        if ref <= 0 or not np.isfinite(ref):
            raise ValueError(f"Dataset {i+1}: invalid normalization value at {NORM_REF_PS} ps.")
        vamp_norm = vamp / ref

        t_fit = delay_ps[fit_mask]
        y_fit = vamp_norm[fit_mask]
        order = np.argsort(t_fit)
        t_fit = t_fit[order]
        y_fit = y_fit[order]
        t_fit, y_fit = decimate_for_fit(t_fit, y_fit, MAX_FIT_POINTS)

        prepared.append(
            {
                "dataset_index": i,
                "label": DATASET_LABELS[i] if i < len(DATASET_LABELS) else f"dataset {i+1}",
                "time_raw_ps": t_raw_ps,
                "delay_ps": delay_ps,
                "vin": d["vin"],
                "vout": d["vout"],
                "vamp": vamp,
                "vamp_norm": vamp_norm,
                "fit_delay_ps": t_fit,
                "fit_vamp_norm": y_fit,
                "t0_ps": t0_ps,
                "norm_ref_value": ref,
                "t0_info": t0_info,
            }
        )
    return prepared


def normalized_model_amplitude(delay_ps: np.ndarray, k_alo_W_mK: float) -> np.ndarray:
    """Calculate model amplitude normalized at NORM_REF_PS."""
    delay_ps = np.asarray(delay_ps, dtype=float)
    if np.any(delay_ps == 0.0):
        raise ValueError("Model delay array must not include exactly 0 ps.")

    # Include the normalization reference explicitly.
    model_delay_ps = np.unique(np.concatenate([delay_ps, np.array([NORM_REF_PS], dtype=float)]))
    model_delay_ps.sort()
    S_thermal, _, _ = calculate_model_response_for_alo_k(
        model_delay_ps * 1.0e-12,
        k_alo_W_mK,
        sensitivity_target=K_FIT_TARGET,
    )
    S_model = apply_instrument_response(
        thermal_response=S_thermal,
        phase_deg=PHASE_DEG,
        scale=SCALE,
        vin_offset=VIN_OFFSET,
        vout_offset=VOUT_OFFSET,
        vout_sign=VOUT_SIGN,
    )
    amp = np.abs(S_model)
    amp_ref = value_at_reference(model_delay_ps, amp, NORM_REF_PS)
    amp_norm = amp / amp_ref
    return np.interp(delay_ps, model_delay_ps, amp_norm)


def best_normalized_amplitude_scale(y_exp: np.ndarray, y_model: np.ndarray) -> float:
    """Return the best multiplicative coefficient A for y_exp ≈ A*y_model."""
    if not FIT_NORMALIZED_AMPLITUDE_SCALE:
        return 1.0

    y_exp = np.asarray(y_exp, dtype=float)
    y_model = np.asarray(y_model, dtype=float)
    finite = np.isfinite(y_exp) & np.isfinite(y_model)
    if not np.any(finite):
        return 1.0

    e = y_exp[finite]
    m = y_model[finite]

    if FIT_RESIDUAL_MODE == "log":
        eps = np.finfo(float).tiny
        return float(np.exp(np.mean(np.log(np.maximum(e, eps)) - np.log(np.maximum(m, eps)))))

    denom = float(np.dot(m, m))
    if denom <= 0.0 or not np.isfinite(denom):
        return 1.0
    return float(np.dot(m, e) / denom)


def residual_sum_of_squares(
    y_exp: np.ndarray,
    y_model: np.ndarray,
    amplitude_scale: float = 1.0,
) -> float:
    y_exp = np.asarray(y_exp, dtype=float)
    y_model = amplitude_scale * np.asarray(y_model, dtype=float)
    finite = np.isfinite(y_exp) & np.isfinite(y_model)
    if FIT_RESIDUAL_MODE == "log":
        eps = np.finfo(float).tiny
        r = np.log(np.maximum(y_exp[finite], eps)) - np.log(np.maximum(y_model[finite], eps))
    elif FIT_RESIDUAL_MODE == "linear":
        r = y_exp[finite] - y_model[finite]
    else:
        raise ValueError('FIT_RESIDUAL_MODE must be "linear" or "log".')
    return float(np.mean(r**2))


def refine_k_from_grid(k_grid: np.ndarray, sse: np.ndarray) -> float:
    """Parabolic interpolation around the minimum grid point."""
    i = int(np.nanargmin(sse))
    if i == 0 or i == len(k_grid) - 1:
        return float(k_grid[i])
    x = k_grid[i - 1 : i + 2]
    y = sse[i - 1 : i + 2]
    a, b, _ = np.polyfit(x, y, 2)
    if a <= 0:
        return float(k_grid[i])
    x_vertex = -b / (2 * a)
    if x[0] <= x_vertex <= x[-1]:
        return float(x_vertex)
    return float(k_grid[i])


def fit_one_dataset(dataset: dict[str, np.ndarray | float | dict[str, float]]) -> dict[str, object]:
    t_fit = np.asarray(dataset["fit_delay_ps"], dtype=float)
    y_fit = np.asarray(dataset["fit_vamp_norm"], dtype=float)
    k_grid = np.linspace(K_ALO_MIN_W_MK, K_ALO_MAX_W_MK, K_ALO_GRID_POINTS)

    sse = np.empty_like(k_grid)
    amp_scale_grid = np.empty_like(k_grid)
    for i, k in enumerate(k_grid):
        y_model = normalized_model_amplitude(t_fit, float(k))
        amp_scale = best_normalized_amplitude_scale(y_fit, y_model)
        amp_scale_grid[i] = amp_scale
        sse[i] = residual_sum_of_squares(y_fit, y_model, amp_scale)

    k_best_grid = float(k_grid[int(np.nanargmin(sse))])
    k_best = refine_k_from_grid(k_grid, sse)
    y_best_unscaled = normalized_model_amplitude(t_fit, k_best)
    amp_scale_best = best_normalized_amplitude_scale(y_fit, y_best_unscaled)
    y_best = amp_scale_best * y_best_unscaled
    rmse = float(np.sqrt(residual_sum_of_squares(y_fit, y_best_unscaled, amp_scale_best)))

    return {
        "k_grid": k_grid,
        "sse_grid": sse,
        "amp_scale_grid": amp_scale_grid,
        "k_best_grid": k_best_grid,
        "k_best": k_best,
        "amp_scale_best": amp_scale_best,
        "rmse": rmse,
        "fit_model_norm": y_best,
        "fit_model_norm_unscaled": y_best_unscaled,
    }


def save_fit_dataset_csv(
    out_dir: Path,
    dataset: dict[str, np.ndarray | float | dict[str, float]],
    fit: dict[str, object],
) -> None:
    idx = int(dataset["dataset_index"]) + 1
    fit_delay = np.asarray(dataset["fit_delay_ps"], dtype=float)
    fit_exp = np.asarray(dataset["fit_vamp_norm"], dtype=float)
    fit_model = np.asarray(fit["fit_model_norm"], dtype=float)
    fit_model_unscaled = np.asarray(fit["fit_model_norm_unscaled"], dtype=float)
    arr = np.column_stack([fit_delay, fit_exp, fit_model, fit_model_unscaled, fit_exp - fit_model])
    np.savetxt(
        out_dir / output_name(f"kappa_AlO_fit_dataset_{idx}.csv"),
        arr,
        delimiter=",",
        header=(
            "delay_ps,V_amp_exp_norm,V_amp_model_fit_norm,"
            "V_amp_model_unscaled_norm,residual_exp_minus_model"
        ),
        comments="",
    )


def plot_one_dataset(
    out_dir: Path,
    dataset: dict[str, np.ndarray | float | dict[str, float]],
    fit: dict[str, object],
) -> None:
    idx = int(dataset["dataset_index"]) + 1
    delay_ps = np.asarray(dataset["delay_ps"], dtype=float)
    vamp_norm = np.asarray(dataset["vamp_norm"], dtype=float)
    plot_mask = (delay_ps >= FIT_START_PS) & (delay_ps <= FIT_END_PS)
    plot_delay = np.linspace(
        max(FIT_START_PS, float(np.nanmin(delay_ps[plot_mask]))),
        min(FIT_END_PS, float(np.nanmax(delay_ps[plot_mask]))),
        300,
    )
    model_plot = normalized_model_amplitude(plot_delay, float(fit["k_best"]))
    model_plot *= float(fit["amp_scale_best"])

    fig, ax = plt.subplots(figsize=(9.0, 6.0))
    base_color = dataset_color(idx - 1)
    exp_line = ax.plot(
        delay_ps[plot_mask],
        vamp_norm[plot_mask],
        "o",
        markersize=EXP_MARKER_SIZE_SINGLE,
        alpha=EXP_ALPHA,
        color=base_color,
        label="experiment",
    )[0]
    if USE_SERIES_COLOR_FOR_EXP_AND_MODEL:
        base_color = exp_line.get_color()
    else:
        base_color = None

    label = rf"model, $\kappa_{{\mathrm{{AlO}}}}$ = {float(fit['k_best']):.3g} W/m/K"
    if FIT_NORMALIZED_AMPLITUDE_SCALE:
        label += rf", A = {float(fit['amp_scale_best']):.3g}"
    ax.plot(
        plot_delay,
        model_plot,
        "-",
        linewidth=MODEL_LINEWIDTH_SINGLE,
        alpha=MODEL_ALPHA,
        color=base_color,
        label=label,
    )
    ax.set_xlabel("Delay time (ps)")
    ax.set_ylabel(v_amp_norm_label())
    ax.set_title(str(dataset["label"]))
    ax.legend()
    finish_figure(fig, out_dir / output_name(f"{OUTPUT_OVERLAY_PREFIX}_{idx}.png"))


def plot_all_datasets(
    out_dir: Path,
    datasets: list[dict[str, np.ndarray | float | dict[str, float]]],
    fits: list[dict[str, object]],
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    for dataset, fit in zip(datasets, fits):
        delay_ps = np.asarray(dataset["delay_ps"], dtype=float)
        vamp_norm = np.asarray(dataset["vamp_norm"], dtype=float)
        plot_mask = (delay_ps >= FIT_START_PS) & (delay_ps <= FIT_END_PS)
        dataset_idx = int(dataset["dataset_index"])
        label = str(dataset["label"])
        base_color = dataset_color(dataset_idx)
        exp_line = ax.plot(
            delay_ps[plot_mask],
            vamp_norm[plot_mask],
            "o",
            markersize=EXP_MARKER_SIZE_ALL,
            alpha=EXP_ALPHA,
            color=base_color,
            label=f"{label} exp",
        )[0]
        if USE_SERIES_COLOR_FOR_EXP_AND_MODEL:
            base_color = exp_line.get_color()
        else:
            base_color = None

        plot_delay = np.linspace(
            max(FIT_START_PS, float(np.nanmin(delay_ps[plot_mask]))),
            min(FIT_END_PS, float(np.nanmax(delay_ps[plot_mask]))),
            300,
        )
        model_plot = normalized_model_amplitude(plot_delay, float(fit["k_best"]))
        model_plot *= float(fit["amp_scale_best"])
        ax.plot(
            plot_delay,
            model_plot,
            "-",
            linewidth=MODEL_LINEWIDTH_ALL,
            alpha=MODEL_ALPHA,
            color=base_color,
            label=f"{label} fit, k={float(fit['k_best']):.3g}",
        )

    ax.set_xlabel("Delay time (ps)")
    ax.set_ylabel(v_amp_norm_label())
    ax.legend()
    finish_figure(fig, out_dir / output_name(OUTPUT_OVERLAY_ALL_PNG))


def plot_error_one_dataset(
    out_dir: Path,
    dataset: dict[str, np.ndarray | float | dict[str, float]],
    fit: dict[str, object],
) -> None:
    idx = int(dataset["dataset_index"]) + 1
    k_grid = np.asarray(fit["k_grid"], dtype=float)
    sse = np.asarray(fit["sse_grid"], dtype=float)

    fig, ax = plt.subplots(figsize=(9.0, 6.0))
    base_color = dataset_color(idx - 1)
    err_line = ax.plot(k_grid, sse, "o-", linewidth=2.5, markersize=5, color=base_color)[0]
    ax.axvline(
        float(fit["k_best"]),
        linestyle="--",
        linewidth=2,
        color=err_line.get_color(),
        label=rf"best = {float(fit['k_best']):.3g} W/m/K",
    )
    ax.set_xlabel(r"$\kappa_{\mathrm{AlO}}$ (W/m/K)")
    ax.set_ylabel("Error")
    ax.set_title(rf"Error vs $\kappa_{{\mathrm{{AlO}}}}$ - {dataset['label']}")
    ax.legend()
    finish_figure(fig, out_dir / output_name(f"{OUTPUT_ERROR_PREFIX}_{idx}.png"))


def plot_error_all_datasets(
    out_dir: Path,
    datasets: list[dict[str, np.ndarray | float | dict[str, float]]],
    fits: list[dict[str, object]],
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    for dataset, fit in zip(datasets, fits):
        dataset_idx = int(dataset["dataset_index"])
        k_grid = np.asarray(fit["k_grid"], dtype=float)
        sse = np.asarray(fit["sse_grid"], dtype=float)
        base_color = dataset_color(dataset_idx)
        err_line = ax.plot(
            k_grid,
            sse,
            "o-",
            linewidth=2.5,
            markersize=4,
            color=base_color,
            label=str(dataset["label"]),
        )[0]
        ax.axvline(
            float(fit["k_best"]),
            linestyle="--",
            linewidth=1.5,
            alpha=0.5,
            color=err_line.get_color(),
        )

    ax.set_xlabel(r"$\kappa_{\mathrm{AlO}}$ (W/m/K)")
    ax.set_ylabel("Error")
    ax.set_title(r"Error vs $\kappa_{\mathrm{AlO}}$")
    ax.legend()
    finish_figure(fig, out_dir / output_name(OUTPUT_ERROR_ALL_PNG))


def save_summary_csv(
    out_dir: Path,
    datasets: list[dict[str, np.ndarray | float | dict[str, float]]],
    fits: list[dict[str, object]],
) -> tuple[float, float]:
    k_values = np.array([float(f["k_best"]) for f in fits], dtype=float)
    k_mean = float(np.mean(k_values))
    k_std = float(np.std(k_values, ddof=1)) if k_values.size > 1 else 0.0

    rows = []
    for dataset, fit in zip(datasets, fits):
        info = dataset["t0_info"] if isinstance(dataset["t0_info"], dict) else {}
        rows.append(
            [
                int(dataset["dataset_index"]) + 1,
                dataset["label"],
                float(dataset["t0_ps"]),
                float(dataset["norm_ref_value"]),
                float(fit["k_best"]),
                float(fit["k_best_grid"]),
                float(fit["amp_scale_best"]),
                float(fit["rmse"]),
                float(info.get("baseline", np.nan)),
                float(info.get("peak", np.nan)),
                float(info.get("half_height", np.nan)),
                float(info.get("t_max_slope_ps", np.nan)),
                float(info.get("t_peak_ps", np.nan)),
            ]
        )

    header = (
        "dataset,label,t0_ps,V_amp_at_200ps,k_AlO_best_W_mK,k_AlO_best_grid_W_mK,"
        "V_amp_scale_A,fit_RMSE,half_rise_baseline,half_rise_peak,half_rise_half_height,"
        "t_max_slope_ps,t_peak_ps"
    )
    # Manual CSV writing keeps the string label readable.
    # The first comment lines record the input file names used for this run.
    with open(out_dir / output_name(OUTPUT_FIT_SUMMARY_CSV), "w", encoding="utf-8") as f:
        f.write(f"# VIN_CSV,{VIN_CSV}\n")
        f.write(f"# VOUT_CSV,{VOUT_CSV}\n")
        f.write(f"# output_prefix,{output_prefix()}\n")
        f.write(header + "\n")
        for row in rows:
            f.write(",".join(str(x) for x in row) + "\n")
        f.write(f"mean,,,,{k_mean},,,,,,,,\n")
        f.write(f"std,,,,{k_std},,,,,,,,\n")
    return k_mean, k_std


def main() -> None:
    configure_matplotlib()
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading experimental Vin/Vout CSV files...")
    datasets = prepare_experimental_datasets()

    print("Fitting kappa_AlO using normalized V_amp after 300 ps...")
    start_time = time.perf_counter()
    fits: list[dict[str, object]] = []
    for dataset in datasets:
        print(f"  {dataset['label']}: t0 = {float(dataset['t0_ps']):.3f} ps")
        fit = fit_one_dataset(dataset)
        fits.append(fit)
        save_fit_dataset_csv(out_dir, dataset, fit)
        plot_one_dataset(out_dir, dataset, fit)
        plot_error_one_dataset(out_dir, dataset, fit)
        scale_text = f", A = {float(fit['amp_scale_best']):.4g}" if FIT_NORMALIZED_AMPLITUDE_SCALE else ""
        print(
            f"    best k_AlO = {float(fit['k_best']):.4g} W/m/K "
            f"(grid min {float(fit['k_best_grid']):.4g})"
            f"{scale_text}, Error = {float(fit['rmse']):.3e}"
        )

    plot_all_datasets(out_dir, datasets, fits)
    plot_error_all_datasets(out_dir, datasets, fits)
    k_mean, k_std = save_summary_csv(out_dir, datasets, fits)

    elapsed = time.perf_counter() - start_time
    print("")
    print(f"Done in {elapsed:.2f} s")
    print(f"k_AlO mean = {k_mean:.5g} W/m/K")
    print(f"k_AlO std  = {k_std:.5g} W/m/K")
    print(f"Results saved in: {out_dir.resolve()}")
    print(f"Output file prefix: {output_prefix()}")
    print(f"Summary CSV: {(out_dir / output_name(OUTPUT_FIT_SUMMARY_CSV)).resolve()}")
    print(f"Overlay plot: {(out_dir / output_name(OUTPUT_OVERLAY_ALL_PNG)).resolve()}")
    print(f"Error plot: {(out_dir / output_name(OUTPUT_ERROR_ALL_PNG)).resolve()}")
    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()