"""TDTR sensitivity to the LN/Si thermal boundary resistance.

Stack (top -> bottom):
    Au / upper Si / R_Si-LN(target) / Y-cut LN / SiO2 / Si handle substrate

The reported dimensionless sensitivity is

    S_R(t) = d ln(Y) / d ln(R_LN-Si),

evaluated by a centered finite difference.  Y can be normalized V_amp or the
usual TDTR ratio -Vin/Vout.  Only R_Si-LN is perturbed; all layer properties
and the other interface resistances remain fixed.

Dependencies: numpy, matplotlib
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# USER INPUT: replace these example values with the measured sample parameters
# =============================================================================
F_REP_HZ = 1.008e6
F_MOD_HZ = 203e3
PUMP_RADIUS_M = 10.0e-6       # 1/e^2 intensity radius
PROBE_RADIUS_M = 7.0e-6       # 1/e^2 intensity radius

# Delay points.  Exactly zero is excluded because it would require an
# unbounded pulse-train frequency range in this implementation.
DELAY_PS = np.logspace(np.log10(300.0), np.log10(1.0e5), 180)
NORMALIZATION_DELAY_PS = 300.0

# Centered logarithmic perturbation R+ = R0(1+d), R- = R0/(1+d).
RELATIVE_PERTURBATION = 0.01

# Target upper-Si/LN thermal boundary resistance [m^2 K/W].
# 2.0e-8 m^2 K/W corresponds to G = 50 MW/m^2/K.
R_LN_SI_M2K_W = 2.0e-8

# Other interface thermal boundary conductances [W/m^2/K].
# Use np.inf for an ideal interface.
G_AU_SI_W_M2K = 100e6
G_LN_SIO2_W_M2K = 150e6
G_SIO2_SI_W_M2K = 150e6

# Layer properties: thickness [m], k_r and k_z [W/m/K], C [J/m^3/K].
# LN is anisotropic here.  Change its orientation-dependent k values as needed.
AU_THICKNESS_M = 70e-9
AU_K_R_W_MK, AU_K_Z_W_MK, AU_C_J_M3K = 200.0, 200.0, 2.49e6

# Inspection sheet: Y-cut LN = 0.2 +/- 0.1 um.
LN_THICKNESS_M = 0.2e-6
LN_K_R_W_MK, LN_K_Z_W_MK, LN_C_J_M3K = 4.5, 4.0, 2.85e6

# Requested upper-Si thickness sweep.  These values replace the inspection
# sheet's nominal 0.22 um device-Si thickness for this calculation.
UPPER_SI_THICKNESSES_UM = [0.005, 0.01, 0.03]
UPPER_SI_K_R_W_MK, UPPER_SI_K_Z_W_MK, UPPER_SI_C_J_M3K = 148.0, 148.0, 1.64e6

# Inspection sheet: BOX SiO2 = 3.2 um.
SIO2_THICKNESS_M = 3.2e-6
SIO2_K_R_W_MK, SIO2_K_Z_W_MK, SIO2_C_J_M3K = 1.4, 1.4, 1.60e6

# The inspected handle wafer is 500 +/- 20 um.  It is treated as a
# semi-infinite Si substrate because it is much thicker than the thermal
# penetration depth over the modeled TDTR time/frequency range.
SI_HANDLE_THICKNESS_UM = 500.0
SI_SUB_K_R_W_MK, SI_SUB_K_Z_W_MK, SI_SUB_C_J_M3K = 148.0, 148.0, 1.64e6

# Constant lock-in convention/instrument corrections.
PHASE_DEG = 0.0
VOUT_SIGN = 1.0
PUMP_DELAY_STAGE = False

# Numerical settings.  Increase N_Q to check radial-integral convergence.
N_Q = 32
FMAX_HZ = None                 # None -> 10/min(delay)
SERIES_LIMIT_M = None          # None -> ceil(FMAX/F_REP)
CHUNK_SIZE = 2048

OUTPUT_DIR = Path("R_LN_Si_sensitivity_output")
OUTPUT_CSV = "R_LN_Si_sensitivity.csv"
OUTPUT_PNG = "R_LN_Si_sensitivity.png"
OUTPUT_SENSITIVITY_DETAIL_PNG = "R_LN_Si_sensitivity_detail.png"
SHOW_PLOTS = True


@dataclass(frozen=True)
class Layer:
    name: str
    thickness_m: float | None
    k_r_W_mK: float
    k_z_W_mK: float
    C_J_m3K: float


def validate_layer(layer: Layer, *, substrate: bool = False) -> None:
    if substrate and layer.thickness_m is not None:
        raise ValueError(f"{layer.name}: substrate thickness must be None")
    if not substrate and (layer.thickness_m is None or layer.thickness_m <= 0):
        raise ValueError(f"{layer.name}: finite thickness must be positive")
    if min(layer.k_r_W_mK, layer.k_z_W_mK, layer.C_J_m3K) <= 0:
        raise ValueError(f"{layer.name}: k_r, k_z, and C must be positive")


@lru_cache(maxsize=None)
def laguerre_nodes_weights(n_q: int) -> tuple[np.ndarray, np.ndarray]:
    if n_q < 8:
        raise ValueError("N_Q should be at least 8")
    return np.polynomial.laguerre.laggauss(n_q)


def thermal_wavevector(frequency_hz: np.ndarray, q: np.ndarray, layer: Layer) -> np.ndarray:
    f = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
    omega = 2.0 * np.pi * f[:, None]
    u = np.sqrt(
        (layer.k_r_W_mK * q[None, :] ** 2 + 1j * omega * layer.C_J_m3K)
        / layer.k_z_W_mK
    )
    return np.where(np.real(u) < 0, -u, u)


def admittance_above_interface(Y_below: np.ndarray, G_W_m2K: float) -> np.ndarray:
    if np.isinf(G_W_m2K):
        return Y_below
    if G_W_m2K <= 0:
        raise ValueError("Every interface conductance must be positive or np.inf")
    return G_W_m2K * Y_below / (G_W_m2K + Y_below)


def admittance_at_layer_top(Y_bottom: np.ndarray, u: np.ndarray, layer: Layer) -> np.ndarray:
    assert layer.thickness_m is not None
    gamma = layer.k_z_W_mK * u
    tanh_ud = np.tanh(u * layer.thickness_m)
    return gamma * (Y_bottom + gamma * tanh_ud) / (gamma + Y_bottom * tanh_ud)


def surface_impedance(
    frequency_hz: np.ndarray,
    q: np.ndarray,
    finite_layers: Sequence[Layer],
    conductance_below_each_layer: Sequence[float],
    substrate: Layer,
) -> np.ndarray:
    if len(finite_layers) != len(conductance_below_each_layer):
        raise ValueError("One interface conductance is required below each finite layer")
    validate_layer(substrate, substrate=True)
    for layer in finite_layers:
        validate_layer(layer)

    u_sub = thermal_wavevector(frequency_hz, q, substrate)
    Y = substrate.k_z_W_mK * u_sub
    for layer, G_below in reversed(list(zip(finite_layers, conductance_below_each_layer))):
        Y = admittance_above_interface(Y, G_below)
        Y = admittance_at_layer_top(Y, thermal_wavevector(frequency_hz, q, layer), layer)
    return 1.0 / Y


def gaussian_frequency_response(
    frequency_hz: np.ndarray,
    finite_layers: Sequence[Layer],
    conductance_below_each_layer: Sequence[float],
    substrate: Layer,
) -> np.ndarray:
    nodes, weights = laguerre_nodes_weights(N_Q)
    w_eff_sq = PUMP_RADIUS_M**2 + PROBE_RADIUS_M**2
    q = np.sqrt(8.0 * nodes / w_eff_sq)
    Z = surface_impedance(
        frequency_hz, q, finite_layers, conductance_below_each_layer, substrate
    )
    return (2.0 / (np.pi * w_eff_sq)) * (Z @ weights)


def cahill_tdtr_response(
    delay_s: np.ndarray,
    finite_layers: Sequence[Layer],
    conductance_below_each_layer: Sequence[float],
    substrate: Layer,
) -> tuple[np.ndarray, int, float]:
    t = np.asarray(delay_s, dtype=float)
    nonzero_t = np.abs(t[t != 0])
    if t.ndim != 1 or not nonzero_t.size:
        raise ValueError("delay_s must be 1-D and contain nonzero delays")

    fmax = FMAX_HZ if FMAX_HZ is not None else 10.0 / float(np.min(nonzero_t))
    limit = SERIES_LIMIT_M
    if limit is None:
        limit = int(np.ceil(fmax / F_REP_HZ))

    H_mod = gaussian_frequency_response(
        np.array([F_MOD_HZ]), finite_layers, conductance_below_each_layer, substrate
    )[0]
    Vin = np.full(t.shape, 2.0 * np.real(H_mod) * np.exp(-np.pi * (F_MOD_HZ/fmax)**2))
    Vout = np.full(t.shape, 2.0 * np.imag(H_mod))

    for start in range(1, limit + 1, CHUNK_SIZE):
        m = np.arange(start, min(start + CHUNK_SIZE, limit + 1), dtype=float)
        f_plus = m * F_REP_HZ + F_MOD_HZ
        f_minus = m * F_REP_HZ - F_MOD_HZ
        H = gaussian_frequency_response(
            np.concatenate([f_plus, f_minus]),
            finite_layers,
            conductance_below_each_layer,
            substrate,
        )
        H_plus, H_minus = H[:m.size], H[m.size:]
        phase = np.exp(1j * 2.0 * np.pi * F_REP_HZ * np.outer(t, m))
        win_plus = np.exp(-np.pi * (f_plus / fmax) ** 2)
        win_minus = np.exp(-np.pi * (f_minus / fmax) ** 2)
        Vin += 2.0 * np.real(phase @ (H_plus * win_plus + H_minus * win_minus))
        Vout += 2.0 * np.imag(phase @ (H_plus - H_minus))

    response = (Vin + 1j * Vout) * np.exp(1j * np.deg2rad(PHASE_DEG))
    response = np.real(response) + 1j * VOUT_SIGN * np.imag(response)
    if PUMP_DELAY_STAGE:
        response *= np.exp(1j * 2.0 * np.pi * F_MOD_HZ * t)
    return response, limit, fmax


def build_stack(
    R_LN_Si_m2K_W: float,
    upper_si_thickness_m: float,
) -> tuple[list[Layer], list[float], Layer]:
    """Build the stack while changing only upper-Si thickness and target R."""
    if R_LN_Si_m2K_W <= 0:
        raise ValueError("R_LN_Si must be positive")
    if upper_si_thickness_m <= 0:
        raise ValueError("Upper-Si thickness must be positive")
    layers = [
        Layer("Au", AU_THICKNESS_M, AU_K_R_W_MK, AU_K_Z_W_MK, AU_C_J_M3K),
        Layer(
            "upper Si", upper_si_thickness_m,
            UPPER_SI_K_R_W_MK, UPPER_SI_K_Z_W_MK, UPPER_SI_C_J_M3K,
        ),
        Layer("LN", LN_THICKNESS_M, LN_K_R_W_MK, LN_K_Z_W_MK, LN_C_J_M3K),
        Layer("SiO2", SIO2_THICKNESS_M, SIO2_K_R_W_MK, SIO2_K_Z_W_MK, SIO2_C_J_M3K),
    ]
    # Each entry is the conductance immediately below the matching layer.
    conductances = [
        G_AU_SI_W_M2K,
        1.0 / R_LN_Si_m2K_W,       # target interface: upper Si / LN
        G_LN_SIO2_W_M2K,
        G_SIO2_SI_W_M2K,
    ]
    substrate = Layer(
        "Si substrate", None, SI_SUB_K_R_W_MK, SI_SUB_K_Z_W_MK, SI_SUB_C_J_M3K
    )
    return layers, conductances, substrate


def simulate(
    delay_ps: np.ndarray,
    resistance: float,
    upper_si_thickness_m: float,
) -> np.ndarray:
    layers, conductances, substrate = build_stack(resistance, upper_si_thickness_m)
    response, _, _ = cahill_tdtr_response(
        delay_ps * 1.0e-12, layers, conductances, substrate
    )
    return response


def normalized_amplitude(
    delay_ps: np.ndarray, resistance: float, upper_si_thickness_m: float
) -> np.ndarray:
    """Normalize each perturbed curve at one common delay before differencing."""
    all_delay = np.unique(np.append(delay_ps, NORMALIZATION_DELAY_PS))
    amp = np.abs(simulate(all_delay, resistance, upper_si_thickness_m))
    ref = np.interp(NORMALIZATION_DELAY_PS, all_delay, amp)
    return np.interp(delay_ps, all_delay, amp / ref)


def signed_log_sensitivity(
    y_plus: np.ndarray, y_minus: np.ndarray, p_plus: float, p_minus: float
) -> np.ndarray:
    """d ln|y|/d ln(p), preserving the sign through the local derivative."""
    y_plus = np.asarray(y_plus, dtype=float)
    y_minus = np.asarray(y_minus, dtype=float)
    denominator = np.log(p_plus) - np.log(p_minus)
    scale = 0.5 * (np.abs(y_plus) + np.abs(y_minus))
    tiny = np.finfo(float).tiny
    return (y_plus - y_minus) / np.maximum(scale, tiny) / denominator


def main() -> None:
    if not (0 < RELATIVE_PERTURBATION < 1):
        raise ValueError("RELATIVE_PERTURBATION must be between 0 and 1")
    if np.any(DELAY_PS <= 0):
        raise ValueError("This script expects positive, nonzero DELAY_PS")

    R_plus = R_LN_SI_M2K_W * (1.0 + RELATIVE_PERTURBATION)
    R_minus = R_LN_SI_M2K_W / (1.0 + RELATIVE_PERTURBATION)

    if not UPPER_SI_THICKNESSES_UM or min(UPPER_SI_THICKNESSES_UM) <= 0:
        raise ValueError("UPPER_SI_THICKNESSES_UM must contain positive values")

    # Include the normalization point in each model evaluation.
    model_delay = np.unique(np.append(DELAY_PS, NORMALIZATION_DELAY_PS))

    def normalize(model_response: np.ndarray) -> np.ndarray:
        amp = np.abs(model_response)
        ref = np.interp(NORMALIZATION_DELAY_PS, model_delay, amp)
        return np.interp(DELAY_PS, model_delay, amp / ref)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, np.ndarray | float]] = []
    csv_blocks = []

    for thickness_um in UPPER_SI_THICKNESSES_UM:
        thickness_m = thickness_um * 1.0e-6
        print(f"Calculating upper-Si thickness = {thickness_um:g} um ...")
        response_models = [
            simulate(model_delay, resistance, thickness_m)
            for resistance in (R_LN_SI_M2K_W, R_plus, R_minus)
        ]
        response_0, response_plus, response_minus = [
            np.interp(DELAY_PS, model_delay, response.real)
            + 1j * np.interp(DELAY_PS, model_delay, response.imag)
            for response in response_models
        ]

        amp_0, amp_plus, amp_minus = [normalize(response) for response in response_models]
        sensitivity_amp = signed_log_sensitivity(
            amp_plus, amp_minus, R_plus, R_minus
        )

        # Ratio sensitivity is also saved because -Vin/Vout is commonly fitted.
        ratio_0 = -np.real(response_0) / np.imag(response_0)
        ratio_plus = -np.real(response_plus) / np.imag(response_plus)
        ratio_minus = -np.real(response_minus) / np.imag(response_minus)
        sensitivity_ratio = signed_log_sensitivity(
            ratio_plus, ratio_minus, R_plus, R_minus
        )
        results.append(
            {
                "thickness_um": thickness_um,
                "amp": amp_0,
                "ratio": ratio_0,
                "sensitivity_amp": sensitivity_amp,
                "sensitivity_ratio": sensitivity_ratio,
            }
        )
        csv_blocks.append(
            np.column_stack(
                [
                    np.full(DELAY_PS.shape, thickness_um),
                    DELAY_PS,
                    amp_0,
                    ratio_0,
                    sensitivity_amp,
                    sensitivity_ratio,
                ]
            )
        )

    table = np.vstack(csv_blocks)
    np.savetxt(
        OUTPUT_DIR / OUTPUT_CSV,
        table,
        delimiter=",",
        comments="",
        header=(
            "upper_Si_thickness_um,delay_ps,Vamp_normalized,minus_Vin_over_Vout,"
            "S_R_for_normalized_Vamp,S_R_for_minus_Vin_over_Vout"
        ),
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), sharex=True)
    for i, result in enumerate(results):
        label = rf"upper Si = {float(result['thickness_um']):g} $\mu$m"
        color = f"C{i}"
        axes[0, 0].semilogx(DELAY_PS, result["amp"], color=color, lw=2.2, label=label)
        axes[0, 1].semilogx(DELAY_PS, result["ratio"], color=color, lw=2.2, label=label)
        axes[1, 0].semilogx(
            DELAY_PS, result["sensitivity_amp"], color=color, lw=2.2, label=label
        )
        axes[1, 1].semilogx(
            DELAY_PS, result["sensitivity_ratio"], color=color, lw=2.2, label=label
        )

    axes[0, 0].set_title("Normalized amplitude")
    axes[0, 0].set_ylabel(r"$V_{amp}/V_{amp}(300\,ps)$")
    axes[0, 1].set_title("TDTR ratio")
    axes[0, 1].set_ylabel(r"$-V_{in}/V_{out}$")
    axes[1, 0].set_title("Interface-R sensitivity of amplitude")
    axes[1, 0].set_ylabel(r"$\partial\ln(V_{amp,norm})/\partial\ln(R_{Si-LN})$")
    axes[1, 1].set_title("Interface-R sensitivity of ratio")
    axes[1, 1].set_ylabel(r"$\partial\ln(-V_{in}/V_{out})/\partial\ln(R_{Si-LN})$")
    for ax in axes.flat:
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
    for ax in axes[1, :]:
        ax.axhline(0.0, color="0.3", lw=0.8)
        ax.set_xlabel("Delay time (ps)")
    fig.suptitle(
        rf"Sensitivity to upper-Si/LN interface resistance "
        rf"($R_0={R_LN_SI_M2K_W:.2e}$ m$^2$K/W)"
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / OUTPUT_PNG, dpi=240)

    # A sensitivity-only figure with independent y scales.  This is useful
    # when thick upper-Si layers make the buried-interface response extremely
    # small and a common y axis visually hides the 70/100 um curves.
    detail_fig, detail_axes = plt.subplots(
        len(results), 2, figsize=(12.0, 3.2 * len(results)), sharex=True, squeeze=False
    )
    for row, result in enumerate(results):
        thickness_um = float(result["thickness_um"])
        s_amp = np.asarray(result["sensitivity_amp"], dtype=float)
        s_ratio = np.asarray(result["sensitivity_ratio"], dtype=float)
        detail_axes[row, 0].semilogx(DELAY_PS, s_amp, color=f"C{row}", lw=2.2)
        detail_axes[row, 1].semilogx(DELAY_PS, s_ratio, color=f"C{row}", lw=2.2)
        detail_axes[row, 0].set_ylabel(
            rf"{thickness_um:g} $\mu$m" + "\n" + r"$S_R(V_{amp,norm})$"
        )
        detail_axes[row, 1].set_ylabel(
            rf"{thickness_um:g} $\mu$m" + "\n" + r"$S_R(-V_{in}/V_{out})$"
        )
        detail_axes[row, 0].set_title(
            rf"max $|S_R|$ = {np.max(np.abs(s_amp)):.3e}"
        )
        detail_axes[row, 1].set_title(
            rf"max $|S_R|$ = {np.max(np.abs(s_ratio)):.3e}"
        )
        for ax in detail_axes[row, :]:
            ax.axhline(0.0, color="0.3", lw=0.8)
            ax.grid(True, which="both", alpha=0.25)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    for ax in detail_axes[-1, :]:
        ax.set_xlabel("Delay time (ps)")
    detail_fig.suptitle("Si/LN interface-resistance sensitivity (independent y scales)")
    detail_fig.tight_layout()
    detail_fig.savefig(OUTPUT_DIR / OUTPUT_SENSITIVITY_DETAIL_PNG, dpi=240)

    print(f"R0 = {R_LN_SI_M2K_W:.6g} m^2 K/W")
    print(f"G0 = {1.0/R_LN_SI_M2K_W/1e6:.6g} MW/m^2/K")
    print(f"Upper-Si thicknesses = {UPPER_SI_THICKNESSES_UM} um")
    print(f"LN thickness = {LN_THICKNESS_M*1e6:g} um")
    print(f"SiO2 thickness = {SIO2_THICKNESS_M*1e6:g} um")
    print(f"Si handle thickness = {SI_HANDLE_THICKNESS_UM:g} um (modeled semi-infinite)")
    for result in results:
        print(
            f"upper Si {float(result['thickness_um']):g} um: "
            f"max|S_R(Vamp)|={np.max(np.abs(result['sensitivity_amp'])):.3e}, "
            f"max|S_R(ratio)|={np.max(np.abs(result['sensitivity_ratio'])):.3e}"
        )
    print(f"Perturbation: R-={R_minus:.6g}, R+={R_plus:.6g} m^2 K/W")
    print(f"Saved: {(OUTPUT_DIR / OUTPUT_CSV).resolve()}")
    print(f"Saved: {(OUTPUT_DIR / OUTPUT_PNG).resolve()}")
    print(f"Saved: {(OUTPUT_DIR / OUTPUT_SENSITIVITY_DETAIL_PNG).resolve()}")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)
        plt.close(detail_fig)


if __name__ == "__main__":
    main()
