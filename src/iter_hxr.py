"""ITER HXR-monitor forward model and REDF reconstruction (Patel et al., Phys. Scr. 98, 085604, 2023).

Chain (paper eqs. 1-4):
    U(E')  --R_B-->  photons entering the detector  --D_det-->  measured counts
    R(E', E) = R_B(E', E'') * D_det(E'', E)

What comes from the supervisor (data/iter_hxr/): D_det (256 x 256, 0.5-30 MeV,
0.5 MeV threshold already applied), four test REDFs with their thin-target and
measured spectra.

What we rebuild: R_B. It is not supplied as a matrix, so it is modelled as
    R_B(E', E'') = eta(E'') * beta(E') * <d2sigma/dE'' dOmega>_gyro(E', E''; pitch, view = 90 deg)
with the Koch & Motz 2BN Bethe-Heitler cross-section, averaged over gyro-phase for a
line of sight perpendicular to B. eta(E'') lumps every factor that depends only on
photon energy (shield transmission, crystal absorption, A_det * Omega_det * chord,
plasma composition); it is calibrated on the supervisor's thin-target spectra.
This reproduces their spectra to about 2-10 % (see scripts/iter_validate_rb.py);
an exact match needs their generator code.

EXPERIMENTAL / RESEARCH CODE: synthetic ITER configuration, not ADITYA-U.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data" / "iter_hxr"

ME_MEV = 0.51099895
E_CHARGE = 1.602176634e-19
C_LIGHT = 2.99792458e8
MEV_TO_J = 1.602176634e-13

# Paper geometry (section 2)
R_RE_M = 0.25  # RE beam radius
MAJOR_RADIUS_M = 6.2

# Paper labels (fig. 16) -> supervisor folders
CASES = {
    "A_bump": "bump",
    "B_mono": "Mono",
    "C_gauss": "Gauss",
    "D_avalanche": "ava",
}
DEFAULT_PITCH_RAD = 0.1  # pitch used for the 1D cases in the supervisor's files


@dataclass(frozen=True)
class ITERCase:
    name: str
    e_re: np.ndarray  # RE kinetic energy grid, MeV
    u: np.ndarray  # REDF, m^-3 MeV^-1
    theta: np.ndarray  # pitch-angle grid, rad
    dens2d: np.ndarray  # RE density per (energy, pitch) bin, m^-3
    n_re: float
    k: np.ndarray  # photon / deposited-energy grid, MeV
    thin: np.ndarray  # photons s^-1 MeV^-1 entering the detector
    meas_per_mev: np.ndarray  # counts s^-1 MeV^-1
    meas_per_bin: np.ndarray  # counts s^-1 per bin

    @property
    def pitch_weights(self) -> np.ndarray:
        w = self.dens2d.sum(axis=0)
        return w / w.sum()


def load_detector_response(data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Return (k grid, D) with ``D[j, m]`` = probability that a photon in bin j deposits in bin m."""
    raw = np.loadtxt(data_dir / "detector_response.csv", delimiter=",")
    k_cols, k_rows, d = raw[0, 1:], raw[1:, 0], raw[1:, 1:]
    if not np.allclose(k_cols, k_rows):
        raise ValueError("Detector response grids differ between rows and columns")
    return k_rows, d


def load_case(name: str, data_dir: Path = DATA_DIR) -> ITERCase:
    folder = data_dir / CASES.get(name, name)
    redf = np.loadtxt(folder / "hxr_forward_REDF.csv", delimiter=",")
    thin = np.loadtxt(folder / "hxr_forward_thin_target_spectrum.csv", delimiter=",")
    meas = np.loadtxt(folder / "hxr_forward_measured_spectrum.csv", delimiter=",")
    z = np.load(folder / "hxr_forward_REDF_2D.npz")
    if not (np.allclose(thin[:, 0], meas[:, 0])):
        raise ValueError(f"{folder}: photon and measured grids differ")
    return ITERCase(
        name=name,
        e_re=redf[:, 0],
        u=redf[:, 1],
        theta=np.atleast_1d(z["theta"]),
        dens2d=np.atleast_2d(z["density_per_bin_m3"]).reshape(len(redf), -1),
        n_re=float(z["n_RE"]),
        k=thin[:, 0],
        thin=thin[:, 1],
        meas_per_mev=meas[:, 1],
        meas_per_bin=meas[:, 2],
    )


# ---------------------------------------------------------------------------
# Bremsstrahlung cross-section
# ---------------------------------------------------------------------------


def ddcs_2bn(t_mev, k_mev, cos0):
    """Koch & Motz 2BN double-differential cross-section, up to a constant factor.

    ``t_mev`` electron kinetic energy, ``k_mev`` photon energy, ``cos0`` cosine of
    the angle between electron velocity and photon direction. Born approximation,
    no screening (adequate for a fully ionised plasma). Zero for k >= T.
    """
    t_mev, k_mev, cos0 = np.broadcast_arrays(
        np.asarray(t_mev, float), np.asarray(k_mev, float), np.asarray(cos0, float)
    )
    e0 = 1.0 + t_mev / ME_MEV
    k = k_mev / ME_MEV
    e = e0 - k
    ok = e > 1.0 + 1e-9
    e = np.where(ok, e, 2.0)
    p0 = np.sqrt(e0**2 - 1)
    p = np.sqrt(e**2 - 1)
    s2 = 1 - cos0**2
    d0 = e0 - p0 * cos0
    q2 = p0**2 + k**2 - 2 * p0 * k * cos0
    q = np.sqrt(q2)
    big_l = np.log((e * e0 - 1 + p * p0) / (e * e0 - 1 - p * p0))
    eps = np.log((e + p) / (e - p))
    eps_q = np.log((q + p) / np.abs(q - p))
    bracket = (
        8 * s2 * (2 * e0**2 + 1) / (p0**2 * d0**4)
        - 2 * (5 * e0**2 + 2 * e * e0 + 3) / (p0**2 * d0**2)
        - 2 * (p0**2 - k**2) / (q2 * d0**2)
        + 4 * e / (p0**2 * d0)
        + (big_l / (p * p0))
        * (
            4 * e0 * s2 * (3 * k - p0**2 * e) / (p0**2 * d0**4)
            + 4 * e0**2 * (e0**2 + e**2) / (p0**2 * d0**2)
            + (2 - 2 * (7 * e0**2 - 3 * e * e0 + e**2)) / (p0**2 * d0**2)
            + 2 * k * (e0**2 + e * e0 - 1) / (p0**2 * d0)
        )
        - 4 * eps / (p * d0)
        + (eps_q / (p * q)) * (4 / d0**2 - 6 * k / d0 - 2 * k * (p0**2 - k**2) / (q2 * d0))
    )
    val = (p / p0) / k * bracket
    return np.where(ok, np.clip(val, 0.0, None), 0.0)


def beta_of(t_mev: np.ndarray) -> np.ndarray:
    return np.sqrt(1 - 1 / (1 + np.asarray(t_mev, float) / ME_MEV) ** 2)


@lru_cache(maxsize=8)
def _cos_grid(n: int = 160) -> np.ndarray:
    # dense near |cos| = 1 where the relativistic emission cone lives
    u = np.linspace(-1, 1, n)
    return np.sign(u) * (1 - (1 - np.abs(u)) ** 3)


def _ddcs_table(t: np.ndarray, k: np.ndarray, cgrid: np.ndarray) -> np.ndarray:
    tt, kk, cc = np.meshgrid(t, k, cgrid, indexing="ij")
    return ddcs_2bn(tt, kk, cc)


def gyro_kernel(
    t: np.ndarray,
    k: np.ndarray,
    pitches: np.ndarray,
    weights: np.ndarray | None = None,
    n_phi: int = 96,
) -> np.ndarray:
    """``K[i, j] = beta(T_i) * <DDCS(T_i, k_j, cos psi)>`` for a line of sight perpendicular to B.

    For an electron with pitch angle ``theta`` and gyro-phase ``phi``, the angle psi
    between its velocity and the line of sight satisfies cos psi = sin(theta) cos(phi).
    The kernel is averaged over phi and over ``pitches`` with ``weights``.
    """
    t = np.asarray(t, float)
    k = np.asarray(k, float)
    pitches = np.atleast_1d(np.asarray(pitches, float))
    weights = np.ones(len(pitches)) if weights is None else np.asarray(weights, float)
    weights = weights / weights.sum()

    cgrid = _cos_grid()
    table = _ddcs_table(t, k, cgrid)  # (T, k, c)
    phi = (np.arange(n_phi) + 0.5) * np.pi / n_phi  # symmetric in phi -> [0, pi]
    out = np.zeros((len(t), len(k)))
    for th, w in zip(pitches, weights):
        if w == 0:
            continue
        c = np.sin(th) * np.cos(phi)
        idx = np.clip(np.searchsorted(cgrid, c) - 1, 0, len(cgrid) - 2)
        f = (c - cgrid[idx]) / (cgrid[idx + 1] - cgrid[idx])
        vals = table[:, :, idx] * (1 - f) + table[:, :, idx + 1] * f
        out += w * vals.mean(axis=2)
    return out * beta_of(t)[:, None]


def case_kernel(case: ITERCase, t: np.ndarray | None = None, n_pitch_max: int = 40) -> np.ndarray:
    """Kernel for a case's own (true) pitch distribution on grid ``t`` (default: its RE grid)."""
    t = case.e_re if t is None else t
    w = case.pitch_weights
    th = case.theta
    if len(th) > n_pitch_max:  # coarsen pitch sampling, weight-preserving
        edges = np.linspace(0, len(th), n_pitch_max + 1).astype(int)
        th = np.array([np.average(th[a:b], weights=w[a:b] + 1e-300) for a, b in zip(edges[:-1], edges[1:])])
        w = np.add.reduceat(w, edges[:-1])
    return gyro_kernel(t, case.k, th, w)


# ---------------------------------------------------------------------------
# Efficiency calibration and forward operator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransportModel:
    k: np.ndarray
    eta: np.ndarray  # photon-energy-only factor, absorbs all absolute constants
    fit_error: dict  # case -> median / max relative error of thin-target spectrum


def calibrate_efficiency(cases: list[ITERCase], significance: float = 1e-9) -> TransportModel:
    """Least-squares eta(k) such that eta(k) * sum_E U K = thin(k) over all cases.

    Log-space average: each case counts equally at each k, but only where its
    spectrum is significant (``thin > significance * max(thin)``); otherwise
    numerically tiny tails (1e-60) would dominate the fit. 1e-9 keeps the avalanche case up to 30 MeV (2.7e-7 of its peak).
    """
    k = cases[0].k
    models = []
    for c in cases:
        de = np.gradient(c.e_re)
        models.append((c.u * de) @ case_kernel(c))
    log_ratios = []
    for c, m in zip(cases, models):
        good = (m > 0) & (c.thin > significance * c.thin.max())
        log_ratios.append(np.where(good, np.log(np.where(good, c.thin, 1) / np.where(good, m, 1)), np.nan))
    stacked = np.vstack(log_ratios)
    if np.isnan(stacked).all(axis=0).any():
        raise ValueError("Some photon-energy bins have no significant calibration data")
    eta = np.exp(np.nanmean(stacked, axis=0))
    errors = {}
    for c, m in zip(cases, models):
        sel = c.thin > c.thin.max() * 1e-8
        rel = np.abs(eta[sel] * m[sel] / c.thin[sel] - 1)
        errors[c.name] = (float(np.median(rel)), float(rel.max()), float(k[sel].max()))
    return TransportModel(k=k, eta=eta, fit_error=errors)


def forward_operator(
    t_rec: np.ndarray,
    transport: TransportModel,
    detector: np.ndarray,
    pitches: np.ndarray = np.array([DEFAULT_PITCH_RAD]),
    pitch_weights: np.ndarray | None = None,
) -> np.ndarray:
    """``H[m, i]``: counts s^-1 in deposited bin m per m^-3 of REs in energy bin i."""
    k = transport.k
    dk = np.gradient(k)
    kern = gyro_kernel(t_rec, k, pitches, pitch_weights)  # (T, k)
    photons_per_bin = kern * transport.eta[None, :] * dk[None, :]  # photons/s per k-bin per m^-3
    return (photons_per_bin @ detector).T  # (m, T)


# ---------------------------------------------------------------------------
# REDF metrics (paper section 3 and tables 2-3)
# ---------------------------------------------------------------------------


def extrapolate_low_energy(e: np.ndarray, density_per_bin: np.ndarray, e_floor: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Paper: RE density below the reconstruction range = density of the lowest bin."""
    de = float(e[1] - e[0])
    n_extra = int(np.floor((e[0] - e_floor) / de))
    if n_extra <= 0:
        return e, density_per_bin
    e_low = e[0] - de * np.arange(n_extra, 0, -1)
    return np.concatenate([e_low, e]), np.concatenate([np.full(n_extra, density_per_bin[0]), density_per_bin])


def redf_metrics(e: np.ndarray, density_per_bin: np.ndarray, tail_fraction: float = 1e-3) -> dict:
    """E_RE^max, n_RE, beam energy density and RE current for a pitch-integrated REDF.

    ``density_per_bin`` is m^-3 per energy bin. E_RE^max is the energy above which the
    REs carry less than ``tail_fraction`` of the total beam energy (paper eq. 7 criterion).
    """
    e = np.asarray(e, float)
    n = np.clip(np.asarray(density_per_bin, float), 0, None)
    energy = n * e
    total = energy.sum()
    tail = np.cumsum(energy[::-1])[::-1] / total  # fraction carried by bins >= e_i
    above = np.flatnonzero(tail >= tail_fraction)
    e_max = float(e[above[-1]]) if above.size else float(e[0])
    current = E_CHARGE * C_LIGHT * float((n * beta_of(e)).sum()) * np.pi * R_RE_M**2
    return {
        "E_max_MeV": e_max,
        "n_RE_m3": float(n.sum()),
        "beam_energy_MeV_m3": float(total),
        "I_RE_A": current,
    }


# ---------------------------------------------------------------------------
# Noise model and reconstruction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ITERReconConfig:
    """Settings chosen on the four test cases (as the paper does in its fig. 10).

    n_iter=2000 / smooth_every=20 gave the best E_max and beam-energy accuracy for
    cases A-C at 1e4-1e5 counts; the paper's l=100 behaves similarly. The pitch
    angle is assumed (not reconstructed): 0.1 rad, as in the 1D test cases.
    """

    n_iter: int = 2000
    smooth_every: int = 20
    pitch_rad: float = DEFAULT_PITCH_RAD
    e_floor_mev: float = 0.05  # low-energy extrapolation limit for n_RE / current


def simulate_counts(rate_per_bin: np.ndarray, total_counts: float, rng: np.random.Generator) -> np.ndarray:
    """Paper section 5: scale to ``total_counts``, drop bins with < 1 expected count, add Poisson noise."""
    lam = np.asarray(rate_per_bin, float) * total_counts / float(np.sum(rate_per_bin))
    lam = np.where(lam >= 1.0, lam, 0.0)
    return rng.poisson(lam).astype(float)


def reconstruct_redf(
    counts: np.ndarray,
    h: np.ndarray,
    t_rec: np.ndarray,
    live_time_s: float,
    config: ITERReconConfig = ITERReconConfig(),
):
    """ML-EM with periodic smoothing. Returns (density per bin in m^-3, MLEMResult).

    ``h`` is ``forward_operator`` output (counts/s per m^-3); ``live_time_s`` converts it
    to counts so the result is an absolute RE density.
    """
    from src.mlem import run_mlem

    res = run_mlem(np.asarray(counts, float), h * live_time_s, n_iter=config.n_iter, smooth_every=config.smooth_every)
    return res.x, res
