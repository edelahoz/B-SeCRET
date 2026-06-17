"""
B-SeCRET GPU demo pipeline using simulated multifrequency maps.

GPU port of run.py.  Replaces:
  - mpi4py           → jax.vmap (all pixels in parallel on one GPU)
  - emcee (Fitter)   → BlackJAX NUTS (FitterGPU)
  - BSeCRET.Model    → ModelJAX
  - BSeCRET.Prior    → PriorJAX
  - broadcast_unit_conv / convert_units → convert_units_jax (JAX-traceable)

For multi-GPU / multi-node setups, split the pixel range manually across
nodes and call FitterGPU independently on each — no MPI needed.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import healpy as hp
import numpy as np
import pysm3
import pysm3.units as u

import BSeCRET
from BSeCRET.fitter_jax import FitterGPU
from BSeCRET.model_jax import ModelJAX, PriorJAX
from BSeCRET.parametric_models_jax import get_cmb_jax, get_powlaw_jax, get_mbb_jax
from BSeCRET.band_corrections_jax import convert_units_jax
from BSeCRET.clusters import get_equivalent_pixels
from BSeCRET.plot import cornerplot_gpu

# Enable 64-bit floats — required for accurate MCMC
jax.config.update("jax_enable_x64", True)


# -------------------------------------------------------------------
# Parse CLI arguments
# -------------------------------------------------------------------

import argparse

parser = argparse.ArgumentParser(description="Run BSeCRET GPU fitting pipeline.")
parser.add_argument("--niter-start",    type=int, default=0)
parser.add_argument("--niter-end",      type=int, default=10)
parser.add_argument("--rotangle",       type=int, required=True)
parser.add_argument("--version",        type=str, required=True)
parser.add_argument("--nside",          type=int, required=True)
parser.add_argument("--nside-cluster",  type=int, required=True)
parser.add_argument("--n-warmup",       type=int, default=500,
                    help="NUTS warmup steps (default 500)")
parser.add_argument("--n-samples",      type=int, default=1000,
                    help="NUTS posterior samples per pixel (default 1000)")

args = parser.parse_args()

NITER_START  = args.niter_start
NITER_END    = args.niter_end
ANGLE_ARCMIN = args.rotangle
VERSION      = args.version
NSIDE        = args.nside
NSIDE_CLUSTER= args.nside_cluster
N_WARMUP     = args.n_warmup
N_SAMPLES    = args.n_samples
CMB_SEED     = 42

if NSIDE < 0:
    raise ValueError("NSIDE cannot be negative")
if NSIDE_CLUSTER < 0:
    raise ValueError("NSIDE_CLUSTER cannot be negative")
if VERSION not in ("v1", "v1_diff_noise"):
    raise ValueError("VERSION must be 'v1' or 'v1_diff_noise'")
if ANGLE_ARCMIN < 0:
    raise ValueError("ANGLE_ARCMIN cannot be negative")


# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------

BASE_DIR = Path('/gpfs/projects/astro/shenoy/polangle')
OUT_DIR  = Path(os.getcwd())
SIM_DIR  = BASE_DIR / 'outputs' / str(NSIDE) / VERSION
FIT_DIR  = (
    OUT_DIR / "results" / str(NSIDE) / VERSION
    / f"{'c' + str(NSIDE_CLUSTER) + '_' if NSIDE_CLUSTER != 0 else ''}rot{ANGLE_ARCMIN}_gpu"
)

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIT_DIR, exist_ok=True)


# -------------------------------------------------------------------
# Instrument configuration
# -------------------------------------------------------------------

freqs = np.array([40, 50, 61, 77, 94, 118, 145, 182, 217, 280, 334, 402])
sens  = np.array([120.2, 43.0, 28.0, 11.5, 6.9, 4.5, 5.1, 5.1, 12.1, 15.8, 29.0, 131.3])

FG_MODELS      = ["s0", "d0"]
fg_models_flat = "_".join(FG_MODELS)
sp             = "QU"

d_sp = {"IQU": slice(None), "QU": slice(1, None), "I": 0, "Q": 1, "U": 2}


# -------------------------------------------------------------------
# Load maps
# -------------------------------------------------------------------

def read_maps(path, nside, channels, fg_models):
    signal_maps = np.zeros((len(channels), 3, 12 * nside ** 2))
    for i, channel in enumerate(channels):
        signal_maps[i] = hp.read_map(
            os.path.join(path, f"total_{nside}_{fg_models_flat}_{channel}GHz_{CMB_SEED}.fits"),
            field=(0, 1, 2),
        )
    return signal_maps


MAPS = read_maps(SIM_DIR, NSIDE, freqs, FG_MODELS)
MAPS = MAPS[:, d_sp[sp]]

print(f"Polarization angle miscalibration: {ANGLE_ARCMIN:.1f} arcmin")


# -------------------------------------------------------------------
# Optional polarization angle rotation
# -------------------------------------------------------------------

if sp == "QU" and ANGLE_ARCMIN != 0.0:
    alpha = np.deg2rad(ANGLE_ARCMIN / 60.0)
    if VERSION == "v1_diff_noise":
        angles = np.loadtxt(
            OUT_DIR / "results" / str(NSIDE) / "v1"
            / f"{'c' + str(NSIDE_CLUSTER) + '_' if NSIDE_CLUSTER != 0 else ''}rot{ANGLE_ARCMIN}"
            / "rotangle.txt"
        )
    else:
        angles = np.random.normal(0, alpha, size=MAPS.shape[0])
        np.savetxt(f"{FIT_DIR}/rotangle.txt", angles)
    print("Rotation angles for channels =", angles)

    Q     = MAPS[:, 0, :]
    U     = MAPS[:, 1, :]
    cos2a = np.cos(2 * angles)[:, None]
    sin2a = np.sin(2 * angles)[:, None]
    MAPS[:, 0, :] = Q * cos2a - U * sin2a
    MAPS[:, 1, :] = Q * sin2a + U * cos2a


# -------------------------------------------------------------------
# Build JAX sky model
# -------------------------------------------------------------------

# Unit conversion: uK_RJ → uK_CMB at each frequency
# convert_units_jax returns a JAX array; convert to numpy for fixed_pars
uds_conv = np.array(convert_units_jax("uK_RJ", "uK_CMB", freqs))

comp_models = {
    "cmb":   get_cmb_jax,
    "synch": get_powlaw_jax,
    "dust":  get_mbb_jax,
}

fixed_pars = {
    "cmb":   {"uds_conv": uds_conv},
    "synch": {"nu_ref": 40,  "uds_conv": uds_conv},
    "dust":  {"nu_ref": 402, "uds_conv": uds_conv},
}

d_subsets = {
    "amp":  ["cmbQ", "cmbU", "a_sQ", "a_sU", "a_dQ", "a_dU"],
    "spec": ["beta_s", "beta_d", "T_d"],
}

bsecret_model = ModelJAX(comp_models, sp=sp, fixed_pars=fixed_pars)
parnames      = bsecret_model.parnames
print(f"Model parameters: {parnames}")

prior_list = [
    (["beta_s"], "gaussian",         -3.1,       0.1),
    (["beta_d"], "gaussian",          1.54 - 2,  0.1),
    (["T_d"],    "uniform_gaussian",  5, 60,     20, 3),
]
bsecret_prior = PriorJAX(prior_list, parnames)


# -------------------------------------------------------------------
# Initial parameter estimates from pysm3
# -------------------------------------------------------------------

synch = pysm3.Sky(nside=NSIDE, preset_strings=[FG_MODELS[0]])
aux_s = synch.get_emission(fixed_pars["synch"]["nu_ref"] * u.GHz)
dust  = pysm3.Sky(nside=NSIDE, preset_strings=[FG_MODELS[1]])
aux_d = dust.get_emission(fixed_pars["dust"]["nu_ref"] * u.GHz)

d_inipar = {
    "a_sQ": np.array(aux_s[1].value),
    "a_sU": np.array(aux_s[2].value),
    "a_dQ": np.array(aux_d[1].value),
    "a_dU": np.array(aux_d[2].value),
}


# -------------------------------------------------------------------
# Clustering
# -------------------------------------------------------------------

npix_in  = 12 * NSIDE_CLUSTER ** 2
clusters = [get_equivalent_pixels(i, NSIDE_CLUSTER, NSIDE) for i in range(npix_in)]
print(f"{len(clusters) = }")

# "amp" fitting: per-pixel (no clusters); "spec" fitting: cluster-level
d_clusters = {"amp": False, "spec": True}


# -------------------------------------------------------------------
# Noise
# -------------------------------------------------------------------

sigma = np.repeat(sens[..., np.newaxis], len(sp), axis=1)
lnside = np.sqrt(4 * np.pi / (12 * NSIDE * NSIDE)) * 180 * 60 / np.pi
sigma /= lnside
# sigma shape: (n_freqs, n_sp)  →  broadcast to (n_freqs, n_pixels) below


# -------------------------------------------------------------------
# Helper: build initial parameter array for one iteration/subset
# -------------------------------------------------------------------

indices = np.arange(12 * NSIDE ** 2)

def get_initial_parameters(path, parnames, niter, subset, extension=""):
    initial_parameters = np.zeros((len(parnames), indices.size))

    if niter == 0:
        for i, pname in enumerate(parnames):
            if "cmb" in pname and subset == "amp":
                pass  # leave at zero
            elif pname[:2] == "a_" and subset == "amp":
                initial_parameters[i] = d_inipar[pname][indices]
            elif pname == "c_s":
                initial_parameters[i] = np.zeros(indices.size)
            elif pname == "beta_s":
                initial_parameters[i] = -3.1 * np.ones(indices.size)
            elif pname == "beta_d":
                initial_parameters[i] = (1.54 - 2) * np.ones(indices.size)
            elif pname == "T_d":
                initial_parameters[i] = 20.0 * np.ones(indices.size)
            else:
                initial_parameters[i] = BSeCRET.read_maps(
                    path, stds=False, parnames=[pname],
                    extension=extension + f"_niter{niter}",
                ).squeeze()
    else:
        print("Reading parameters from previous iteration")
        initial_parameters = BSeCRET.read_maps(
            path, stds=False, parnames=parnames,
            extension=extension + f"_niter{niter - 1}",
        )
        if subset == "spec":
            amp_pars = d_subsets["amp"]
            fit_par  = bsecret_model.get_fit_par(subset="amp")
            initial_parameters[fit_par] = BSeCRET.read_maps(
                path, stds=False, parnames=amp_pars,
                extension=extension + f"_niter{niter}",
            )
    return initial_parameters


# -------------------------------------------------------------------
# Main loop
# -------------------------------------------------------------------

extension = f"_LB_nside{NSIDE}_{'_'.join(FG_MODELS)}_gauss_T_d_priors_conditional_gpu"

t_start = time.perf_counter()

for n in range(NITER_START, NITER_END):
    print(f"\n{'='*40}\nIteration {n}/{NITER_END - 1}\n{'='*40}")

    for subset in d_subsets.keys():
        print(f"\n--- Subset: '{subset}' ---")

        fit_clusters = d_clusters[subset]
        fit_par      = bsecret_model.get_fit_par(subset=subset)
        parname_fit  = np.array(parnames)[fit_par]

        initial_parameters = get_initial_parameters(FIT_DIR, parnames, n, subset,
                                                     extension=extension)
        theta_fit   = initial_parameters[fit_par][:, indices]
        theta_fixed = initial_parameters[~fit_par][:, indices]

        print(f"theta_fit shape:   {theta_fit.shape}")
        print(f"theta_fixed shape: {theta_fixed.shape}")
        print(f"initial_parameters[:,0]: {initial_parameters[:, 0]}")

        # Generate JAX model and prior for this subset
        # fixed_theta=None → deferred (per-pixel) fixed params via cond_theta
        model_fn = bsecret_model.generate_model(fit_par=fit_par)
        prior_fn = bsecret_prior.generate_prior(fit_par=fit_par)

        print(f"Initializing FitterGPU  (fit_clusters={fit_clusters}) ...")
        fitter = FitterGPU(
            signal=MAPS,
            model_func=model_fn,
            freqs=freqs,
            sigma=sigma,
            initial_parameters=theta_fit,
            prior_func=prior_fn,
            indices=indices,
            nside=NSIDE,
            sp=sp,
        )

        t0 = time.perf_counter()
        print(f"Fitting '{subset}' parameters ...")

        values, stds = fitter.fit_parameters(
            n_warmup=N_WARMUP,
            n_samples=N_SAMPLES,
            fit_par=fit_par,
            clusters=clusters if fit_clusters else None,
            # Per-pixel fixed parameters (replaces iter_fixed_theta / MPI path)
            cond_theta=theta_fixed,
        )

        t1 = time.perf_counter()
        print(f"Time for '{subset}' (iter={n}): {(t1 - t0) / 60:.2f} min")

        print("Writing maps ...")
        BSeCRET.write_out_maps(
            FIT_DIR,
            values,
            stds=stds,
            parnames=parname_fit,
            extension=extension + f"_niter{n}",
            indices=indices,
            nside=NSIDE,
            clusters=clusters if fit_clusters else None,
        )

t_end = time.perf_counter()
print(f"\nOverall time: {(t_end - t_start) / 60:.2f} min")
