# B-SeCRET

B-SeCRET (Bayesian Separation of Components and Residuals Estimate Tool) is a Python package for pixel-based, parametric component separation of cosmic microwave background (CMB) maps.

It fits parametric spectral energy distribution (SED) models to multi-frequency maps using Bayesian priors and MCMC sampling. The package also contains utilities for map I/O, unit and bandpass corrections, generalized least-squares weights, and selected instrumental systematic models.

## Installation

Clone the repository and install it with pip:

```bash
git clone https://github.com/edelahoz/B-SeCRET.git
cd B-SeCRET
python -m pip install .
```

For development:

```bash
python -m pip install --editable .
```

The simulation and posterior notebooks use PySM3 to generate example sky
maps. Install the optional example dependency if you want to run those cells:

```bash
python -m pip install ".[examples]"
```


## Repository layout

- `src/BSeCRET/`: package source code.
- `examples/`: exploratory Jupyter notebooks and the small reference inputs used by them.
- `docs/API.md`: overview of the public functions, classes, and data conventions.


## Main public objects

The top-level package exposes:

```python
from BSeCRET import Fitter, Model, Prior
```

Useful modules include:

- `BSeCRET.parametric_models`: CMB, power-law, modified-blackbody, and related SED models.
- `BSeCRET.band_corrections`: unit and bandpass corrections.
- `BSeCRET.systematic_models`: selected calibration and colour-correction models.
- `BSeCRET.IO`: HEALPix map input/output helpers.
- `BSeCRET.plot`: chain and posterior plotting helpers.

Input maps and uncertainties should be documented with their frequency ordering, units, polarization convention, HEALPix ordering, and array shapes. Those conventions are currently illustrated in the notebooks.

## Citation

If you use B-SeCRET in research, please cite the method publication:

> de la Hoz, E., Vielva, P., Barreiro, R. B., and Martínez-González, E. (2020), “On the detection of CMB B-modes from ground at low frequency,” *Journal of Cosmology and Astroparticle Physics*, 2020(6), 006. DOI: [10.1088/1475-7516/2020/06/006](https://doi.org/10.1088/1475-7516/2020/06/006).

The repository also contains `CITATION.cff` for machine-readable citation metadata.

The bundled `fastcc` code is adapted from Mike Peel's `fastcc` repository. If you use its colour-correction functionality, please also cite Peel et al. (2022), DOI: [10.3847/2515-5172/aca6eb](https://doi.org/10.3847/2515-5172/aca6eb), and see `THIRD_PARTY_NOTICES.md`.

## License

B-SeCRET is released under the GNU General Public License version 3. See [`LICENSE`](LICENSE).

The bundled calibration files and adapted `fastcc` source are identified in `THIRD_PARTY_NOTICES.md`; their provenance and citations should be preserved when redistributing the repository.
