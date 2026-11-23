# Third-party notices

## fastcc

The `src/BSeCRET/fastcc/` directory contains code adapted from [Mike Peel's `fastcc` repository](https://github.com/mpeel/fastcc), which is released under GPL-3.0.

The B-SeCRET copy includes local modifications and is distributed as part of this GPL-3.0 project. Please preserve the upstream attribution and cite the associated work when using the colour-correction functionality:

Peel, M. W., et al. (2022), *Fast colour corrections for Planck/WMAP/QUIJOTE etc.*, Research Notes of the AAS, 6, 252. DOI: [10.3847/2515-5172/aca6eb](https://doi.org/10.3847/2515-5172/aca6eb).

The repository also contains calibration and reference data associated with the supported experiments. Before redistributing modified or extracted versions of those files, users should consult the original data providers and preserve the relevant acknowledgements and terms.

## Local fastcc changes

The B-SeCRET copy is based on the upstream `fastcc` code at commit [`147f7626`](https://github.com/mpeel/fastcc/commit/147f7626e1d7f44d39aa3560e987d86866dfb3ee). Relative to that snapshot:

- `fastcc.py` adds an unbounded `lru_cache` to `fastcc()` and adds the `fastcc_setup()` helper used by B-SeCRET's systematic-model functions.
- `interpcc.py` adds caching to `interpcc_setup()` and a wrapper for the scalar and array calls used by B-SeCRET.
- The B-SeCRET distribution retains only the runtime modules and calibration table, 

## Calibration data

The FITS tables in `src/BSeCRET/fastcc/ricardo_cc/` are redistributed byte-identical to the files in upstream `fastcc`. The `fastcc` repository does not provide a licence or complete provider-by-provider provenance statement for these binary tables. B-SeCRET therefore does not assign them a new independent licence. Users redistributing or extracting the tables should preserve this notice, the upstream `fastcc` attribution, and any acknowledgements or terms required by the original instrument-data providers.

