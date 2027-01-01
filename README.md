# fMRIPost

[![PyPI - Version](https://img.shields.io/pypi/v/fmripost.svg)](https://pypi.org/project/fmripost/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/fmripost.svg)](https://pypi.org/project/fmripost/)
[![Documentation](https://readthedocs.org/projects/fmripost/badge/?version=latest)](https://fmripost.readthedocs.io/en/latest/)
[![Test Status](https://github.com/nipreps/fmripost/actions/workflows/test.yml/badge.svg)](https://github.com/nipreps/fmripost/actions/workflows/test.yml)
[![Codecov](https://codecov.io/gh/nipreps/fmripost/branch/main/graph/badge.svg)](https://app.codecov.io/gh/nipreps/fmripost)
[![License](https://img.shields.io/github/license/nipreps/fmripost)](https://github.com/nipreps/fmripost/blob/main/LICENSE)

Shared code for the fMRIPost tools, which postprocess
[fMRIPrep](https://github.com/nipreps/fmriprep) derivatives:
[fMRIPost-AROMA](https://github.com/nipreps/fmripost-aroma),
[fMRIPost-phase](https://github.com/nipreps/fmripost-phase),
[fMRIPost-rapidtide](https://github.com/nipreps/fmripost-rapidtide),
[fMRIPost-tedana](https://github.com/nipreps/fmripost-tedana),
and the [fMRIPost-template](https://github.com/nipreps/fmripost-template) they are built from.

This is a library, not a BIDS App. It holds the code that is the same in every tool
(see [nipreps/fmripost-template#59](https://github.com/nipreps/fmripost-template/issues/59)):

| Module | What it does |
|---|---|
| `fmripost.utils.collect` | Collect a run's fMRIPrep derivatives (BOLD, references, transforms, anatomicals, fieldmaps) with [nipost](https://github.com/nipreps/nipost) |
| `fmripost.utils.planning` | Per-run plans: which output spaces to collect or generate, slice timing, dummy scans, Jacobian modulation |
| `fmripost.utils.fmriprep_records` | Read what fMRIPrep recorded about a run (`fmriprep.toml`, sidecars, confounds) |
| `fmripost.interfaces.nipost` | Resample a BOLD series in one step (head motion, susceptibility distortion, normalization) with nipost |
| `fmripost.workflows.resampling` | Generate BOLD series that fMRIPrep did not write, from the raw data |
| `fmripost.workflows.runs` | Find the runs to postprocess, and obtain their BOLD series in every planned space |
| `fmripost.workflows.denoising` | Remove thermal noise from the raw magnitude, and phase, of a run: each echo with [svht_denoise](https://github.com/PennLINC/svht_denoise), or all echoes together (`fmripost.utils.denoising`) |
| `fmripost.interfaces.confounds` | `FilterDropped`, for CompCor-style metadata; `AFNIMotionParams`, motion parameters from head-motion transforms; `FMRISummary`, the carpet plot |
| `fmripost.utils.transforms` | Conversion between AFNI 3dvolreg motion parameters and RAS+ affines |
| `fmripost.interfaces.afni` | `TShift`, for slice-timing correction |
| `fmripost.utils.bids` | `check_pipeline_version` |
| `fmripost.utils.misc` | `check_deps`, `estimate_bold_mem_usage` |
| `fmripost._warnings` | Route Python warnings to the `py.warnings` logger, on import |

## Settings come from the caller

The library has no configuration of its own. What differs between tools, or comes from
a tool's command line, is passed in as arguments:

- the space each tool runs in (`processing_space`, e.g. `('MNI152NLin6Asym', {'res': '2'})`)
  and the references it always needs (`required_references`);
- `--force`, `--ignore`, `--slice-time-ref`, `--error-on-warnings`, the BIDS filters,
  the output directory and the run UUID.

Messages go to NiPype's `nipype.workflow` logger.

## Relation to fMRIPrep

`fmripost` reads fMRIPrep's derivatives and records but does not depend on fMRIPrep.
fMRIPrep is needed only by the tests, which compare resampling with fMRIPrep's.

- `fmripost.interfaces.afni.TShift` is a copy of fMRIPrep's, until it moves to NiWorkflows
  ([nipreps/fmriprep#3758](https://github.com/nipreps/fmriprep/issues/3758)).
- `fmripost.interfaces.confounds.AFNIMotionParams` (with `fmripost.utils.transforms`) and
  `FMRISummary` are copies of fMRIPrep's, until they move to NiWorkflows and NiReports
  ([nipreps/fmriprep#3757](https://github.com/nipreps/fmriprep/issues/3757),
  [nipreps/nireports#314](https://github.com/nipreps/nireports/issues/314)).
- The estimation method of a run's fieldmap, which decides whether fMRIPrep applied
  Jacobian modulation, is inferred from the fieldmap's `RawSources` with sdcflows' rules
  (`fmripost.utils.planning.fieldmap_method`), instead of searching the raw dataset for
  estimators with fMRIPrep's `map_fieldmap_estimation`.
- fMRIPrep writes no run-to-fieldmap transform for a dynamic fieldmap (MEDIC). The one it
  applied to a run is found from the `Sources` of the run's BOLD reference.

See [nipreps/fmripost-template#58](https://github.com/nipreps/fmripost-template/issues/58).

## Development

```bash
pip install -e . --group test
pytest
```

or, with [tox](https://tox.wiki) and [tox-uv](https://github.com/tox-dev/tox-uv):

```bash
tox -e dev
```

## License

Apache License 2.0. See [LICENSE](https://github.com/nipreps/fmripost/blob/main/LICENSE).
