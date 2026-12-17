"""Read what fMRIPrep recorded about a run, for :mod:`fmripost.utils.planning`.

These functions do the I/O the pure decision functions in
:mod:`~fmripost.utils.planning` leave to their caller.

.. autofunction:: find_fmriprep_configs
.. autofunction:: load_sidecars
.. autofunction:: read_confounds_columns
.. autofunction:: detect_dummy_scans

"""

from __future__ import annotations

import json
import logging
import tomllib
from collections.abc import Iterable, Mapping
from functools import cache
from pathlib import Path

from fmripost.utils.planning import select_fmriprep_configs

LOGGER = logging.getLogger('nipype.workflow')


def find_fmriprep_configs(
    fmriprep_dirs: Iterable[str | Path],
    entities: Mapping,
) -> dict[str, dict]:
    """Load the ``fmriprep.toml`` files of every fMRIPrep run that processed a run's data.

    fMRIPrep writes one configuration per processing group and run, in
    ``sub-<label>/log/<uuid>/`` or ``sub-<label>/ses-<group>/log/<uuid>/``. The session
    folder name may be a hash, so every configuration of the subject is read and
    filtered on its ``processing_groups``, task and BOLD filters (see
    :func:`~fmripost.utils.planning.select_fmriprep_configs`).

    Parameters
    ----------
    fmriprep_dirs
        fMRIPrep derivatives datasets.
    entities
        Entities of the run (see :func:`~fmripost.utils.collect.run_entities`).

    Returns
    -------
    configs
        Parsed configurations, keyed by file path.

    """
    subject = entities['subject']
    configs = {}
    for fmriprep_dir in fmriprep_dirs:
        subject_dir = Path(fmriprep_dir) / f'sub-{subject}'
        for path in sorted(subject_dir.glob('**/log/*/fmriprep.toml')):
            if not path.is_file():
                # e.g., a DataLad dataset whose file content was not retrieved
                LOGGER.warning(f'Skipping unreadable fMRIPrep configuration: {path}')
                continue

            with path.open('rb') as fobj:
                configs[str(path)] = tomllib.load(fobj)

    return select_fmriprep_configs(
        configs,
        subject,
        entities.get('session'),
        entities=entities,
    )


def load_sidecars(paths: Iterable[str | Path]) -> dict[str, dict]:
    """Load JSON sidecars, keyed by file path."""
    return {str(path): json.loads(Path(path).read_text()) for path in paths}


def read_confounds_columns(confounds_file: str | Path | None) -> list[str] | None:
    """Return the column names of a confounds TSV file, or ``None`` without one."""
    if not confounds_file:
        return None

    with Path(confounds_file).open() as fobj:
        return fobj.readline().rstrip('\r\n').split('\t')


def detect_dummy_scans(bold_file: str | Path) -> int:
    """Detect non-steady-state volumes as fMRIPrep's fit workflow does.

    Mirrors ``init_raw_boldref_wf`` (``fmriprep/workflows/bold/reference.py``), which
    runs niworkflows' ``NonsteadyStatesDetector`` on the raw BOLD series, and
    ``pass_dummy_scans`` without a user-set count.

    Detection reads the whole series, so its result is cached per file.
    """
    return _detect_dummy_scans(str(Path(bold_file).absolute()))


@cache
def _detect_dummy_scans(bold_file: str) -> int:
    from niworkflows.interfaces.bold import NonsteadyStatesDetector
    from niworkflows.utils.misc import pass_dummy_scans

    result = NonsteadyStatesDetector(in_file=bold_file).run()
    return int(pass_dummy_scans(result.outputs.n_dummy, None))
