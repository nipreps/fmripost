"""Collect fMRIPrep derivatives with nipost.

.. autofunction:: collect_runs
.. autofunction:: collect_run
.. autoclass:: RunInputs

"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
from collections.abc import Callable, Iterable, Sequence
from functools import cache
from pathlib import Path

import msgspec
from bids.layout import parse_file_entities
from nipost.bids import collect_derivatives, collect_fieldmaps, load_spec, sanitize_space

from fmripost.data import load as load_data

LOGGER = logging.getLogger('nipype.workflow')

#: Entities that identify a BOLD run, named as in niworkflows' nipreps.json.
#: Other entities of the run's file (e.g., ``space``, ``desc``) must not filter
#: queries for the run's other derivatives.
RUN_ENTITIES = (
    'subject',
    'session',
    'task',
    'acquisition',
    'ceagent',
    'reconstruction',
    'direction',
    'run',
)

#: Coregistration chains fMRIPrep may write, depending on ``--bold-coreg-level``
COREG_CHAINS = (
    ('run2anat',),
    ('run2session', 'session2anat'),
    ('run2subject', 'subject2anat'),
)

#: Nonstandard spaces whose BOLD outputs carry no ``space`` entity
_NO_SPACE_ENTITY = ('func', 'bold', 'boldref', 'run')

#: Hemispheres, in the order every surface file pair lists them
HEMISPHERES = ('L', 'R')

_DENSITY = re.compile(r'_den-([a-zA-Z0-9]+)_')

#: Labels fMRIPrep gives its anatomical reference in transform names
ANAT_LABELS = ('anat', 'T1w', 'T2w')

#: The fieldmap a BOLD reference cites as a source when it is dynamic (MEDIC)
_DYNAMIC_FIELDMAP = re.compile(
    r'_fmapid-(?P<fmapid>[a-zA-Z0-9]+)_desc-preproc_fieldmap\.nii(?:\.gz)?$'
)

#: fMRIPrep ``workflow`` settings collected into ``RunInputs.fmriprep_settings``
FMRIPREP_SETTINGS = ('run_msmsulc', 'project_goodvoxels')

#: For each grayordinate density, the references a CIFTI dense time series is made
#: from: the fsLR surfaces and MNI152NLin6Asym at the HCP atlas resolution, as
#: niworkflows' ``GenerateCifti`` uses them
CIFTI_SOURCES = {
    '91k': (('fsLR', {'den': '32k'}), ('MNI152NLin6Asym', {'res': '2'})),
    '170k': (('fsLR', {'den': '59k'}), ('MNI152NLin6Asym', {'res': '6'})),
}

# BIDS labels are alphanumeric; '+' joins a template and its cohort (MNIInfant+2)
_FROM = re.compile(r'(?:^|_)from-([A-Za-z0-9+]+)_')
_TO = re.compile(r'(?:^|_)to-([A-Za-z0-9+]+)_')


@dataclasses.dataclass(frozen=True)
class RunInputs:
    """Derivatives of one BOLD run, collected from one or more fMRIPrep datasets.

    Missing items are ``None`` (or empty containers).
    """

    #: The file that identifies the run: raw BOLD, or preprocessed BOLD in
    #: derivatives-only mode
    bold_file: str
    #: Run-identifying entities, named as in nipreps.json
    entities: dict
    #: Head-motion correction transforms (orig -> run boldref)
    hmc: str | None = None
    #: Transforms from the run boldref to the anatomical reference, in order
    coreg_chain: tuple[str, ...] | None = None
    #: BOLD references from nipost's ``func`` spec (``hmc``, ``run``, ...)
    boldrefs: dict = dataclasses.field(default_factory=dict)
    #: The fieldmap that applies to the run, if any
    fmap_id: str | None = None
    #: Transform from the run boldref to the fieldmap (none for a dynamic fieldmap)
    run2fmap: str | None = None
    #: Whether the fieldmap is dynamic (MEDIC): estimated from the run's own echoes,
    #: with one field per volume, on the grid of the raw series. fMRIPrep writes no
    #: coefficients and no transform for it.
    dynamic_fmap: bool = False
    #: The fieldmap's derivatives (``fieldmap``, ``coeffs``, ``magnitude``)
    fieldmap: dict = dataclasses.field(default_factory=dict)
    #: fMRIPrep confounds
    confounds: str | None = None
    #: Brain mask in the space of the coregistration boldref
    bold_mask: str | None = None
    #: Sidecars of every preprocessed BOLD series of the run
    preproc_sidecars: tuple[str, ...] = ()
    #: Preprocessed BOLD and mask per output reference (see :func:`reference_key`).
    #: For a surface space, only ``bold``, as a ``{'L': path, 'R': path}`` pair.
    preproc: dict = dataclasses.field(default_factory=dict)
    #: Every image-mode transform among fMRIPrep's anatomical derivatives, in either
    #: direction (e.g., ``from-T1w_to-MNI152NLin6Asym``, ``from-fsnative_to-T1w``),
    #: for :func:`nipost.find_transform_chain`. Sorted by file name.
    anat_xfms: tuple[str, ...] = ()
    #: Anatomical-to-template transforms of the requested templates, keyed by
    #: template (cohort-sanitized): the files of ``anat_xfms`` from ``anat``, ``T1w``
    #: or ``T2w`` to the template. Kept until every planner searches ``anat_xfms``.
    anat2std: dict = dataclasses.field(default_factory=dict)
    #: Template-to-anatomical transforms, keyed as ``anat2std``
    std2anat: dict = dataclasses.field(default_factory=dict)
    #: Anatomical images from nipost's ``anat`` spec (``dseg``, ``t1w_preproc``, ...),
    #: and FreeSurfer's segmentation (``aseg``) if requested and fMRIPrep ran FreeSurfer
    anat: dict = dataclasses.field(default_factory=dict)
    #: fMRIPrep's CIFTI dense time series, at the requested grayordinate density
    cifti: str | None = None
    #: fMRIPrep's cortical surfaces, collected only when a surface space is requested.
    #: Each file is a ``{'L': path, 'R': path}`` pair:
    #:
    #: - ``white``, ``pial``, ``midthickness``: fsnative surfaces
    #: - ``cortex_mask``: fsnative cortex mask
    #: - ``spheres``: registration spheres, keyed as ``fsLR:desc-msmsulc``
    #: - ``resampled_surfaces``: surfaces on a template's vertices, keyed as
    #:   ``fsLR:den-32k``, then by surface (``white``, ``pial``, ``midthickness``)
    surfaces: dict = dataclasses.field(default_factory=dict)
    #: fMRIPrep's good-voxels mask (``space-T1w_desc-goodvoxels_mask``), written with
    #: ``--project-goodvoxels`` when the run had surface or CIFTI outputs
    goodvoxels_mask: str | None = None
    #: fMRIPrep's surface settings, as its configurations of the run agree on them,
    #: collected with the surfaces or a CIFTI density (see :data:`FMRIPREP_SETTINGS`).
    #: A setting is ``None`` when no configuration records it.
    fmriprep_settings: dict = dataclasses.field(default_factory=dict)
    #: The raw series of every echo of a multi-echo run, in echo order (from the raw
    #: dataset; empty for a single-echo run or in derivatives-only mode)
    raw_echoes: tuple[str, ...] = ()
    #: fMRIPrep's preprocessed series of every echo, in the BOLD reference, in echo
    #: order (``--me-output-echos``)
    echoes: tuple[str, ...] = ()
    #: The echo-combination weights fMRIPrep wrote in the BOLD reference: one volume
    #: per echo, in the order of the ``EchoTime`` list of its sidecar
    echo_weights: str | None = None
    #: fMRIPrep's T2* map in the BOLD reference, which it writes for multi-echo runs
    t2star: str | None = None

    @property
    def multi_echo(self) -> bool:
        """Whether the run is multi-echo, as its raw data or fMRIPrep's outputs show.

        Examples
        --------
        >>> RunInputs(bold_file='bold.nii.gz', entities={}).multi_echo
        False
        >>> RunInputs(bold_file='bold.nii.gz', entities={}, t2star='T2starmap.nii.gz').multi_echo
        True

        """
        return len(self.raw_echoes) > 1 or len(self.echoes) > 1 or bool(self.t2star)

    @property
    def fmap_files(self) -> tuple[str, ...]:
        """The files that correct the run's distortions, to list as its sources.

        Examples
        --------
        >>> RunInputs(bold_file='bold.nii.gz', entities={}).fmap_files
        ()
        >>> RunInputs(
        ...     bold_file='bold.nii.gz',
        ...     entities={},
        ...     fmap_id='auto00000',
        ...     run2fmap='run2fmap.txt',
        ...     fieldmap={'fieldmap': 'fmap.nii.gz', 'coeffs': ['coeff.nii.gz']},
        ... ).fmap_files
        ('run2fmap.txt', 'coeff.nii.gz')
        >>> RunInputs(
        ...     bold_file='bold.nii.gz',
        ...     entities={},
        ...     fmap_id='medic',
        ...     dynamic_fmap=True,
        ...     fieldmap={'fieldmap': 'fmap.nii.gz'},
        ... ).fmap_files
        ('fmap.nii.gz',)

        """
        if not self.fmap_id:
            return ()

        if self.dynamic_fmap:
            return (self.fieldmap['fieldmap'],)

        coeffs = self.fieldmap['coeffs']
        return (self.run2fmap, *([coeffs] if isinstance(coeffs, str) else coeffs))

    @property
    def coreg_source(self) -> str | None:
        """The ``from`` entity of the first coregistration transform (``run``, ``boldref``).

        Examples
        --------
        >>> RunInputs(
        ...     bold_file='bold.nii.gz',
        ...     entities={},
        ...     coreg_chain=(
        ...         'sub-01_from-run_to-session_mode-image_xfm.txt',
        ...         'sub-01_from-session_to-T1w_mode-image_xfm.txt',
        ...     ),
        ... ).coreg_source
        'run'

        """
        return _transform_spaces(self.coreg_chain[0])[0] if self.coreg_chain else None

    @property
    def coreg_target(self) -> str | None:
        """The ``to`` entity of the last coregistration transform (``anat``, ``T1w``, ``T2w``).

        Examples
        --------
        >>> RunInputs(
        ...     bold_file='bold.nii.gz',
        ...     entities={},
        ...     coreg_chain=('sub-01_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt',),
        ... ).coreg_target
        'T1w'
        >>> RunInputs(bold_file='bold.nii.gz', entities={}).coreg_target is None
        True

        """
        return _transform_spaces(self.coreg_chain[-1])[1] if self.coreg_chain else None

    @property
    def anat_ref(self) -> str | None:
        """The space of fMRIPrep's anatomical reference: ``T1w``, ``T2w`` or ``None``.

        ``T1w`` when ``t1w_preproc`` was collected, otherwise ``T2w`` when ``t2w_preproc``
        was (fMRIPrep run on T2w-only data). The cortical surfaces are in this space.

        Examples
        --------
        >>> RunInputs(bold_file='bold.nii.gz', entities={}, anat={'t2w_preproc': 'x'}).anat_ref
        'T2w'

        """
        if self.anat.get('t1w_preproc'):
            return 'T1w'

        if self.anat.get('t2w_preproc'):
            return 'T2w'

        return None

    def as_dict(self) -> dict:
        """Return a JSON-compatible dictionary (tuples become lists), for logging."""
        return json.loads(json.dumps(dataclasses.asdict(self)))


@cache
def _pipeline_spec() -> dict:
    return load_spec(load_data('collect.yml'))


#: fMRIPrep 25 names the run's BOLD-reference-to-fieldmap transform
#: ``from-boldref_to-<fmapid>_mode-image_desc-fmap_xfm.txt``, which nipost's
#: ``func`` spec does not match (it expects ``from-run`` with ``desc-fmap``,
#: or ``from-boldref`` without a ``desc``).
_RUN2FMAP_BOLDREF_DESC = {
    'datatype': 'func',
    'from': 'boldref',
    'to': '{fmapid}',
    'desc': 'fmap',
    'mode': 'image',
    'suffix': 'xfm',
    'extension': '.txt',
}


@cache
def _nipost_spec(name: str) -> dict:
    spec = load_spec(name)
    if name != 'func':
        return spec

    group = spec['fmap_transforms']
    query = group.queries['run2fmap']
    if _RUN2FMAP_BOLDREF_DESC in query.entities:
        return spec

    entities = [query.entities[0], _RUN2FMAP_BOLDREF_DESC, *query.entities[1:]]
    queries = {**group.queries, 'run2fmap': msgspec.structs.replace(query, entities=entities)}
    return {**spec, 'fmap_transforms': msgspec.structs.replace(group, queries=queries)}


def canonical_reference(space: str, spec: dict | None = None) -> tuple[str, dict]:
    """Return the canonical form of an output reference.

    Every nonstandard space without a ``space`` entity (``func``, ``run``, ``bold``,
    ``boldref``) is the run's coregistration BOLD reference, and becomes ``func``.

    Examples
    --------
    >>> canonical_reference('boldref')
    ('func', {})
    >>> canonical_reference('MNI152NLin6Asym', {'res': '2'})
    ('MNI152NLin6Asym', {'res': '2'})

    """
    if space in _NO_SPACE_ENTITY:
        return 'func', {}

    return space, dict(spec or {})


def reference_key(space: str, spec: dict) -> str:
    """Return a unique, readable key for an output reference.

    Numeric resolution labels are written without leading zeros, so that both
    spellings of a resolution (e.g., ``2`` and ``02``) give the same key.

    Examples
    --------
    >>> reference_key('MNI152NLin6Asym', {'res': '2'})
    'MNI152NLin6Asym:res-2'
    >>> reference_key('MNI152NLin6Asym', {'res': '02'})
    'MNI152NLin6Asym:res-2'
    >>> reference_key('MNI152NLin6Asym', {'res': 'native'})
    'MNI152NLin6Asym:res-native'
    >>> reference_key('MNIPediatricAsym', {'res': '2', 'cohort': '1'})
    'MNIPediatricAsym:cohort-1:res-2'
    >>> reference_key('T1w', {})
    'T1w'

    """
    spec = dict(spec)
    if str(spec.get('res', '')).isdigit():
        spec['res'] = str(int(spec['res']))

    return ''.join([space, *(f':{key}-{value}' for key, value in sorted(spec.items()))])


def template_key(space: str, spec: dict) -> str:
    """Return the ``to`` entity of an anatomical-to-template transform.

    Examples
    --------
    >>> template_key('MNI152NLin6Asym', {'res': '2'})
    'MNI152NLin6Asym'
    >>> template_key('MNIPediatricAsym', {'res': '2', 'cohort': '1'})
    'MNIPediatricAsym+1'

    """
    cohort = spec.get('cohort')
    return sanitize_space(f'{space}:cohort-{cohort}' if cohort is not None else space)


def run_entities(bold_file: str | Path, filters: dict | None = None) -> dict:
    """Return the entities that identify the run of ``bold_file``.

    Every entity of :data:`RUN_ENTITIES` is returned. Those absent from the file
    name are ``None``, which PyBIDS queries read as "absent", so that queries for
    the run's derivatives do not match runs that differ only by having one of them
    (e.g., ``task-rest_acq-mb`` for ``task-rest``).

    ``filters`` only supply the subject, when it cannot be parsed from the path:
    the file name identifies the run.

    Examples
    --------
    >>> entities = run_entities(
    ...     'sub-01/ses-1/func/sub-01_ses-1_task-rest_run-2_space-MNI152NLin6Asym_'
    ...     'res-2_desc-preproc_bold.nii.gz'
    ... )
    >>> {key: value for key, value in entities.items() if value is not None}
    {'subject': '01', 'session': '1', 'task': 'rest', 'run': 2}
    >>> [key for key, value in entities.items() if value is None]
    ['acquisition', 'ceagent', 'reconstruction', 'direction']

    The file name wins over ``filters``:

    >>> entities = run_entities(
    ...     'sub-01_task-rest_acq-mb_bold.nii.gz',
    ...     {'subject': '01', 'acquisition': 'other', 'run': 1},
    ... )
    >>> {key: value for key, value in entities.items() if value is not None}
    {'subject': '01', 'task': 'rest', 'acquisition': 'mb'}

    """
    parsed = parse_file_entities(str(bold_file))
    entities = {key: parsed.get(key) for key in RUN_ENTITIES}
    if entities['subject'] is None:
        # PyBIDS only parses the subject after a path separator (sub-<label>/...)
        entities['subject'] = (filters or {}).get('subject')

    if entities['subject'] is None:
        raise ValueError(f'Cannot determine the subject of {bold_file}')

    return entities


def drop_echo(bold_file: str | Path) -> str:
    """Return ``bold_file`` without its ``echo`` entity.

    fMRIPrep combines the echoes of a multi-echo run into one series, whose
    derivatives carry no ``echo`` entity. This name stands for the combined run.

    Examples
    --------
    >>> drop_echo('sub-01/func/sub-01_task-rest_echo-2_part-mag_bold.nii.gz')
    'sub-01/func/sub-01_task-rest_part-mag_bold.nii.gz'
    >>> drop_echo('sub-01/func/sub-01_task-rest_bold.nii.gz')
    'sub-01/func/sub-01_task-rest_bold.nii.gz'

    """
    path = Path(bold_file)
    return str(path.with_name(re.sub(r'_echo-[a-zA-Z0-9]+(?=_)', '', path.name)))


def first_echoes(bold_files: Iterable[str]) -> list[str]:
    """Keep one raw BOLD file per run: the first echo of each multi-echo run.

    fMRIPrep processes the echoes of a run together, and takes the first echo
    for its BOLD reference and non-steady-state detection.

    Examples
    --------
    >>> first_echoes([
    ...     'sub-01_task-me_echo-2_bold.nii.gz',
    ...     'sub-01_task-me_echo-1_bold.nii.gz',
    ...     'sub-01_task-rest_bold.nii.gz',
    ... ])
    ['sub-01_task-me_echo-1_bold.nii.gz', 'sub-01_task-rest_bold.nii.gz']

    """
    first: dict[str, tuple[int, str]] = {}
    for bold_file in bold_files:
        run = drop_echo(bold_file)
        echo = int(parse_file_entities(str(bold_file)).get('echo') or 0)
        if run not in first or echo < first[run][0]:
            first[run] = (echo, bold_file)

    return [bold_file for _, bold_file in first.values()]


def run_echoes(bold_file: str | Path) -> list[str]:
    """List the raw files of every echo of ``bold_file``'s run.

    A single-echo run (with or without an ``echo`` entity) lists only ``bold_file``.

    Examples
    --------
    >>> run_echoes('/nonexistent/sub-01_task-rest_bold.nii.gz')
    ['/nonexistent/sub-01_task-rest_bold.nii.gz']

    """
    path = Path(bold_file)
    if parse_file_entities(str(path)).get('echo') is None:
        return [str(path)]

    pattern = re.sub(r'_echo-[a-zA-Z0-9]+(?=_)', '_echo-*', path.name)
    run = drop_echo(path)
    echoes = {str(sibling) for sibling in path.parent.glob(pattern) if drop_echo(sibling) == run}
    return sorted(echoes | {str(path)})


def echo_number(bold_file: str | Path) -> int:
    """Return the ``echo`` entity of a file as a number, to sort echoes by.

    Examples
    --------
    >>> sorted(['sub-01_echo-10_bold.nii.gz', 'sub-01_echo-2_bold.nii.gz'], key=echo_number)
    ['sub-01_echo-2_bold.nii.gz', 'sub-01_echo-10_bold.nii.gz']

    """
    match = re.search(r'(?:^|_)echo-([0-9]+)(?=_)', Path(bold_file).name)
    if match is None:
        raise ValueError(f'{bold_file} has no numeric echo entity.')

    return int(match.group(1))


def collect_runs(
    subject: str,
    *,
    fmriprep_dir: Path,
    processing_space: tuple[str, dict],
    filters: dict | None = None,
    echo_idx: int | None = None,
) -> list[str]:
    """List the preprocessed BOLD runs of a subject in the pipeline's processing space.

    This is how runs are found in derivatives-only mode.

    Parameters
    ----------
    subject
        Subject label, without ``sub-``.
    fmriprep_dir
        The fMRIPrep derivatives dataset.
    processing_space
        The space the pipeline runs in, as a ``(space, spec)`` pair, e.g.,
        ``('MNI152NLin6Asym', {'res': '2'})``.
    filters
        BIDS filters; only run-identifying entities are applied.
    echo_idx
        List the series fMRIPrep wrote of this echo, instead of those without an
        ``echo`` entity: from fMRIPrep's ``--echo-idx``, or in the BOLD reference, its
        ``--me-output-echos``.
    """
    entities = {key: value for key, value in (filters or {}).items() if key in RUN_ENTITIES}
    entities['subject'] = subject
    found = collect_derivatives(
        Path(fmriprep_dir),
        spec=_for_echo({'runs': _pipeline_spec()['runs']}, echo_idx),
        entities=entities,
        params=_space_params(*canonical_reference(*processing_space)),
    )
    return found['runs'].get('bold', [])


def collect_run(
    bold_file: str | Path,
    *,
    fmriprep_dirs: Sequence[Path],
    processing_space: tuple[str, dict],
    required_references: Iterable[tuple[str, dict]] = (),
    references: Iterable[tuple[str, dict]] = (),
    cifti_density: str | None = None,
    filters: dict | None = None,
    anat_extra: bool = False,
    echo_idx: int | None = None,
) -> RunInputs:
    """Collect the fMRIPrep derivatives of one BOLD run.

    Parameters
    ----------
    bold_file
        A file identifying the run: raw BOLD, or a preprocessed BOLD series.
    fmriprep_dirs
        fMRIPrep derivatives datasets, searched in order. Each item of
        :class:`RunInputs` may come from any of them, but finding different
        files for the same item in two datasets is an error. Sidecars of
        preprocessed BOLD series are combined from all of them.
    processing_space
        The space the pipeline runs in, as a ``(space, spec)`` pair, e.g.,
        ``('MNI152NLin6Asym', {'res': '2'})``. Always collected.
    required_references
        Other references the pipeline always needs, as ``(space, spec)`` pairs.
        Always collected.
    references
        Output references as ``(space, spec)`` pairs. When any is a surface space
        (``fsnative``, or a TemplateFlow template with a sphere and a ``den``),
        fMRIPrep's cortical surfaces and spheres are collected too, as is its series in
        the anatomical reference (``anat``), which generated surfaces are sampled from,
        and its surface settings are read from its configurations
        (``fmriprep_settings``).
    cifti_density
        Grayordinate density (``91k`` or ``170k``) of the CIFTI dense time series to
        collect; ``None`` collects none. With a density, what a CIFTI file is made from
        (:data:`CIFTI_SOURCES`) is collected as well, as references.
    filters
        BIDS filters; only run-identifying entities are applied.
    anat_extra
        Also collect FreeSurfer's segmentation (``aseg``) into ``anat``, when
        fMRIPrep ran FreeSurfer.
    echo_idx
        Collect the run's inputs to process this echo on its own (``--echo-idx``), as a
        single-echo run; ``bold_file`` is then the echo's file. Only the echo's own
        preprocessed series are collected, never the combined ones. The run's other
        derivatives are those fMRIPrep wrote for the echo (with its ``--echo-idx``), or
        else for the whole run, whose echoes share their transforms and masks.

    Raises
    ------
    ValueError
        If a query matches more than one file, more than one fieldmap applies
        to the run, more than one coregistration chain is present, two
        datasets provide different files for the same item, a surface file
        is found for only one hemisphere, two transforms link the same two spaces
        in the same direction, or fMRIPrep's configurations disagree on a surface
        setting.
    """
    entities = run_entities(bold_file, filters)
    references = _unique_references([processing_space, *required_references, *references])
    if cifti_density in CIFTI_SOURCES:
        # What a CIFTI dense time series is made from, when fMRIPrep wrote none
        references = _unique_references([*references, *CIFTI_SOURCES[cifti_density]])

    with_surfaces = any(_is_surface(space, spec) for space, spec in references)
    if with_surfaces:
        # Generated surfaces are sampled from the series in the anatomical reference
        references = _unique_references([*references, ('anat', {})])

    # An echo processed on its own is a single-echo run
    raw_echoes = run_echoes(bold_file) if echo_idx is None else []
    merged: dict = {}
    for fmriprep_dir in fmriprep_dirs:
        found = _collect_one(
            Path(fmriprep_dir),
            entities,
            references,
            cifti_density,
            anat_extra=anat_extra,
            with_surfaces=with_surfaces,
            multi_echo=len(raw_echoes) > 1,
            echo_idx=echo_idx,
        )
        merged = _merge(merged, found, fmriprep_dir)

    if 'fmap_id' not in merged:
        merged.update(
            _collect_dynamic_fieldmap(
                merged.get('boldrefs', {}).get('run'),
                fmriprep_dirs,
                entities,
            )
        )

    if with_surfaces or cifti_density:
        merged['fmriprep_settings'] = _fmriprep_settings(fmriprep_dirs, entities)

    if len(raw_echoes) > 1:
        merged['raw_echoes'] = tuple(sorted(raw_echoes, key=echo_number))

    return RunInputs(bold_file=str(bold_file), entities=entities, **merged)


def _collect_dynamic_fieldmap(
    boldref: str | None,
    fmriprep_dirs: Sequence[Path],
    entities: dict,
) -> dict:
    """Collect the dynamic fieldmap (MEDIC) fMRIPrep corrected a run with, if any.

    fMRIPrep writes no run-to-fieldmap transform for a dynamic fieldmap, but cites the
    fieldmap itself among the ``Sources`` of the run's BOLD reference. The fieldmap may
    be in another dataset than the reference. When it is in none, ``fieldmap`` is left
    out, so that planning reports it as missing instead of skipping the correction.
    """
    if boldref is None:
        return {}

    sidecar = Path(boldref.removesuffix('.gz').removesuffix('.nii') + '.json')
    sources = json.loads(sidecar.read_text()).get('Sources', []) if sidecar.exists() else []
    if isinstance(sources, str):
        sources = [sources]

    cited = {
        match['fmapid']: source.rpartition('/')[-1]
        for source in sources
        if (match := _DYNAMIC_FIELDMAP.search(source))
    }
    if not cited:
        return {}

    if len(cited) > 1:
        raise ValueError(f'{boldref} cites more than one fieldmap: {sorted(cited)}')

    [(fmap_id, name)] = cited.items()
    out = {'fmap_id': fmap_id, 'dynamic_fmap': True}
    session = entities.get('session')
    fmap_entities = {
        'subject': entities['subject'],
        'session': [session, None] if session else None,
    }
    for fmriprep_dir in fmriprep_dirs:
        fmaps = collect_fieldmaps(Path(fmriprep_dir), entities=fmap_entities)['fieldmaps']
        found = fmaps.get(fmap_id, {})
        if Path(found.get('fieldmap', '')).name == name:
            out = _merge(out, {'fieldmap': found}, fmriprep_dir)

    return out


def _fmriprep_settings(fmriprep_dirs: Sequence[Path], entities: dict) -> dict:
    """Read :data:`FMRIPREP_SETTINGS` from the fMRIPrep configurations of a run.

    Raises if the configurations disagree on a setting (see
    :func:`~fmripost.utils.planning.agreed_setting`).
    """
    # Imported here: fmriprep_records imports planning, which imports this module
    from fmripost.utils.fmriprep_records import find_fmriprep_configs
    from fmripost.utils.planning import agreed_setting

    configs = find_fmriprep_configs(fmriprep_dirs, entities)
    return {key: agreed_setting(configs, 'workflow', key) for key in FMRIPREP_SETTINGS}


def _unique_references(references: Iterable[tuple[str, dict]]) -> list[tuple[str, dict]]:
    out: dict[str, tuple[str, dict]] = {}
    for space, spec in references:
        space, spec = canonical_reference(space, spec)
        out.setdefault(reference_key(space, spec), (space, spec))
    return list(out.values())


def _for_echo(spec: dict, echo_idx: int | None) -> dict:
    """Restrict the queries of a run-level spec to one echo, or return it as it is.

    fMRIPrep names the outputs of an echo it processed on its own (``--echo-idx``) with
    the ``echo`` entity, and those of a whole run without it. Every query looks for the
    echo's files first, then for the run's, except the queries of BOLD series
    (``bold``): the run's series combine the echoes.

    Examples
    --------
    >>> spec = _for_echo({'space': _pipeline_spec()['space']}, 2)
    >>> [entities['echo'] for entities in spec['space'].queries['bold'].entities]
    [2]
    >>> [entities['echo'] for entities in spec['space'].queries['mask'].entities]
    [2, None]

    """
    if echo_idx is None:
        return spec

    restricted = {}
    for name, group in spec.items():
        queries = {}
        for key, query in group.queries.items():
            echoes = (echo_idx,) if key == 'bold' else (echo_idx, None)
            entities = [{**alt, 'echo': echo} for echo in echoes for alt in query.entities]
            queries[key] = msgspec.structs.replace(query, entities=entities)

        restricted[name] = msgspec.structs.replace(group, queries=queries)

    return restricted


def _collect_one(
    fmriprep_dir: Path,
    entities: dict,
    references: list,
    cifti_density: str | None = None,
    *,
    anat_extra: bool = False,
    with_surfaces: bool = False,
    multi_echo: bool = False,
    echo_idx: int | None = None,
) -> dict:
    """Collect every item of :class:`RunInputs` from one dataset, omitting missing ones."""
    from bids.layout import Query

    out: dict = {}
    subject = entities['subject']
    session = entities.get('session')

    # Fieldmaps, at session or subject level
    fmap_entities = {'subject': subject, 'session': [session, None] if session else None}
    fmaps = collect_fieldmaps(fmriprep_dir, entities=fmap_entities)['fieldmaps']

    # Run-level derivatives from nipost's func spec
    func = collect_derivatives(
        fmriprep_dir,
        spec=_for_echo(_nipost_spec('func'), echo_idx),
        entities=entities,
        params={'fmapid': list(fmaps)},
    )
    transforms = func['transforms']
    if 'hmc' in transforms:
        out['hmc'] = transforms['hmc']

    if func['boldrefs']:
        out['boldrefs'] = func['boldrefs']

    chains = [
        tuple(transforms[key] for key in chain)
        for chain in COREG_CHAINS
        if all(key in transforms for key in chain)
    ]
    if len(chains) > 1:
        raise ValueError(
            f'More than one coregistration chain found for {entities} in {fmriprep_dir}: {chains}'
        )
    if chains:
        out['coreg_chain'] = chains[0]

    applied = {
        fmap_id: found['run2fmap']
        for fmap_id, found in func['fmap_transforms'].items()
        if 'run2fmap' in found
    }
    if len(applied) > 1:
        raise ValueError(
            f'More than one fieldmap applies to {entities} in {fmriprep_dir}: {sorted(applied)}'
        )
    if applied:
        [(fmap_id, run2fmap)] = applied.items()
        out['fmap_id'] = fmap_id
        out['run2fmap'] = run2fmap
        out['fieldmap'] = fmaps[fmap_id]

    # Run-level derivatives beyond nipost's func spec
    pipeline = _pipeline_spec()
    extra = collect_derivatives(
        fmriprep_dir,
        spec=_for_echo({'func': pipeline['func']}, echo_idx),
        entities=entities,
    )['func']
    if 'confounds' in extra:
        out['confounds'] = extra['confounds']

    if 'bold_mask' in extra:
        out['bold_mask'] = extra['bold_mask']

    if 'goodvoxels_mask' in extra:
        out['goodvoxels_mask'] = extra['goodvoxels_mask']

    if 'preproc_sidecars' in extra:
        out['preproc_sidecars'] = tuple(extra['preproc_sidecars'])

    # What the echoes are combined with, unless one is processed on its own
    if echo_idx is None:
        for key in ('echo_weights', 't2star'):
            if key in extra:
                out[key] = extra[key]

        echoes = collect_derivatives(
            fmriprep_dir,
            spec={'echoes': pipeline['echoes']},
            entities=entities,
            params={'echo': Query.ANY},
        )['echoes'].get('bold', [])
        if echoes:
            out['echoes'] = tuple(sorted(echoes, key=echo_number))

        # A multi-echo run whose spaces are generated may be combined in the BOLD
        # reference, where fMRIPrep's combined series is the average already
        if multi_echo or echoes or 't2star' in extra:
            references = _unique_references([*references, ('func', {})])

    # Preprocessed BOLD per output reference
    preproc = {}
    for space, spec in references:
        if _is_surface(space, spec):
            bold = _collect_surface_bold(fmriprep_dir, entities, space, spec, echo_idx)
            if bold:
                preproc[reference_key(space, spec)] = {'bold': bold}

            continue

        found = collect_derivatives(
            fmriprep_dir,
            spec=_for_echo({'space': pipeline['space']}, echo_idx),
            entities=entities,
            params=_space_params(space, spec),
        )['space']
        if found:
            preproc[reference_key(space, spec)] = found

    if preproc:
        out['preproc'] = preproc

    if cifti_density:
        found = collect_derivatives(
            fmriprep_dir,
            spec=_for_echo({'cifti': pipeline['cifti']}, echo_idx),
            entities=entities,
        )['cifti']
        cifti = _select_density(found.get('bold', []), cifti_density)
        if cifti:
            out['cifti'] = cifti

    # Anatomical derivatives
    templates = sorted(
        {
            template_key(space, spec)
            for space, spec in references
            if _is_template(space, spec) and not _is_surface(space, spec)
        }
    )
    out.update(
        _collect_anat(
            fmriprep_dir,
            subject,
            session,
            templates,
            anat_extra=anat_extra,
            with_surfaces=with_surfaces,
        )
    )
    return out


def _collect_surface_bold(
    fmriprep_dir: Path,
    entities: dict,
    space: str,
    spec: dict,
    echo_idx: int | None = None,
) -> dict | None:
    """Collect fMRIPrep's preprocessed BOLD on one surface space, as an L/R pair.

    Every spelling fMRIPrep may use for the space is tried (see
    :func:`_surface_spellings`); finding it under two spellings is an error.
    """
    cohort = spec.get('cohort')
    found = {}
    for label, density in _surface_spellings(space, spec):
        files = collect_derivatives(
            fmriprep_dir,
            spec=_for_echo({'surface_space': _pipeline_spec()['surface_space']}, echo_idx),
            entities=entities,
            params={'space': label, 'cohort': None if cohort is None else int(cohort)},
        )['surface_space'].get('bold', [])
        files = [path for path in files if _file_density(path) == density]
        pairs = _by_hemisphere(files, lambda _: 'bold', f'BOLD on {label}')
        if pairs:
            found[label if density is None else f'{label}:den-{density}'] = pairs['bold']

    if len(found) > 1:
        raise ValueError(
            f'fMRIPrep wrote BOLD on {reference_key(space, spec)} under more than one name '
            f'in {fmriprep_dir}: {", ".join(found)}'
        )

    return next(iter(found.values()), None)


def _surface_spellings(space: str, spec: dict) -> list[tuple[str, str | None]]:
    """List the ``(space, den)`` labels fMRIPrep may give a surface space's files.

    fMRIPrep names fsaverage outputs by their FreeSurfer names, without a density.
    ``den`` is ``None`` when the file name has none.

    Examples
    --------
    >>> _surface_spellings('fsaverage', {'den': '10k'})
    [('fsaverage5', None), ('fsaverage', '10k')]
    >>> _surface_spellings('fsaverage', {'den': '164k'})
    [('fsaverage', None), ('fsaverage', '164k')]
    >>> _surface_spellings('fsLR', {'den': '32k'})
    [('fsLR', '32k')]
    >>> _surface_spellings('fsnative', {})
    [('fsnative', None)]

    """
    density = spec.get('den')
    spellings = [(space, None if density is None else str(density))]
    legacy = fsaverage_name(space, spec)
    if legacy:
        spellings.insert(0, (legacy, None))

    return spellings


def fsaverage_name(space: str, spec: dict) -> str | None:
    """Return the FreeSurfer name of an fsaverage space, which fMRIPrep's files use.

    ``None`` for other spaces, and for densities niworkflows has no FreeSurfer name for,
    such as TemplateFlow's ``3k`` (niworkflows calls fsaverage4 ``2562``).

    Examples
    --------
    >>> fsaverage_name('fsaverage', {'den': '10k'})
    'fsaverage5'
    >>> fsaverage_name('fsaverage', {'den': '164k'})
    'fsaverage'
    >>> fsaverage_name('fsaverage', {'den': '3k'}) is None
    True
    >>> fsaverage_name('fsLR', {'den': '32k'}) is None
    True

    """
    from niworkflows.utils.spaces import FSAVERAGE_LEGACY

    if space != 'fsaverage':
        return None

    return FSAVERAGE_LEGACY.get(str(spec.get('den')))


def _file_density(path: str) -> str | None:
    """Return the ``den`` entity of a file name, which nipreps.json can't parse.

    Examples
    --------
    >>> _file_density('sub-01_hemi-L_space-fsLR_den-32k_bold.func.gii')
    '32k'
    >>> _file_density('sub-01_hemi-L_space-fsaverage5_bold.func.gii') is None
    True

    """
    match = _DENSITY.search(f'_{Path(path).name.split(".")[0]}_')
    return match.group(1) if match else None


def _by_hemisphere(
    files: Iterable[str],
    key: Callable[[dict], str],
    what: str,
) -> dict[str, dict[str, str]]:
    """Group surface files into ``{'L': path, 'R': path}`` pairs.

    ``key`` maps a file's entities (with ``den``) to the pair it belongs to. A pair
    missing a hemisphere, or with two files for one hemisphere, is an error.

    Examples
    --------
    >>> pairs = _by_hemisphere(
    ...     ['/d/sub-01_hemi-R_white.surf.gii', '/d/sub-01_hemi-L_white.surf.gii'],
    ...     lambda entities: entities['suffix'],
    ...     'surface',
    ... )
    >>> pairs['white']
    {'L': '/d/sub-01_hemi-L_white.surf.gii', 'R': '/d/sub-01_hemi-R_white.surf.gii'}

    """
    pairs: dict[str, dict[str, str]] = {}
    for path in sorted(files):
        entities = parse_file_entities(str(path))
        entities['den'] = _file_density(path)
        name = key(entities)
        pair = pairs.setdefault(name, {})
        hemi = entities.get('hemi')
        if hemi in pair:
            raise ValueError(
                f'More than one {what} ({name}) for hemi-{hemi}: {pair[hemi]}, {path}'
            )

        pair[hemi] = str(path)

    for name, pair in pairs.items():
        if sorted(pair) != sorted(HEMISPHERES):
            found = ', '.join(pair.values())
            raise ValueError(f'The {what} ({name}) is missing a hemisphere; found only {found}')

        pairs[name] = {hemi: pair[hemi] for hemi in HEMISPHERES}

    return pairs


def _surface_files(found: dict) -> dict:
    """Arrange the files of the ``surfaces`` query group into ``RunInputs.surfaces``."""
    out = dict(_by_hemisphere(found.get('native', []), lambda e: e['suffix'], 'surface'))
    out.update(_by_hemisphere(found.get('cortex_mask', []), lambda _: 'cortex_mask', 'mask'))

    def sphere_key(entities):
        return reference_key(entities['space'], _spec_of(entities, 'cohort', 'desc'))

    spheres = _by_hemisphere(found.get('spheres', []), sphere_key, 'registration sphere')
    if spheres:
        out['spheres'] = spheres

    by_template: dict[str, list[str]] = {}
    for path in found.get('resampled', []):
        entities = parse_file_entities(str(path))
        if entities.get('space'):
            entities['den'] = _file_density(path)
            template = reference_key(entities['space'], _spec_of(entities, 'cohort', 'den'))
            by_template.setdefault(template, []).append(path)

    resampled = {
        template: _by_hemisphere(paths, lambda e: e['suffix'], f'{template} surface')
        for template, paths in sorted(by_template.items())
    }
    if resampled:
        out['resampled_surfaces'] = resampled

    return out


def _spec_of(entities: dict, *names: str) -> dict:
    """Return the named entities that are set, as strings, for :func:`reference_key`."""
    return {name: str(entities[name]) for name in names if entities.get(name) is not None}


def _select_density(files: Iterable[str], density: str) -> str | None:
    """Select the CIFTI file of one grayordinate density by its ``den`` entity.

    Examples
    --------
    >>> files = [
    ...     '/d/sub-01_task-rest_space-fsLR_den-91k_bold.dtseries.nii',
    ...     '/d/sub-01_task-rest_space-fsLR_den-170k_bold.dtseries.nii',
    ... ]
    >>> _select_density(files, '170k')
    '/d/sub-01_task-rest_space-fsLR_den-170k_bold.dtseries.nii'
    >>> _select_density(files[:1], '170k') is None
    True

    """
    matches = [
        path for path in files if f'_den-{density}_' in f'_{Path(path).name.split(".")[0]}_'
    ]
    if len(matches) > 1:
        raise ValueError(f'More than one CIFTI file with density {density}: {matches}')

    return matches[0] if matches else None


def _space_params(space: str, spec: dict) -> dict:
    """Bind the placeholders of the ``space`` group for one reference.

    Examples
    --------
    >>> _space_params('MNI152NLin6Asym', {'res': '2'})
    {'space': 'MNI152NLin6Asym', 'res': '2', 'res_alt': '02', 'cohort': None}
    >>> _space_params('MNIPediatricAsym', {'res': '02', 'cohort': '1'})
    {'space': 'MNIPediatricAsym', 'res': '02', 'res_alt': '2', 'cohort': 1}
    >>> _space_params('func', {})
    {'space': None, 'res': None, 'res_alt': None, 'cohort': None}

    fMRIPrep writes native-resolution outputs without ``res``, and ``anat`` as ``T1w``:

    >>> _space_params('MNI152NLin2009cAsym', {'res': 'native'})
    {'space': 'MNI152NLin2009cAsym', 'res': None, 'res_alt': None, 'cohort': None}
    >>> _space_params('anat', {})
    {'space': 'T1w', 'res': None, 'res_alt': None, 'cohort': None}

    """
    if space == 'anat':
        space = 'T1w'

    res = spec.get('res')
    if res == 'native':
        res = None

    res_alt = None
    if res is not None:
        res = str(res)
        if res.startswith('0'):
            res_alt = res.lstrip('0') or '0'
        else:
            res_alt = res.zfill(2)

    cohort = spec.get('cohort')
    return {
        'space': None if space in _NO_SPACE_ENTITY else space,
        'res': res,
        'res_alt': res_alt,
        'cohort': None if cohort is None else int(cohort),
    }


def _is_template(space: str, spec: dict) -> bool:
    """Return whether a reference is a TemplateFlow template.

    The spec is passed because templates with cohorts only validate with their cohort.

    Examples
    --------
    >>> _is_template('MNI152NLin6Asym', {'res': '2'})
    True
    >>> _is_template('MNIPediatricAsym', {'res': '2', 'cohort': '1'})
    True
    >>> _is_template('T1w', {})
    False

    """
    from niworkflows.utils.spaces import Reference

    return Reference(space, dict(spec)).standard


def _is_surface(space: str, spec: dict) -> bool:
    """Return whether a reference is a surface space (niworkflows' 2D references).

    Examples
    --------
    >>> _is_surface('fsnative', {})
    True
    >>> _is_surface('fsLR', {'den': '32k'})
    True
    >>> _is_surface('MNI152NLin6Asym', {'res': '2'})
    False
    >>> _is_surface('func', {})
    False

    """
    from niworkflows.utils.spaces import Reference

    return Reference(space, dict(spec)).dim == 2


def _collect_anat(
    fmriprep_dir: Path,
    subject: str,
    session,
    templates: list[str],
    *,
    anat_extra: bool = False,
    with_surfaces: bool = False,
) -> dict:
    """Collect anatomical derivatives for a run.

    Anatomical derivatives are searched in the run's session and at subject level.
    If neither has any, they are taken from another session, provided exactly one
    other session has them.
    """
    if session is None:
        return _query_anat(
            fmriprep_dir,
            {'subject': subject, 'session': None},
            templates,
            anat_extra=anat_extra,
            with_surfaces=with_surfaces,
        )

    found = _query_anat(
        fmriprep_dir,
        {'subject': subject, 'session': [session, None]},
        templates,
        anat_extra=anat_extra,
        with_surfaces=with_surfaces,
    )
    if found:
        return found

    candidates = {}
    for other in _sessions(fmriprep_dir, subject):
        if other == session:
            continue

        if other_found := _query_anat(
            fmriprep_dir,
            {'subject': subject, 'session': other},
            templates,
            anat_extra=anat_extra,
            with_surfaces=with_surfaces,
        ):
            candidates[other] = other_found

    if len(candidates) > 1:
        raise ValueError(
            f'Multiple anatomical derivatives found for sub-{subject} ses-{session} '
            f'in {fmriprep_dir}: sessions {sorted(candidates)} have them, and neither '
            'the session of the run nor the subject level has any.'
        )
    return next(iter(candidates.values()), {})


def _query_anat(
    fmriprep_dir: Path,
    entities: dict,
    templates: list[str],
    *,
    anat_extra: bool = False,
    with_surfaces: bool = False,
) -> dict:
    spec = {
        'images': _nipost_spec('anat')['images'],
        'all_transforms': _nipost_spec('anat')['all_transforms'],
    }
    if anat_extra:
        spec['anat_extra'] = _pipeline_spec()['anat_extra']

    if with_surfaces:
        spec['surfaces'] = _pipeline_spec()['surfaces']

    anat = collect_derivatives(fmriprep_dir, spec=spec, entities=entities)
    out = {}
    images = {**anat['images'], **anat.get('anat_extra', {})}
    if images:
        out['anat'] = images

    xfms = _drop_ambiguous(
        _by_name(anat['all_transforms'].get('image', [])),
        templates,
        fmriprep_dir,
    )
    if xfms:
        out['anat_xfms'] = xfms

    links = _transform_links(xfms, fmriprep_dir)
    for key, forward in (('anat2std', True), ('std2anat', False)):
        if found := _template_transforms(links, templates, fmriprep_dir, forward=forward):
            out[key] = found

    surfaces = _surface_files(anat.get('surfaces', {}))
    if surfaces:
        out['surfaces'] = surfaces

    return out


def _by_name(paths: Iterable[str]) -> tuple[str, ...]:
    """Sort files by name, then by path."""
    return tuple(sorted(paths, key=lambda path: (Path(path).name, path)))


def _transform_spaces(path: str) -> tuple[str | None, str | None]:
    """Return the ``from`` and ``to`` entities of a transform file name.

    Examples
    --------
    >>> _transform_spaces('/d/sub-01_from-T1w_to-MNIInfant+2_mode-image_xfm.h5')
    ('T1w', 'MNIInfant+2')
    >>> _transform_spaces('/d/sub-01_desc-preproc_T1w.nii.gz')
    (None, None)

    """
    name = Path(path).name
    frm, to = _FROM.search(name), _TO.search(name)
    return (frm.group(1) if frm else None), (to.group(1) if to else None)


def _drop_ambiguous(
    xfms: tuple[str, ...],
    templates: Iterable[str],
    fmriprep_dir: Path,
) -> tuple[str, ...]:
    """Leave out transforms that share their ``(from, to)`` link with another file.

    fMRIPrep writes some links twice, e.g. ``from-orig_to-T1w`` and
    ``rec-norm_from-orig_to-T1w`` (FreeSurfer's ``orig`` and ``norm`` volumes), and no
    chain search can tell them apart. They are left out, unless one end of the link is
    a requested template, where two files are an error (e.g., session- and
    subject-level transforms).

    Examples
    --------
    >>> _drop_ambiguous(
    ...     (
    ...         'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5',
    ...         'sub-01_from-orig_to-T1w_mode-image_xfm.txt',
    ...         'sub-01_rec-norm_from-orig_to-T1w_mode-image_xfm.txt',
    ...     ),
    ...     ['MNI152NLin6Asym'],
    ...     'fmriprep',
    ... )
    ('sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5',)

    """
    by_link: dict[tuple[str, str], list[str]] = {}
    for path in xfms:
        by_link.setdefault(_transform_spaces(path), []).append(path)

    dropped = set()
    for (frm, to), paths in by_link.items():
        if frm is None or to is None or len(paths) < 2:
            continue

        if {frm, to} & set(templates):
            raise ValueError(
                f'More than one transform from {frm} to {to} in {fmriprep_dir}: {", ".join(paths)}'
            )

        LOGGER.info(
            f'Leaving out the transforms from {frm} to {to} in {fmriprep_dir}, '
            f'which more than one file gives: {", ".join(paths)}'
        )
        dropped.update(paths)

    return tuple(path for path in xfms if path not in dropped)


def _transform_links(xfms: Iterable[str], where: Path | str) -> dict[tuple[str, str], str]:
    """Key transform files by their ``(from, to)`` spaces.

    Two files for the same link (e.g., session- and subject-level, or ``.h5`` and
    ``.txt``) are an error, as they are for :func:`nipost.find_transform_chain`.
    Files whose names have no ``from`` or ``to`` are skipped.
    """
    links: dict[tuple[str, str], str] = {}
    for path in xfms:
        frm, to = _transform_spaces(path)
        if frm is None or to is None:
            continue

        if (frm, to) in links and links[frm, to] != path:
            raise ValueError(
                f'More than one transform from {frm} to {to} in {where}: {links[frm, to]}, {path}'
            )
        links[frm, to] = path
    return links


def _template_transforms(
    links: dict[tuple[str, str], str],
    templates: Iterable[str],
    fmriprep_dir: Path,
    *,
    forward: bool,
) -> dict[str, str]:
    """Select the direct transforms between the anatomical reference and each template."""
    found = {}
    for template in templates:
        ends = [(label, template) if forward else (template, label) for label in ANAT_LABELS]
        matches = [links[end] for end in ends if end in links]
        if len(matches) > 1:
            raise ValueError(
                f'More than one transform between the anatomical reference and {template} '
                f'in {fmriprep_dir}: {matches}'
            )

        if matches:
            found[template] = matches[0]

    return found


def _sessions(fmriprep_dir: Path, subject: str) -> list[str]:
    subject_dir = fmriprep_dir / f'sub-{subject}'
    return sorted(path.name[len('ses-') :] for path in subject_dir.glob('ses-*') if path.is_dir())


def _merge(merged: dict, found: dict, fmriprep_dir: Path) -> dict:
    """Merge the items found in one dataset into those found in earlier ones.

    Single files (e.g., ``hmc``, ``confounds``) must be the same file in every dataset
    that has them, since nothing says which of two would be right. Items keyed by
    output reference, template, or role are merged per key, under the same rule.
    In ``surfaces``, the spheres and resampled surfaces are merged per space too.
    ``preproc_sidecars`` are combined, in dataset order: each dataset holds the
    sidecars of the spaces it resampled to, and
    :func:`~fmripost.utils.planning.resolve_stc` requires them all to agree.
    """
    out = dict(merged)
    for key, value in found.items():
        if key not in out:
            out[key] = value
            continue

        if key == 'preproc_sidecars':
            out[key] = tuple(dict.fromkeys([*out[key], *value]))
            continue

        if key == 'anat_xfms':
            # Combined, but two datasets' files for the same link conflict
            combined = _transform_links(out[key], 'earlier datasets')
            for link, path in _transform_links(value, fmriprep_dir).items():
                if link in combined and combined[link] != path:
                    raise ValueError(
                        f'Conflicting derivatives for {key}: {combined[link]} and {path} '
                        f'(from {fmriprep_dir})'
                    )
            out[key] = _by_name({*out[key], *value})
            continue

        if key == 'surfaces':
            out[key] = _merge_keyed(
                out[key],
                value,
                key,
                fmriprep_dir,
                nested=('spheres', 'resampled_surfaces'),
            )
            continue

        if isinstance(value, dict) and key in (
            'preproc',
            'anat2std',
            'std2anat',
            'anat',
            'boldrefs',
        ):
            out[key] = _merge_keyed(out[key], value, key, fmriprep_dir)
            continue

        if out[key] != value:
            raise ValueError(
                f'Conflicting derivatives for {key}: {out[key]} and {value} (from {fmriprep_dir})'
            )
    return out


def _merge_keyed(
    merged: dict,
    found: dict,
    key: str,
    fmriprep_dir: Path,
    nested: Sequence[str] = (),
) -> dict:
    """Merge one keyed item; the subkeys in ``nested`` are merged one level deeper."""
    combined = dict(merged)
    for subkey, subvalue in found.items():
        if subkey in nested and subkey in combined:
            combined[subkey] = _merge_keyed(
                combined[subkey],
                subvalue,
                f'{key}[{subkey!r}]',
                fmriprep_dir,
            )
            continue

        if subkey in combined and combined[subkey] != subvalue:
            raise ValueError(
                f'Conflicting derivatives for {key}[{subkey!r}]: '
                f'{combined[subkey]} and {subvalue} (from {fmriprep_dir})'
            )
        combined[subkey] = subvalue
    return combined
