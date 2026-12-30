"""Decide, per run, how to obtain each output space and how fMRIPrep processed the run.

Every function here takes already-collected derivatives and parsed metadata. Finding
and loading the inputs is the caller's job. The only I/O is in :func:`plan_run` and
:func:`find_anat_chain`, which fetch the TemplateFlow transforms a chain passes through.

.. autofunction:: plan_run
.. autofunction:: find_anat_chain
.. autofunction:: anat_aliases
.. autofunction:: get_output_spaces
.. autofunction:: select_fmriprep_configs
.. autofunction:: newest_fmriprep_configs
.. autofunction:: resolve_stc
.. autofunction:: resolve_dummy_scans
.. autofunction:: resolve_jacobian
.. autofunction:: fieldmap_method
.. autofunction:: agreed_setting
.. autofunction:: missing_for_motion
.. autofunction:: is_native_resolution
.. autofunction:: output_entities
.. autoclass:: RunPlan
.. autoclass:: SpacePlan

"""

from __future__ import annotations

import dataclasses
import functools
import logging
import math
import re
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Literal

from fmripost.utils.collect import (
    CIFTI_SOURCES,
    RUN_ENTITIES,
    RunInputs,
    canonical_reference,
    fsaverage_name,
    reference_key,
    template_key,
)

LOGGER = logging.getLogger('nipype.workflow')

#: Overrides for decisions normally read from fMRIPrep's records
Override = Literal['auto', 'on', 'off']


def override_from(name: str, *, force=None, ignore=None) -> Override:
    """Turn ``--force``/``--ignore`` selections into an override of ``name``.

    Examples
    --------
    >>> override_from('slicetiming', force=['resample', 'slicetiming'])
    'on'
    >>> override_from('fmap-jacobian', ignore=['fmap-jacobian'])
    'off'
    >>> override_from('slicetiming', force=['fmap-jacobian'], ignore=None)
    'auto'

    """
    forced = name in (force or ())
    ignored = name in (ignore or ())
    if forced and ignored:
        raise ValueError(f'Cannot both force and ignore {name!r}.')

    if forced:
        return 'on'

    return 'off' if ignored else 'auto'


#: Nonstandard spaces whose target grid is the anatomical reference
ANAT_SPACES = ('T1w', 'anat')
#: Nonstandard spaces whose target grid is the run's coregistration BOLD reference
FUNC_SPACES = ('func', 'run', 'bold', 'boldref')
#: Nonstandard surface spaces: the subject's own cortical surfaces
SURFACE_SPACES = ('fsnative',)

#: Kinds of output space; each decides the transform chain and target. ``'cifti'`` is
#: a CIFTI dense time series, made from other plans (see :func:`plan_run`).
SpaceKind = Literal['template', 'anat', 'func', 'surface', 'cifti']

#: For each grayordinate density, the HCP atlas resolution (TemplateFlow's
#: ``resolution``) and fsLR density of the files ``GenerateCifti`` fetches
_CIFTI_FILES = {'91k': ('02', '32k'), '170k': ('06', '59k')}

_NSS_COLUMN = re.compile(r'non_steady_state_outlier\d+')
_DENSITY = re.compile(r'_den-([a-zA-Z0-9]+)_')


@dataclasses.dataclass(frozen=True)
class SpacePlan:
    """How to obtain the BOLD series and brain mask of one run in one output space."""

    #: Space name, e.g. ``MNI152NLin6Asym`` or ``T1w``
    space: str
    #: Space specification, e.g. ``{'res': '2'}``
    spec: dict
    #: ``'collect'`` fMRIPrep's outputs, or ``'generate'`` them from the raw BOLD
    action: Literal['collect', 'generate']
    #: ``'template'``, ``'anat'``, ``'func'``, ``'surface'`` or ``'cifti'``; decides
    #: the transform chain and target (see :func:`space_kind`)
    kind: SpaceKind
    #: Planned only because the pipeline needs it (see :mod:`~.processing`);
    #: not written as an output
    internal: bool = False
    #: Collected preprocessed BOLD (``action == 'collect'``). For a surface space, a
    #: ``{'L': path, 'R': path}`` pair; for CIFTI, the dense time series.
    bold: str | dict | None = None
    #: Collected brain mask (``action == 'collect'``)
    mask: str | None = None
    #: The single anatomical-to-template transform, when the chain is one forward file.
    #: Kept for plans built before :attr:`anat2target`; read :attr:`anat_chain` instead.
    anat2std: str | None = None
    #: Transforms from the space the coregistration ends in to the target, in nipost
    #: order (``action == 'generate'``; template and anatomical spaces). Empty when the
    #: coregistration already ends in the target.
    anat2target: tuple[str, ...] = ()
    #: Whether each transform in :attr:`anat2target` is inverted
    anat2target_inverse: tuple[bool, ...] = ()
    #: How a generated volume series is made:
    #:
    #: - ``'single'``: the raw series, resampled in one step;
    #: - ``'echoes'`` (multi-echo): each raw echo, resampled to the BOLD reference in one
    #:   step and combined there with fMRIPrep's echo-combination weights; the combined
    #:   series is then resampled to the target, as fMRIPrep does. The data of a space
    #:   other than the BOLD reference are interpolated twice;
    #: - ``'boldref'`` (multi-echo, without raw echoes): the combined series in the BOLD
    #:   reference (:attr:`boldref_bold`, or fMRIPrep's echoes combined there with the
    #:   weights), resampled to the target. The data are interpolated twice;
    #: - ``'input'``: a series or map in the BOLD reference that the caller provides,
    #:   such as a tool's denoised series or a derived map, resampled to the target
    #:   (``plan_run(from_boldref=True)``).
    source: Literal['single', 'echoes', 'boldref', 'input'] = 'single'
    #: fMRIPrep's combined series in the BOLD reference (``source='boldref'``), or
    #: ``None`` to combine fMRIPrep's echoes there
    boldref_bold: str | None = None
    #: Keys of the internal plans this plan is built from (surfaces, CIFTI)
    depends_on: tuple[str, ...] = ()
    #: TemplateFlow files resolved during planning (spheres, CIFTI atlases), by role.
    #: A generated template surface has ``sphere``, a ``{'L': path, 'R': path}`` pair.
    #: A generated CIFTI plan has ``dparc`` (fsLR's medial-wall labels, an L/R pair)
    #: and ``dseg`` (MNI152NLin6Asym's HCP subcortical atlas).
    template_files: dict = dataclasses.field(default_factory=dict)
    #: The subject's registration sphere a generated template surface is resampled
    #: with, as keyed in ``RunInputs.surfaces['spheres']`` (e.g., ``fsLR:desc-msmsulc``)
    subject_sphere: str | None = None
    #: fMRIPrep's midthickness surface on the template's vertices (a generated template
    #: surface), or ``None`` to make it with the same sphere pair
    resampled_midthickness: dict | None = None
    #: fMRIPrep's good-voxels mask, for a generated surface, unless there is none or
    #: ``--ignore goodvoxels`` was given
    goodvoxels_mask: str | None = None
    #: An image whose grid a generated volume is resampled to, instead of the
    #: template's: the HCP atlas, for the MNI152NLin6Asym series of a generated CIFTI
    target_image: str | None = None

    @property
    def key(self) -> str:
        """The reference key of the space (see :func:`~.collect.reference_key`)."""
        return reference_key(self.space, self.spec)

    @property
    def anat_chain(self) -> tuple[tuple[str, ...], tuple[bool, ...]]:
        """The transforms after the coregistration, and whether each is inverted.

        :attr:`anat2target`, or for a template plan that only has :attr:`anat2std`,
        that file.

        Examples
        --------
        >>> SpacePlan('MNI152NLin6Asym', {}, 'generate', 'template', anat2std='x.h5').anat_chain
        (('x.h5',), (False,))
        >>> SpacePlan('T1w', {}, 'generate', 'anat').anat_chain
        ((), ())

        """
        if self.anat2target:
            inverse = self.anat2target_inverse or (False,) * len(self.anat2target)
            return tuple(self.anat2target), tuple(inverse)

        if self.kind == 'template' and self.anat2std:
            return (self.anat2std,), (False,)

        return (), ()

    @property
    def entities(self) -> dict:
        """BIDS entities of the space's outputs (see :func:`output_entities`).

        A CIFTI dense time series is named by its grayordinate density:

        >>> SpacePlan('fsLR', {'den': '91k'}, 'collect', 'cifti').entities
        {'space': 'fsLR', 'den': '91k'}

        """
        if self.kind == 'cifti':
            return {'space': self.space, 'den': str(self.spec['den'])}

        return output_entities(self.space, self.spec)


def output_entities(space: str, spec: Mapping | None = None) -> dict:
    """Return the BIDS entities of an output space's files, named as fMRIPrep names them.

    Examples
    --------
    >>> output_entities('MNI152NLin6Asym', {'res': '2'})
    {'space': 'MNI152NLin6Asym', 'res': '2'}
    >>> output_entities('MNI152NLin2009cAsym', {'res': 'native'})
    {'space': 'MNI152NLin2009cAsym'}
    >>> output_entities('MNIPediatricAsym', {'cohort': '1'})
    {'space': 'MNIPediatricAsym', 'cohort': '1'}
    >>> output_entities('anat')
    {'space': 'T1w'}
    >>> output_entities('run')
    {}
    >>> output_entities('fsLR', {'den': '32k'})
    {'space': 'fsLR', 'den': '32k'}
    >>> output_entities('fsnative')
    {'space': 'fsnative'}

    fsaverage outputs are named by their FreeSurfer names, without a density:

    >>> output_entities('fsaverage', {'den': '10k'})
    {'space': 'fsaverage5'}
    >>> output_entities('fsaverage', {'den': '164k'})
    {'space': 'fsaverage'}

    """
    spec = dict(spec or {})
    kind = space_kind(space, spec)
    if kind == 'func':
        return {}

    if kind == 'anat':
        return {'space': 'T1w'}

    if legacy := fsaverage_name(space, spec):
        return {'space': legacy}

    entities = {'space': space}
    if 'cohort' in spec:
        entities['cohort'] = str(spec['cohort'])

    if kind == 'surface':
        if 'den' in spec:
            entities['den'] = str(spec['den'])
    elif not is_native_resolution(spec):
        entities['res'] = str(spec['res'])

    return entities


@dataclasses.dataclass(frozen=True)
class RunPlan:
    """The plan of every output space of one run."""

    #: One entry per space, the processing space included
    spaces: tuple[SpacePlan, ...]
    #: Key of the space the pipeline runs in (see :func:`~.collect.reference_key`)
    processing_key: str

    @property
    def processing(self) -> SpacePlan:
        """The plan of the space the pipeline runs in."""
        return next(plan for plan in self.spaces if plan.key == self.processing_key)

    @property
    def outputs(self) -> tuple[SpacePlan, ...]:
        """Plans of the spaces the user requested."""
        return tuple(plan for plan in self.spaces if not plan.internal)

    @property
    def generated(self) -> tuple[SpacePlan, ...]:
        """Plans of the spaces generated from the raw BOLD series."""
        return tuple(plan for plan in self.spaces if plan.action == 'generate')

    @property
    def needs_raw(self) -> bool:
        """Whether the raw BOLD series and its metadata are needed.

        Generated surfaces and CIFTI files are made from other plans' series
        (``depends_on``), which need the raw series only if they are generated too.
        Multi-echo spaces made in the BOLD reference (``source='boldref'``) are made from
        fMRIPrep's outputs, and ``source='input'`` spaces from the caller's.
        """
        return any(
            plan.kind not in ('surface', 'cifti') and plan.source not in ('boldref', 'input')
            for plan in self.generated
        )

    def topological(self) -> tuple[SpacePlan, ...]:
        """Return the plans with every plan after the plans it depends on.

        Plans keep their order otherwise (e.g., anatomical, then surfaces, then CIFTI).

        Raises
        ------
        ValueError
            If a plan depends on a plan that isn't in the run, or dependencies form a
            cycle.

        Examples
        --------
        >>> surface = SpacePlan('fsnative', {}, 'generate', 'surface', depends_on=('anat',))
        >>> anat = SpacePlan('anat', {}, 'generate', 'anat', internal=True)
        >>> plan = RunPlan(spaces=(surface, anat), processing_key='anat')
        >>> [space.key for space in plan.topological()]
        ['anat', 'fsnative']

        """
        by_key = {plan.key: plan for plan in self.spaces}
        ordered: dict[str, SpacePlan] = {}
        visiting: set[str] = set()

        def visit(plan: SpacePlan) -> None:
            if plan.key in ordered:
                return

            if plan.key in visiting:
                raise ValueError(f'The plans of this run depend on each other: {plan.key}')

            visiting.add(plan.key)
            for key in plan.depends_on:
                if key not in by_key:
                    raise ValueError(f'{plan.key} depends on {key}, which is not planned.')

                visit(by_key[key])

            visiting.discard(plan.key)
            ordered[plan.key] = plan

        for plan in self.spaces:
            visit(plan)

        return tuple(ordered.values())


def space_kind(space: str, spec: dict | None = None) -> SpaceKind:
    """Classify an output space by the transform chain it needs.

    Surface spaces are ``fsnative`` and every TemplateFlow template with a registration
    sphere (niworkflows treats those as 2D). A surface template needs a density
    (``den``) that TemplateFlow has a sphere for, and takes no resolution (``res``).

    Examples
    --------
    >>> space_kind('MNI152NLin6Asym')
    'template'
    >>> space_kind('T1w')
    'anat'
    >>> space_kind('func')
    'func'
    >>> space_kind('MNIPediatricAsym', {'cohort': '1'})
    'template'
    >>> space_kind('fsnative')
    'surface'
    >>> space_kind('fsLR', {'den': '32k'})
    'surface'

    """
    if space in ANAT_SPACES:
        return 'anat'

    if space in FUNC_SPACES:
        return 'func'

    spec = dict(spec or {})
    if space in SURFACE_SPACES:
        if spec:
            raise ValueError(f'Output space "{space}" takes no modifiers.')

        return 'surface'

    from niworkflows.utils.spaces import Reference

    # Templates with cohorts only validate with their cohort, so pass the spec
    reference = Reference(space, spec)
    if reference.standard and reference.dim == 2:
        _check_surface_template(reference.space, reference.spec)
        return 'surface'

    if reference.standard:
        return 'template'

    raise ValueError(
        f'Output space "{space}" is not supported. Use a TemplateFlow template, '
        f'{", ".join(ANAT_SPACES + FUNC_SPACES + SURFACE_SPACES)}.'
    )


def _check_surface_template(space: str, spec: Mapping) -> None:
    """Check that a surface template's density exists, and that it has no resolution."""
    if 'res' in spec:
        raise ValueError(
            f'Surface space "{space}" takes a density (den), not a resolution (res): '
            f'remove "res-{spec["res"]}".'
        )

    cohort = spec.get('cohort')
    densities = _surface_densities(space, None if cohort is None else str(cohort))
    in_template = f'{space}' if cohort is None else f'{space} cohort {cohort}'
    if 'den' not in spec:
        raise ValueError(
            f'Surface space "{space}" needs a density, e.g., "{space}:den-{densities[0]}". '
            f'TemplateFlow has these densities for {in_template}: {", ".join(densities)}.'
        )

    if str(spec['den']) not in densities:
        raise ValueError(
            f'TemplateFlow has no sphere of {in_template} with density "{spec["den"]}". '
            f'Its densities are: {", ".join(densities)}.'
        )


@functools.lru_cache
def _surface_densities(template: str, cohort: str | None) -> tuple[str, ...]:
    """List the densities of a TemplateFlow template's spheres, without downloading them."""
    from templateflow import api

    query = {} if cohort is None else {'cohort': cohort}
    files = api.ls(template, suffix='sphere', extension='.surf.gii', **query)
    found = {match.group(1) for path in files if (match := _DENSITY.search(Path(path).name))}
    # Numerically, e.g., 3k < 10k < 164k
    return tuple(sorted(found, key=lambda density: (len(density), density)))


def get_output_spaces(spaces, *, allow_surfaces: bool = False) -> list[tuple[str, dict]]:
    """Return the output spaces the user requested, as ``(space, spec)`` pairs.

    Aliases whose outputs would have the same file names (``T1w`` and ``anat``, ``func``
    and ``run``, a template without a resolution and with ``res-native``,
    ``fsaverage5`` and ``fsaverage:den-10k``) are requested once, as first given.

    niworkflows' ``--output-spaces`` parser adds ``res-native`` to every template whose
    name doesn't start with ``fs``, surface templates such as ``onavg`` included. That
    ``res-native`` is dropped from surface spaces. Since it can't be told apart from one
    the user wrote, both are dropped; any other resolution on a surface space is an error.

    Parameters
    ----------
    spaces : :obj:`~niworkflows.utils.spaces.SpatialReferences`
        The spatial references of the configuration, checkpointed after parsing the
        user's ``--output-spaces``.
    allow_surfaces
        Accept surface spaces (see :func:`space_kind`). They are always checked, but
        unless allowed, requesting one is an error: collecting and generating surface
        outputs is not implemented yet.

    Raises
    ------
    ValueError
        If a space is not supported, a surface space has a resolution or lacks a
        density TemplateFlow has, or a surface space is requested and not allowed.

    """
    references = spaces.cached.references if spaces.is_cached() else spaces.references
    parsed = []
    for ref in references:
        spec = dict(ref.spec)
        if ref.dim == 2 and str(spec.get('res')) == 'native':
            del spec['res']

        parsed.append((ref.space, spec, str(ref), space_kind(ref.space, spec)))

    surfaces = [name for _, _, name, kind in parsed if kind == 'surface']
    if surfaces and not allow_surfaces:
        raise ValueError(
            f'Surface output spaces are not supported yet: {", ".join(surfaces)}. '
            "Use --cifti-output for fMRIPrep's CIFTI dense time series."
        )

    requested = {}
    for space, spec, name, _ in parsed:
        entities = tuple(sorted(output_entities(space, spec).items()))
        if entities in requested:
            LOGGER.warning(
                f'Output space {name} writes the same files as {requested[entities][2]}; '
                'it is requested once.'
            )
            continue

        requested[entities] = (space, spec, name)

    return [(space, spec) for space, spec, _ in requested.values()]


def plan_run(
    run_inputs: RunInputs,
    spaces: Iterable[tuple[str, dict]],
    *,
    processing_space: tuple[str, dict],
    required_references: Iterable[tuple[str, dict]] = (),
    has_raw_bold: bool,
    multi_echo: bool = False,
    combine_echoes: bool = True,
    force_resample: bool = False,
    ignore_goodvoxels: bool = False,
    cifti_density: str | None = None,
    from_boldref: bool = False,
) -> RunPlan:
    """Decide, for each output space, whether to collect or generate the run's BOLD series.

    A space is *collected* when fMRIPrep wrote its preprocessed BOLD series and brain
    mask. Otherwise, or for every space when ``force_resample`` is set, it is
    *generated* from the raw BOLD series. That needs the head-motion transforms, the
    boldref-space brain mask, the fieldmap coefficients when a fieldmap applies to the
    run (with its boldref-to-fieldmap transform), and depending on the kind of space:

    - template: the coregistration chain, a chain of transforms from where it ends to
      the template (see :func:`find_anat_chain`), and the run's coregistration BOLD
      reference without a resolution;
    - ``T1w``/``anat``: the coregistration chain, the anatomical reference image and
      its brain mask, a chain from where the coregistration ends to the reference
      (usually empty), and the run's coregistration BOLD reference;
    - ``func``/``boldref``: the run's coregistration BOLD reference.

    A multi-echo space is generated from the raw echoes when they and fMRIPrep's
    echo-combination weights are there (``source='echoes'``): each echo is resampled to
    the BOLD reference in one step, they are combined there with the weights, and the
    combined series is resampled to the target with the coregistration and the chain
    only, as fMRIPrep resamples multi-echo series. Otherwise the combined series in the
    BOLD reference is fMRIPrep's, or its echoes combined with the weights
    (``source='boldref'``, logged as a warning), and it is resampled to the target in
    the same way. Either way, the data of a space other than the BOLD reference are
    interpolated twice.

    A surface space is collected when fMRIPrep wrote its BOLD surfaces for both
    hemispheres. Otherwise it is generated: sampled from the series in the anatomical
    reference (an ``anat`` plan, added as an internal plan if not requested, which the
    surface plan names in ``depends_on``). That needs fMRIPrep's white, pial and
    midthickness surfaces, and for a template, a pair of registration spheres (see
    :func:`_plan_sphere_pair`), of which TemplateFlow's half is downloaded here.
    fMRIPrep's good-voxels mask is used for generated surfaces unless
    ``ignore_goodvoxels``; it is never computed.

    The processing space and the required references are always planned, and marked
    internal unless requested. Every ``func``-kind space (``func``, ``run``, ``bold``,
    ``boldref``) is planned as ``func``, since they share the target grid and output
    file names.

    Parameters
    ----------
    run_inputs
        The run's collected derivatives.
    spaces
        Requested output spaces, as ``(space, spec)`` pairs.
    processing_space
        The space the pipeline runs in, as a ``(space, spec)`` pair, e.g.,
        ``('MNI152NLin6Asym', {'res': '2'})``.
    required_references
        Other references the pipeline always needs, as ``(space, spec)`` pairs.
    has_raw_bold
        Whether the raw BOLD series is available.
    multi_echo
        Whether the run is multi-echo. It is also when its collected derivatives say so
        (:attr:`~.collect.RunInputs.multi_echo`).
    combine_echoes
        Whether a multi-echo run's spaces are made from its combined series. Set it to
        ``False`` for a tool that resamples each echo itself, such as one using the
        phase: every space is then generated as for a single-echo run, from the raw
        series the tool resamples, and ``multi_echo`` doesn't matter. Nothing is
        collected, since fMRIPrep's series of a multi-echo run are combined; this applies
        to single-echo runs too, so that a tool plans every run alike.
    force_resample
        Generate every space, even those fMRIPrep wrote.
    ignore_goodvoxels
        Sample generated surfaces without fMRIPrep's good-voxels mask
        (``--ignore goodvoxels``).
    cifti_density
        Grayordinate density (``91k`` or ``170k``) of a CIFTI dense time series to
        plan (``--cifti-output``), or ``None``. It is collected when fMRIPrep wrote it
        (``RunInputs.cifti``) and ``force_resample`` isn't set. Otherwise it is made
        from an fsLR surface plan and an MNI152NLin6Asym plan at the HCP atlas
        resolution (:data:`~.collect.CIFTI_SOURCES`), added as internal plans if not
        requested; fsLR's medial-wall labels and the HCP atlas are downloaded here.
        Its plan, keyed like ``fsLR:den-91k``, comes last.
    from_boldref
        Plan every space to be made from a series or map in the BOLD reference that the
        caller provides (``source='input'``), such as a tool's denoised series or a
        derived map (see :func:`~fmripost.workflows.maps.init_map_to_spaces_wf`).
        Nothing is collected, and only the coregistration, the chain to each target,
        the grids, and the surfaces, spheres and atlases are needed; ``has_raw_bold``
        and ``multi_echo`` don't matter.

    Raises
    ------
    ValueError
        If any space can be neither collected nor generated (the message lists every
        such space and what it misses), or ``cifti_density`` is unknown.

    """
    # A tool that resamples each echo itself plans as for a single-echo run
    multi_echo = combine_echoes and (multi_echo or run_inputs.multi_echo)
    # Nothing fMRIPrep wrote is the caller's series, or the raw series a tool resamples
    # echo by echo (fMRIPrep's are combined)
    force_resample = force_resample or from_boldref or not combine_echoes
    requested = {}
    for space, spec in spaces:
        space, spec = canonical_reference(space, spec)
        requested.setdefault(reference_key(space, spec), (space, spec))

    internal = set()
    processing_key = reference_key(*canonical_reference(*processing_space))
    for space, spec in (processing_space, *required_references):
        space, spec = canonical_reference(space, spec)
        key = reference_key(space, spec)
        if key not in requested:
            requested[key] = (space, spec)
            internal.add(key)

    # A CIFTI file fMRIPrep didn't write is made from an fsLR surface and an
    # MNI152NLin6Asym series, planned like the others
    cifti_key = None
    collect_cifti = False
    if cifti_density:
        if cifti_density not in CIFTI_SOURCES:
            raise ValueError(
                f'Unknown grayordinate density {cifti_density!r}; '
                f'choose from {", ".join(CIFTI_SOURCES)}.'
            )

        cifti_key = reference_key('fsLR', {'den': cifti_density})
        collect_cifti = bool(run_inputs.cifti) and not force_resample
        if not collect_cifti:
            for space, spec in CIFTI_SOURCES[cifti_density]:
                key = reference_key(space, spec)
                if key not in requested:
                    requested[key] = (space, spec)
                    internal.add(key)

    surfaces = [key for key, reference in requested.items() if space_kind(*reference) == 'surface']
    collected_surfaces = [key for key in surfaces if _has_surface_bold(run_inputs, key)]
    if force_resample:
        collected_surfaces = []

    # Generated surfaces are sampled from the series in the anatomical reference
    anat_key = None
    if len(collected_surfaces) < len(surfaces):
        anat_key = _surface_source_key(run_inputs, requested)
        if anat_key not in requested:
            requested[anat_key] = ('anat', {})
            internal.add(anat_key)

    plans: dict[str, SpacePlan] = {}
    failures: dict[str, list[str]] = {}
    for key, (space, spec) in requested.items():
        kind = space_kind(space, spec)
        if kind == 'surface':
            continue

        plan, missing = _plan_volume(
            run_inputs,
            space,
            spec,
            kind,
            internal=key in internal,
            has_raw_bold=has_raw_bold,
            multi_echo=multi_echo,
            force_resample=force_resample,
            from_boldref=from_boldref,
        )
        if missing:
            failures[key] = missing
        else:
            plans[key] = plan

    goodvoxels = None if ignore_goodvoxels else run_inputs.goodvoxels_mask
    if ignore_goodvoxels and collected_surfaces:
        LOGGER.warning(
            '--ignore goodvoxels has no effect on the surfaces collected from fMRIPrep '
            f'({", ".join(collected_surfaces)}); use --force resample to generate them.'
        )

    for key in surfaces:
        space, spec = requested[key]
        if key in collected_surfaces:
            plans[key] = SpacePlan(
                space=space,
                spec=spec,
                action='collect',
                kind='surface',
                internal=key in internal,
                bold=run_inputs.preproc[key]['bold'],
            )
            continue

        missing = _missing_for_surfaces(run_inputs)
        if anat_key in failures:
            missing.append(f'the {anat_key} series the surfaces are sampled from')

        fields = {}
        if space != 'fsnative':
            try:
                fields = _plan_sphere_pair(run_inputs, space, spec)
            except (ValueError, FileNotFoundError) as error:
                missing.append(str(error))

        if missing:
            failures[key] = missing
            continue

        plans[key] = SpacePlan(
            space=space,
            spec=spec,
            action='generate',
            kind='surface',
            internal=key in internal,
            depends_on=(anat_key,),
            goodvoxels_mask=goodvoxels,
            **fields,
        )

    generated = [key for key in surfaces if key in plans and key not in collected_surfaces]
    if (
        generated
        and goodvoxels is None
        and not ignore_goodvoxels
        and run_inputs.fmriprep_settings.get('project_goodvoxels')
    ):
        LOGGER.info(
            "fMRIPrep's records say it projected good voxels only, but it wrote no "
            'good-voxels mask for this run; the surfaces are sampled without one.'
        )

    order = list(requested)
    if cifti_key:
        order.append(cifti_key)
        plan, missing = _plan_cifti(run_inputs, cifti_density, collect_cifti, failures)
        if missing:
            failures[cifti_key] = missing
        else:
            plans[cifti_key] = plan
            _target_cifti_atlas(plans, plan)

    if failures:
        if from_boldref:
            reason = 'they are made from a series in the BOLD reference'
        elif force_resample:
            reason = 'resampling was forced'
        else:
            reason = 'fMRIPrep did not write their preprocessed BOLD series and brain mask'

        details = '\n'.join(
            f'- {key}: missing {", ".join(failures[key])}' for key in order if key in failures
        )
        raise ValueError(
            f'Cannot generate these output spaces for {run_inputs.bold_file} '
            f'({reason}):\n{details}'
        )

    return RunPlan(
        spaces=tuple(plans[key] for key in order if key in plans),
        processing_key=processing_key,
    )


def _plan_cifti(
    run_inputs: RunInputs,
    density: str,
    collect: bool,
    failures: Mapping[str, list[str]],
) -> tuple[SpacePlan | None, list[str]]:
    """Plan the CIFTI dense time series, or list what its generation misses.

    ``failures`` are the other plans' failures, by key: a source that failed is missing.
    """
    spec = {'den': density}
    if collect:
        return SpacePlan('fsLR', spec, 'collect', 'cifti', bold=run_inputs.cifti), []

    sources = tuple(reference_key(*source) for source in CIFTI_SOURCES[density])
    missing = [
        f'the {key} series the CIFTI file is made from' for key in sources if key in failures
    ]
    files = {}
    try:
        files = _fetch_cifti_files(density)
    except FileNotFoundError as error:
        missing.append(str(error))

    if missing:
        return None, missing

    plan = SpacePlan(
        'fsLR',
        spec,
        'generate',
        'cifti',
        depends_on=sources,
        template_files=files,
    )
    return plan, []


def _target_cifti_atlas(plans: dict[str, SpacePlan], cifti: SpacePlan) -> None:
    """Resample a generated CIFTI's volume source on the grid of its atlas (4.2).

    ``GenerateCifti`` only resamples a volume whose shape differs from the atlas's, so
    the series must be on the atlas's own grid.
    """
    for key in cifti.depends_on:
        source = plans.get(key)
        if source is not None and source.kind == 'template' and source.action == 'generate':
            plans[key] = dataclasses.replace(source, target_image=cifti.template_files['dseg'])


def _fetch_cifti_files(density: str) -> dict:
    """Fetch the TemplateFlow files ``GenerateCifti`` uses, with its queries.

    Returns ``dparc``, fsLR's medial-wall labels as an L/R pair, and ``dseg``,
    MNI152NLin6Asym's HCP subcortical atlas.
    """
    from templateflow import api

    resolution, surface_density = _CIFTI_FILES[density]
    dparc = {
        hemi: _single_file(
            _get_medial_wall_labels(surface_density, hemi),
            f'hemi-{hemi} medial-wall labels of fsLR den-{surface_density}',
        )
        for hemi in ('L', 'R')
    }
    dseg = _single_file(
        api.get('MNI152NLin6Asym', suffix='dseg', atlas='HCP', resolution=resolution),
        f'HCP atlases of MNI152NLin6Asym res-{resolution}',
    )
    return {'dparc': dparc, 'dseg': dseg}


def _get_medial_wall_labels(density: str, hemi: str):
    """Query fsLR's medial-wall labels by their TemplateFlow 2.0 name, then the older one."""
    from templateflow import api

    query = {'density': density, 'hemi': hemi, 'desc': 'nomedialwall'}
    # templateflow < 26 only knows dparc, and templateflow 27 will only know mask
    return api.get('fsLR', suffix='mask', **query) or api.get('fsLR', suffix='dparc', **query)


def _single_file(found, description: str) -> str:
    """Return the one file a TemplateFlow query found.

    Raises
    ------
    FileNotFoundError
        If the query found no file, or more than one.

    """
    paths = found if isinstance(found, list) else [found]
    if len(paths) != 1 or not paths[0]:
        raise FileNotFoundError(f'TemplateFlow has {len(paths) if found else 0} {description}')

    return str(paths[0])


def _plan_volume(
    run_inputs: RunInputs,
    space: str,
    spec: dict,
    kind: str,
    *,
    internal: bool,
    has_raw_bold: bool,
    multi_echo: bool,
    force_resample: bool,
    from_boldref: bool = False,
) -> tuple[SpacePlan | None, list[str]]:
    """Plan one volumetric space, or list what its generation misses."""
    collected = run_inputs.preproc.get(reference_key(space, spec), {})
    if not (force_resample or from_boldref) and collected.get('bold') and collected.get('mask'):
        plan = SpacePlan(
            space=space,
            spec=spec,
            action='collect',
            kind=kind,
            internal=internal,
            bold=collected['bold'],
            mask=collected['mask'],
        )
        return plan, []

    source, boldref_bold = 'single', None
    if from_boldref:
        source = 'input'
        missing = _missing_for_generation(
            run_inputs,
            space,
            spec,
            kind,
            has_raw_bold,
            source='input',
        )
    elif not multi_echo:
        missing = _missing_for_generation(run_inputs, space, spec, kind, has_raw_bold)
    else:
        source, boldref_bold, missing = _multi_echo_route(
            run_inputs,
            space,
            spec,
            kind,
            has_raw_bold,
        )

    chain, inverse = (), ()
    target = _chain_target(run_inputs, space, spec, kind)
    if target and run_inputs.coreg_chain:
        try:
            chain, inverse = find_anat_chain(run_inputs, target)
        except (ValueError, FileNotFoundError) as error:
            start = f'from {run_inputs.coreg_target} ' if run_inputs.coreg_target else ''
            missing.append(f'transform chain {start}to {target} ({error})')

    if missing:
        return None, missing

    single = kind == 'template' and len(chain) == 1 and not inverse[0]
    plan = SpacePlan(
        space=space,
        spec=spec,
        action='generate',
        kind=kind,
        internal=internal,
        anat2std=chain[0] if single else None,
        anat2target=chain,
        anat2target_inverse=inverse,
        source=source,
        boldref_bold=boldref_bold,
    )
    if source == 'boldref':
        LOGGER.warning(
            f'{plan.key} of {Path(run_inputs.bold_file).name} is made from the combined '
            "series in fMRIPrep's BOLD reference, without the raw echoes: fMRIPrep's "
            'processing of the echoes is kept as it is, and the data are interpolated '
            'twice (by fMRIPrep, then here).'
        )

    return plan, []


def _multi_echo_route(
    run_inputs: RunInputs,
    space: str,
    spec: dict,
    kind: str,
    has_raw_bold: bool,
) -> tuple[str, str | None, list[str]]:
    """Choose what a multi-echo space is generated from: the raw echoes, or fMRIPrep's outputs.

    Both routes combine the echoes in the BOLD reference and resample the combined
    series to the target. They differ in where the series in the BOLD reference comes
    from: the raw echoes, resampled here, or fMRIPrep's outputs there.

    Returns
    -------
    source
        ``'echoes'`` or ``'boldref'`` (see :attr:`SpacePlan.source`).
    boldref_bold
        fMRIPrep's combined series in the BOLD reference, for ``'boldref'``.
    missing
        What neither route has, or an empty list.

    """
    from_echoes = _missing_for_generation(
        run_inputs,
        space,
        spec,
        kind,
        has_raw_bold,
        source='echoes',
    )
    if not from_echoes:
        return 'echoes', None, []

    from_boldref = _missing_for_generation(
        run_inputs,
        space,
        spec,
        kind,
        has_raw_bold,
        source='boldref',
    )
    if not from_boldref:
        return 'boldref', run_inputs.preproc.get('func', {}).get('bold'), []

    missing = (
        f'from the raw echoes: {", ".join(from_echoes)}; '
        f"or from fMRIPrep's BOLD reference: {', '.join(from_boldref)}"
    )
    return 'single', None, [missing]


#: fMRIPrep's fsnative surfaces every generated surface space needs
SURFACE_NAMES = ('white', 'pial', 'midthickness')


def _has_surface_bold(run_inputs: RunInputs, key: str) -> bool:
    """Whether fMRIPrep's BOLD surfaces were collected for both hemispheres."""
    bold = run_inputs.preproc.get(key, {}).get('bold')
    return isinstance(bold, Mapping) and bool(bold.get('L')) and bool(bold.get('R'))


def _surface_source_key(run_inputs: RunInputs, requested: Mapping) -> str:
    """Return the key of the plan generated surfaces are sampled from.

    It targets the anatomical reference, where the surfaces are: ``anat``, or a
    requested ``T1w`` when the reference is T1w (the same series).
    """
    if 'anat' not in requested and run_inputs.anat_ref == 'T1w' and 'T1w' in requested:
        return 'T1w'

    return 'anat'


def _missing_for_surfaces(run_inputs: RunInputs) -> list[str]:
    return [
        f"fMRIPrep's {name} surfaces" for name in SURFACE_NAMES if name not in run_inputs.surfaces
    ]


def _plan_sphere_pair(run_inputs: RunInputs, template: str, spec: Mapping) -> dict:
    """Choose the sphere pair a template surface is resampled with, and fetch its half.

    In order, as fMRIPrep chooses for its own outputs:

    1. a sphere fMRIPrep registered to the template itself (and its cohort), with the
       template's own sphere (``tpl-<T>_den-<d>_sphere``);
    2. the subject's fsLR sphere, with ``tpl-<T>_space-fsLR_den-<d>_sphere``;
    3. any other sphere fMRIPrep wrote, in a space ``S`` for which TemplateFlow has
       ``tpl-<T>_space-S_den-<d>_sphere``.

    The fsLR sphere is fMRIPrep's MSMSulc sphere when its records say it ran MSMSulc,
    the ``reg`` sphere when they say it didn't, and otherwise MSMSulc's if fMRIPrep
    wrote it. A fMRIPrep sphere has no cohort entity, so it never matches a template
    cohort in (1).

    Returns
    -------
    fields
        :class:`SpacePlan` fields: ``subject_sphere``, ``template_files['sphere']`` and
        ``resampled_midthickness``.

    Raises
    ------
    ValueError
        If no sphere pair exists, or the fsLR sphere fMRIPrep's records call for is
        missing.
    FileNotFoundError
        If TemplateFlow's sphere can't be fetched.

    """
    cohort = None if spec.get('cohort') is None else str(spec['cohort'])
    density = str(spec['den'])
    label = template if cohort is None else f'{template} cohort {cohort}'
    subject = _subject_spheres(run_inputs)
    offered = dict(_template_sphere_spaces(template, cohort, density))

    candidates = []
    if (template, cohort) in subject and None in offered:
        candidates.append(((template, cohort), None))

    if ('fsLR', None) in subject and 'fsLR' in offered:
        candidates.append((('fsLR', None), 'fsLR'))

    candidates += [
        ((space, None), space)
        for space, sphere_cohort in sorted(subject)
        if sphere_cohort is None and space not in ('fsLR', template) and space in offered
    ]
    if not candidates:
        wrote = ', '.join(sorted(key for key in subject.values() if key))
        spaces = ', '.join(sorted(space or f'{template} itself' for space in offered))
        raise ValueError(
            f'a pair of registration spheres for {label} den-{density}: fMRIPrep wrote '
            f'{f"spheres {wrote}" if wrote else "no spheres"}, and TemplateFlow has '
            f'spheres of {label} den-{density} in {spaces or "no space"}'
        )

    (sphere_space, sphere_cohort), space = candidates[0]
    sphere = subject[sphere_space, sphere_cohort]
    if sphere is None:
        raise ValueError(
            "fMRIPrep's MSMSulc fsLR sphere (its records say it ran MSMSulc, but no "
            'desc-msmsulc sphere was found)'
        )

    resampled_key = reference_key(
        template,
        {'den': density, **({'cohort': cohort} if cohort is not None else {})},
    )
    resampled = run_inputs.surfaces.get('resampled_surfaces', {}).get(resampled_key, {})
    return {
        'subject_sphere': sphere,
        'template_files': {
            'sphere': _fetch_template_sphere(template, cohort, space, offered[space], density),
        },
        'resampled_midthickness': resampled.get('midthickness'),
    }


def _subject_spheres(run_inputs: RunInputs) -> dict[tuple[str, str | None], str | None]:
    """Key fMRIPrep's spheres by ``(space, cohort)``.

    fsLR's is chosen as described in :func:`_plan_sphere_pair`, and is ``None`` when
    fMRIPrep's records call for MSMSulc but only its ``reg`` sphere exists. Other spaces
    use their ``reg`` sphere.
    """
    by_space: dict[tuple[str, str | None], dict[str, str]] = {}
    for key in run_inputs.surfaces.get('spheres', {}):
        space, *parts = key.split(':')
        entities = dict(part.split('-', 1) for part in parts)
        space_key = (space, entities.get('cohort'))
        by_space.setdefault(space_key, {})[entities.get('desc')] = key

    msmsulc = run_inputs.fmriprep_settings.get('run_msmsulc')
    spheres: dict[tuple[str, str | None], str | None] = {}
    for space_key, by_desc in by_space.items():
        if space_key != ('fsLR', None):
            if 'reg' in by_desc:
                spheres[space_key] = by_desc['reg']

            continue

        if msmsulc is None:
            chosen = by_desc.get('msmsulc') or by_desc.get('reg')
        elif msmsulc:
            chosen = by_desc.get('msmsulc')
        else:
            chosen = by_desc.get('reg')

        if chosen:
            spheres[space_key] = chosen
        elif msmsulc and 'reg' in by_desc:
            # fMRIPrep would have used MSMSulc's sphere: an error if fsLR is chosen
            spheres[space_key] = None

    return spheres


_SPHERE_ENTITY = re.compile(r'(?:^|_)(space|desc)-([a-zA-Z0-9]+)(?=_)')


@functools.lru_cache
def _template_sphere_spaces(
    template: str,
    cohort: str | None,
    density: str,
) -> tuple[tuple[str | None, str | None], ...]:
    """List the spaces of TemplateFlow's spheres of a template, without downloading them.

    Returns ``(space, desc)`` pairs: ``space`` is ``None`` for the template's own sphere.
    Spheres without a ``desc`` are preferred, then ``desc-reg``; others (e.g.,
    fsaverage's ``desc-std``) are skipped.
    """
    from templateflow import api

    query = {} if cohort is None else {'cohort': cohort}
    found: dict[str | None, str | None] = {}
    for path in api.ls(
        template=template,
        density=density,
        hemi='L',
        suffix='sphere',
        extension='.surf.gii',
        **query,
    ):
        entities = dict(_SPHERE_ENTITY.findall(Path(path).name))
        space, desc = entities.get('space'), entities.get('desc')
        if desc not in (None, 'reg'):
            continue

        # A sphere without a desc wins over desc-reg
        if space not in found or desc is None:
            found[space] = desc

    return tuple(found.items())


def _fetch_template_sphere(
    template: str,
    cohort: str | None,
    space: str | None,
    desc: str | None,
    density: str,
) -> dict[str, str]:
    """Fetch a TemplateFlow sphere pair, as ``{'L': path, 'R': path}``."""
    from templateflow import api

    query = {} if cohort is None else {'cohort': cohort}
    pair = {}
    for hemi in ('L', 'R'):
        found = api.get(
            template=template,
            space=space,
            density=density,
            desc=desc,
            hemi=hemi,
            suffix='sphere',
            extension='.surf.gii',
            **query,
        )
        pair[hemi] = _single_file(
            found,
            (
                f'hemi-{hemi} spheres of {template} '
                f'(cohort {cohort}, space {space}, den {density}, desc {desc})'
            ),
        )

    return pair


def anat_aliases(run_inputs: RunInputs) -> dict[str, str]:
    """Return the space labels that name fMRIPrep's anatomical reference.

    fMRIPrep calls the anatomical reference ``anat`` as well as by its modality
    (``T1w``, or ``T2w`` on T2w-only data), so ``anat`` is an alias of
    :attr:`~.collect.RunInputs.anat_ref`. Nothing else is: when the reference is T1w,
    ``T2w`` is a different space, reached through a transform.

    Examples
    --------
    >>> anat_aliases(RunInputs(bold_file='bold.nii.gz', entities={}, anat={'t1w_preproc': 'x'}))
    {'anat': 'T1w'}
    >>> anat_aliases(RunInputs(bold_file='bold.nii.gz', entities={}))
    {}

    """
    return {'anat': run_inputs.anat_ref} if run_inputs.anat_ref else {}


def find_anat_chain(
    run_inputs: RunInputs,
    target: str,
    source: str | None = None,
) -> tuple[tuple[str, ...], tuple[bool, ...]]:
    """Find the transforms from the space the coregistration ends in to ``target``.

    The chain starts where the run's coregistration ends
    (:attr:`~.collect.RunInputs.coreg_target`), so ``[hmc, *coreg_chain, *chain]``
    always connects, or at ``source`` when given. It is searched among fMRIPrep's
    anatomical transforms (:attr:`~.collect.RunInputs.anat_xfms`) with
    :func:`nipost.find_transform_chain`, which adds TemplateFlow's template-to-template
    transforms (and downloads the ones it uses) when fMRIPrep's alone don't reach
    ``target``. ``anat`` and the anatomical reference's modality are the same space
    (see :func:`anat_aliases`).

    Inputs without ``anat_xfms``, such as those built by hand, use the direct
    anatomical-to-template transform in ``anat2std``, as before fMRIPost 0.4.

    Parameters
    ----------
    run_inputs
        The run's collected derivatives.
    target
        The space to reach: a template, as :func:`~.collect.template_key` writes it
        (e.g., ``MNIPediatricAsym+1``), or an anatomical space (``T1w``, ``T2w``).
    source
        The space to start from, named like ``target``, instead of where the
        coregistration ends: for an image made in a template or anatomical space.

    Returns
    -------
    chain, inverse
        The transforms, in nipost order, and whether each is inverted. Both are empty
        when the chain starts in ``target``.

    Raises
    ------
    ValueError
        If no chain reaches ``target`` (:class:`nipost.NoTransformChainError`), two
        transforms link the same two spaces, or the coregistration's target space is
        unknown.
    FileNotFoundError
        If a TemplateFlow transform on the chain can't be fetched.

    """
    from nipost import find_transform_chain

    aliases = anat_aliases(run_inputs)
    anatomical = ('anat', 'T1w', 'T2w')
    # anat2std starts in the anatomical reference, so only a source naming it can use it
    from_reference = source in (None, 'anat', run_inputs.anat_ref)
    if not run_inputs.anat_xfms and from_reference:
        if target in run_inputs.anat2std:
            return (run_inputs.anat2std[target],), (False,)

        if target in anatomical:
            return (), ()

        raise ValueError(f'no transform from the anatomical reference to {target}')

    if source is not None:
        if aliases.get(source, source) == aliases.get(target, target):
            return (), ()
    else:
        source = run_inputs.coreg_target

    if source is None:
        last = Path(run_inputs.coreg_chain[-1]).name if run_inputs.coreg_chain else None
        raise ValueError(
            f"the coregistration chain's target space is unknown ({last} has no 'to' entity)"
        )

    # nipost only reads the transforms' names, so the anatomical reference's labels are
    # unified by searching copies of the names, which are then mapped back
    originals = {}
    for path in run_inputs.anat_xfms:
        aliased = _alias_path(path, aliases)
        if originals.get(aliased, path) != path:
            raise ValueError(
                f'two transforms link the same spaces, as {aliases}: {originals[aliased]}, {path}'
            )
        originals[aliased] = path

    paths, inverse = find_transform_chain(
        aliases.get(source, source),
        aliases.get(target, target),
        list(originals),
    )
    chain = tuple(originals.get(str(path), str(path)) for path in paths)
    return chain, tuple(inverse)


_SPACE_ENTITY = re.compile(r'(^|_)(from|to)-([A-Za-z0-9+]+)(?=_)')


def _alias_path(path: str, aliases: Mapping[str, str]) -> str:
    """Rewrite the ``from`` and ``to`` entities of a transform's name with ``aliases``.

    Examples
    --------
    >>> _alias_path('/d/sub-01_from-anat_to-MNI152NLin6Asym_mode-image_xfm.h5', {'anat': 'T1w'})
    '/d/sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5'

    """
    name = Path(path).name
    aliased = _SPACE_ENTITY.sub(
        lambda match: f'{match[1]}{match[2]}-{aliases.get(match[3], match[3])}',
        name,
    )
    return str(Path(path).with_name(aliased))


def _chain_target(run_inputs: RunInputs, space: str, spec: dict, kind: str) -> str | None:
    """Return the space the transforms after the coregistration must reach, if any.

    For the ``anat`` kind it is the anatomical reference: ``T1w`` for the ``T1w``
    space, and :attr:`~.collect.RunInputs.anat_ref` for ``anat`` (``None`` when there
    is no reference, which planning reports as missing).
    """
    if kind == 'template':
        return template_key(space, spec)

    if kind == 'anat':
        return 'T1w' if space == 'T1w' else run_inputs.anat_ref

    return None


def _missing_for_generation(
    run_inputs: RunInputs,
    space: str,
    spec: dict,
    kind: str,
    has_raw_bold: bool,
    source: Literal['single', 'echoes', 'boldref', 'input'] = 'single',
) -> list[str]:
    """List what generating a space misses, by the route of :attr:`SpacePlan.source`.

    The ``'boldref'`` route starts from fMRIPrep's BOLD reference, where head motion
    and distortion are already corrected: it needs fMRIPrep's combined series there,
    or its echoes and echo-combination weights. The ``'input'`` route starts from the
    caller's series there, so it needs neither, nor fMRIPrep's brain mask.
    """
    required = []
    if source == 'boldref':
        combined = run_inputs.preproc.get('func', {}).get('bold')
        echoes = len(run_inputs.echoes) > 1 and run_inputs.echo_weights
        description = (
            "fMRIPrep's combined series in the BOLD reference ('func' in its "
            '--output-spaces), or its echoes (--me-output-echos) and echo-combination '
            'weights'
        )
        required.append((description, combined or echoes))
    elif source != 'input':
        required += [
            ('raw BOLD series', has_raw_bold),
            ('head-motion transforms', run_inputs.hmc),
        ]

    if source == 'echoes':
        required += [
            ('raw echoes', len(run_inputs.raw_echoes) > 1),
            ("fMRIPrep's echo-combination weights", run_inputs.echo_weights),
        ]

    if source != 'input':
        required.append(('boldref-space brain mask', run_inputs.bold_mask))

    if source not in ('boldref', 'input'):
        required += required_for_fieldmap(run_inputs)

    if kind == 'template':
        # The transforms from the anatomical reference are checked by find_anat_chain
        required.append(('coregistration transforms', run_inputs.coreg_chain))
    elif kind == 'anat':
        reference = run_inputs.anat.get('t1w_preproc')
        if space == 'anat':
            reference = reference or run_inputs.anat.get('t2w_preproc')

        required += [
            ('coregistration transforms', run_inputs.coreg_chain),
            ('preprocessed anatomical reference', reference),
            ('anatomical brain mask', run_inputs.anat.get('mask')),
        ]

    # The run's BOLD reference is the target grid of func spaces, gives the resolution
    # of native-resolution spaces, and is where raw echoes are combined
    if kind != 'template' or is_native_resolution(spec) or source == 'echoes':
        required.append(('coregistration BOLD reference', run_inputs.boldrefs.get('run')))

    return [name for name, value in required if not value]


def required_for_fieldmap(run_inputs: RunInputs) -> list[tuple[str, object]]:
    """List what correcting a run's distortions needs, as ``(description, value)`` pairs.

    A value is empty when it is missing. The list is empty for a run without a fieldmap.

    Examples
    --------
    >>> from fmripost.utils.collect import RunInputs
    >>> run = {'bold_file': 'bold.nii.gz', 'entities': {}}
    >>> required_for_fieldmap(RunInputs(**run))
    []
    >>> required_for_fieldmap(RunInputs(**run, fmap_id='medic', dynamic_fmap=True))
    [('dynamic fieldmap medic', None)]
    >>> required_for_fieldmap(RunInputs(**run, fmap_id='auto00000', run2fmap='xfm.txt'))
    [('coefficients of fieldmap auto00000', None),
     ('boldref-to-fieldmap auto00000 transform', 'xfm.txt')]

    """
    fmap_id = run_inputs.fmap_id
    if not fmap_id:
        return []

    if run_inputs.dynamic_fmap:
        return [(f'dynamic fieldmap {fmap_id}', run_inputs.fieldmap.get('fieldmap'))]

    return [
        (f'coefficients of fieldmap {fmap_id}', run_inputs.fieldmap.get('coeffs')),
        (f'boldref-to-fieldmap {fmap_id} transform', run_inputs.run2fmap),
    ]


def missing_for_motion(run_inputs: RunInputs) -> list[str]:
    """List what is missing to rebuild a run's motion confounds, when fMRIPrep wrote none.

    With fMRIPrep's confounds, nothing is needed. Without them, the motion parameters
    are rebuilt from the head-motion transforms and the head-motion reference.

    Examples
    --------
    >>> missing_for_motion(RunInputs(bold_file='bold.nii.gz', entities={}, confounds='c.tsv'))
    []
    >>> missing_for_motion(RunInputs(bold_file='bold.nii.gz', entities={}, hmc='hmc.txt'))
    ['head-motion BOLD reference']

    """
    if run_inputs.confounds:
        return []

    required = [
        ('head-motion transforms', run_inputs.hmc),
        ('head-motion BOLD reference', run_inputs.boldrefs.get('hmc')),
    ]
    return [name for name, value in required if not value]


def is_native_resolution(spec: Mapping) -> bool:
    """Whether a template space is sampled at the resolution of the BOLD series.

    Examples
    --------
    >>> is_native_resolution({})
    True
    >>> is_native_resolution({'res': 'native'})
    True
    >>> is_native_resolution({'res': '2'})
    False

    """
    return str(spec.get('res', 'native')) == 'native'


def select_fmriprep_configs(
    configs: Mapping[str, Mapping],
    subject: str,
    session: str | None,
    *,
    entities: Mapping | None = None,
) -> dict[str, Mapping]:
    """Keep the fMRIPrep run configurations that processed a subject and session.

    fMRIPrep writes one ``fmriprep.toml`` per processing group and run, whose
    ``execution.processing_groups`` serializes every group of that run as
    ``sub-<label>`` or ``sub-<label>_ses-<label>[,<label>...]``. A configuration
    matches if a group has this subject and either this session or no session list.
    Configurations without ``processing_groups`` (older fMRIPrep) match on
    ``execution.participant_label`` and ``execution.session_label`` instead.

    Configurations of runs that processed no BOLD data (``workflow.anat_only`` or
    ``execution.boilerplate_only``) are dropped: their functional settings, such as
    ``workflow.dummy_scans``, were never applied. Of the configurations left, only those
    of the newest fMRIPrep run are kept (see :func:`newest_fmriprep_configs`).

    With ``entities``, configurations whose ``execution.task_id`` or BOLD
    ``execution.bids_filters`` exclude the run are dropped too (``task_id`` replaces the
    filters' ``task``, as in fMRIPrep); serialized PyBIDS
    ``Query`` values are evaluated against the run's entities. Filters on entities that
    do not identify a run are ignored. A configuration whose filters cannot be evaluated
    (e.g., a regular expression) may have processed the run, so it is not dropped, but
    it never replaces a configuration that did: it is kept alongside the newest such
    configuration unless it is older than it, and settings that then disagree raise
    an error (see :func:`agreed_setting`) instead of being guessed.

    Parameters
    ----------
    configs
        Parsed configurations, keyed by a label (e.g., the file path) for messages.
    subject
        Subject label, without ``sub-``.
    session
        Session label of the run, without ``ses-``, or ``None``.
    entities
        Entities of the run (see :func:`~fmripost.utils.collect.run_entities`).

    Examples
    --------
    >>> configs = {
    ...     'a': {'execution': {'processing_groups': ['sub-01_ses-pre,post', 'sub-02']}},
    ...     'b': {'execution': {'processing_groups': ['sub-01_ses-post']}},
    ... }
    >>> sorted(select_fmriprep_configs(configs, '01', 'pre'))
    ['a']
    >>> sorted(select_fmriprep_configs(configs, '01', 'post'))
    ['a', 'b']
    >>> sorted(select_fmriprep_configs(configs, '02', None))
    ['a']
    >>> configs = {
    ...     'rest': {'execution': {'processing_groups': ['sub-01'], 'task_id': 'rest'}},
    ...     'run1': {
    ...         'execution': {
    ...             'processing_groups': ['sub-01'],
    ...             'bids_filters': {'bold': {'run': ['01']}},
    ...         },
    ...     },
    ... }
    >>> sorted(select_fmriprep_configs(configs, '01', None, entities={'task': 'rest', 'run': 1}))
    ['rest', 'run1']
    >>> sorted(select_fmriprep_configs(configs, '01', None, entities={'task': 'nback', 'run': 1}))
    ['run1']
    >>> sorted(select_fmriprep_configs(configs, '01', None, entities={'task': 'rest', 'run': 2}))
    ['rest']
    >>> execution = {'processing_groups': ['sub-01']}
    >>> configs = {
    ...     'anat': {'execution': execution, 'workflow': {'anat_only': True}},
    ...     'func': {'execution': execution, 'workflow': {'anat_only': False}},
    ... }
    >>> sorted(select_fmriprep_configs(configs, '01', None))
    ['func']

    """
    selected = {
        label: config
        for label, config in configs.items()
        if _config_processed_bold(config) and _config_matches(config, subject, session)
    }
    if entities is None:
        return newest_fmriprep_configs(selected)

    coverage = {label: _config_covers_run(config, entities) for label, config in selected.items()}
    covering = {label: selected[label] for label, covers in coverage.items() if covers}
    kept = newest_fmriprep_configs(covering)
    uncertain = [label for label, covers in coverage.items() if covers is None]
    if not uncertain:
        return kept

    # A configuration whose filters cannot be evaluated may or may not have processed
    # the run. It cannot replace configurations that did, so it is only kept alongside
    # them, and only if it is not older than them (the newer run overwrote its outputs).
    # Settings that then disagree raise in agreed_setting rather than being guessed.
    kept_starts = [_run_start(label, config) for label, config in kept.items()]
    newest = None if not kept or None in kept_starts else max(kept_starts)
    for label in uncertain:
        start = _run_start(label, selected[label])
        if newest is None or start is None or start >= newest:
            kept[label] = selected[label]

    return kept


def _config_processed_bold(config: Mapping) -> bool:
    """Whether the fMRIPrep run of a configuration may have processed BOLD data."""
    if config.get('workflow', {}).get('anat_only'):
        return False

    return not config.get('execution', {}).get('boilerplate_only')


_RUN_UUID_TIME = re.compile(r'(\d{8}-\d{6})_')


def _run_start(label: str, config: Mapping) -> str | None:
    """Return the start time (``YYYYMMDD-HHMMSS``) of the fMRIPrep run of a configuration.

    Read from ``execution.run_uuid``, or else from the name of the ``log/<run_uuid>``
    folder the configuration is in.
    """
    candidates = (
        str(config.get('execution', {}).get('run_uuid') or ''),
        PurePosixPath(label.replace('\\', '/')).parent.name,
    )
    for candidate in candidates:
        if match := _RUN_UUID_TIME.match(candidate):
            return match.group(1)

    return None


def newest_fmriprep_configs(configs: Mapping[str, Mapping]) -> dict[str, Mapping]:
    """Keep the configurations of the newest fMRIPrep run, when fMRIPrep re-ran a run.

    A re-run overwrites the outputs of earlier runs, so the newest configuration
    describes the outputs on disk. Runs are ordered by the start time fMRIPrep puts in
    ``execution.run_uuid`` (``YYYYMMDD-HHMMSS_<uuid>``, also the name of the ``log``
    folder). If any configuration has no such time, all are kept.

    A warning lists older configurations whose ``workflow`` settings differ from the
    newest one, because they are ignored.

    Examples
    --------
    >>> configs = {
    ...     'old': {'execution': {'run_uuid': '20250101-120000_a'}, 'workflow': {'x': 1}},
    ...     'new': {'execution': {'run_uuid': '20260101-120000_b'}, 'workflow': {'x': 1}},
    ... }
    >>> sorted(newest_fmriprep_configs(configs))
    ['new']
    >>> sorted(newest_fmriprep_configs({**configs, 'unknown': {}}))
    ['new', 'old', 'unknown']

    """
    starts = {label: _run_start(label, config) for label, config in configs.items()}
    if len(configs) < 2 or None in starts.values():
        return dict(configs)

    newest = max(starts.values())
    kept = {label: config for label, config in configs.items() if starts[label] == newest}
    workflows = [config.get('workflow', {}) for config in kept.values()]
    differing = [
        label
        for label, config in configs.items()
        if label not in kept and config.get('workflow', {}) not in workflows
    ]
    if differing:
        warnings.warn(
            'fMRIPrep processed this run more than once with different settings. Using the '
            f'newest configuration ({", ".join(kept)}) and ignoring older ones: '
            f'{", ".join(differing)}.',
            stacklevel=2,
        )

    return kept


def _config_covers_run(config: Mapping, entities: Mapping) -> bool | None:
    """Whether fMRIPrep's run filters selected the run with ``entities``.

    Labels are compared with the run's entities, as numbers for ``run`` only (PyBIDS
    stores the other entities as strings). PyBIDS queries, which fMRIPrep writes to
    ``fmriprep.toml`` as their ``repr`` (``'<Query.NONE: 1>'``; ``Query.ANY`` is an
    alias of ``Query.REQUIRED``), are evaluated: ``NONE`` selects runs without the
    entity, ``REQUIRED`` runs with it, and ``OPTIONAL`` every run. A list selects a run
    if any of its values does. As in niworkflows' ``collect_data``, ``execution.task_id``
    (``--task-id``) replaces the ``task`` of the BOLD filters.

    Returns
    -------
    covers
        ``True`` if the filters selected the run, ``False`` if they did not, and ``None``
        if that cannot be told because a filter that would decide it has a value that
        cannot be evaluated (e.g., a regular expression or an unknown query).
        Unevaluable values never exclude a run: :func:`select_fmriprep_configs` keeps
        such configurations, without letting them replace one that covered the run.
    """
    execution = config.get('execution', {})
    task_id = execution.get('task_id')
    if task_id and not _same_label(task_id, entities.get('task')):
        return False

    covers = True
    bold_filters = (execution.get('bids_filters') or {}).get('bold') or {}
    for entity, value in bold_filters.items():
        if entity not in RUN_ENTITIES or entity == 'subject':
            continue

        if entity == 'task' and task_id:
            continue

        values = value if isinstance(value, list) else [value]
        matches = [_filter_matches(val, entities.get(entity), entity) for val in values]
        if True in matches:
            continue

        if None in matches:
            covers = None
            continue

        return False

    return covers


#: A serialized PyBIDS query: its ``repr`` (``<Query.NONE: 1>``) or ``str`` (``Query.NONE``)
_QUERY = re.compile(r'<Query\.([A-Z_]+): -?\d+>|Query\.([A-Z_]+)')


def _filter_matches(filter_value, label, entity: str) -> bool | None:
    """Whether one BIDS filter value selects the ``entity`` label (``None`` if absent).

    Returns ``None`` if the value cannot be evaluated.
    """
    if isinstance(filter_value, bool) or not isinstance(filter_value, str | int):
        return None

    match = _QUERY.fullmatch(filter_value) if isinstance(filter_value, str) else None
    if not match:
        return _same_label(filter_value, label, numeric=entity == 'run')

    query = match.group(1) or match.group(2)
    if query == 'NONE':
        return label is None

    if query in ('REQUIRED', 'ANY'):
        return label is not None

    if query == 'OPTIONAL':
        return True

    return None


def _same_label(filter_value, label, numeric: bool = False) -> bool:
    """Compare a filter value with an entity label, with ``numeric`` as numbers if both are."""
    if label is None:
        return False

    if numeric and str(filter_value).isdigit() and str(label).isdigit():
        return int(filter_value) == int(label)

    return str(filter_value) == str(label)


def _config_matches(config: Mapping, subject: str, session: str | None) -> bool:
    execution = config.get('execution', {})
    groups = execution.get('processing_groups')
    if groups is None:
        subjects = [label.removeprefix('sub-') for label in execution.get('participant_label', [])]
        sessions = execution.get('session_label')
        return subject in subjects and (not sessions or session in sessions)

    for group in groups:
        group_subject, _, group_sessions = group.removeprefix('sub-').partition('_ses-')
        if group_subject != subject:
            continue

        if not group_sessions or session in group_sessions.split(','):
            return True

    return False


def agreed_setting(
    configs: Mapping[str, Mapping],
    section: str,
    key: str,
    default=None,
    normalize: Callable | None = None,
):
    """Return a setting all configurations agree on, or raise if they differ.

    Missing settings take ``default``. With no configuration, return ``default``.

    Examples
    --------
    >>> agreed_setting({'a': {'workflow': {'x': 1}}, 'b': {'workflow': {'x': 1}}}, 'workflow', 'x')
    1
    >>> agreed_setting({}, 'workflow', 'x', 0)
    0

    """
    values = {
        label: config.get(section, {}).get(key, default) for label, config in configs.items()
    }
    if normalize is not None:
        values = {label: normalize(value) for label, value in values.items()}

    distinct = []
    for value in values.values():
        if value not in distinct:
            distinct.append(value)

    if len(distinct) > 1:
        listing = '\n'.join(f'- {label}: {value!r}' for label, value in values.items())
        raise ValueError(
            f'The fMRIPrep configurations of this run disagree on {section}.{key}:\n{listing}'
        )

    return distinct[0] if distinct else default


def _as_names(value) -> tuple[str, ...]:
    """Normalize an ``ignore``/``force`` setting to sorted names."""
    if value is None:
        return ()

    if isinstance(value, str):
        return (value,)

    return tuple(sorted(set(value)))


@dataclasses.dataclass(frozen=True)
class StcDecision:
    """Whether and how fMRIPrep slice-timing corrected a run."""

    #: Whether slice-timing correction was (or is to be) applied
    apply: bool
    #: Reference time of the correction, in seconds (``StartTime`` of the outputs)
    tzero: float | None
    #: Slice onsets to pass to 3dTshift, when applied
    slice_timing: tuple[float, ...] | None
    #: ``'sidecars'``, ``'fmriprep.toml'``, ``'fmriprep defaults'``, ``'force'``
    #: or ``'ignore'``
    source: str


def compute_tzero(slice_timing: Sequence[float], slice_time_ref: float) -> float:
    """Return the reference time fMRIPrep slice-timing corrects to.

    Mirrors ``fmriprep/workflows/bold/stc.py`` (``init_bold_stc_wf``), including its use
    of :func:`numpy.round`, which can differ from Python's :func:`round` at ties.

    Examples
    --------
    >>> compute_tzero([0.0, 0.5, 0.25, 0.75], 0.5)
    0.375
    >>> compute_tzero([0.0, 1.0, 2.0], 0.0)
    0.0
    >>> compute_tzero([0.0, 5.351], 0.5)  # Python's round gives 2.675
    2.676

    """
    import numpy as np

    first, last = min(slice_timing), max(slice_timing)
    return float(np.round(first + slice_time_ref * (last - first), 3))


def resolve_stc(
    raw_metadata: Mapping,
    *,
    preproc_sidecars: Mapping[str, Mapping] | None = None,
    fmriprep_configs: Mapping[str, Mapping] | None = None,
    override: Override = 'auto',
    slice_time_ref: float = 0.5,
) -> StcDecision:
    """Decide whether to slice-timing correct a run before resampling it, as fMRIPrep did.

    With ``override='auto'``, the decision comes from, in order of authority:

    1. The sidecars of the run's preprocessed BOLD series (written by fMRIPrep's
       ``--level full`` only), which must agree on ``SliceTimingCorrected`` and
       ``StartTime``.
    2. fMRIPrep's run configurations: correction was applied iff the raw metadata has
       ``SliceTiming`` and ``'slicetiming'`` is not in ``workflow.ignore``; the
       reference time follows from ``workflow.slice_time_ref``. The configurations
       must agree on both settings.

    When both are available they must agree. When neither is, fMRIPrep's defaults are
    assumed: correction is applied iff the raw metadata has ``SliceTiming``, with the
    reference time from ``slice_time_ref``.

    Parameters
    ----------
    raw_metadata
        Metadata of the raw BOLD series.
    preproc_sidecars
        Parsed sidecars of the run's preprocessed BOLD series, keyed by file name.
    fmriprep_configs
        Parsed fMRIPrep configurations that processed the run
        (see :func:`select_fmriprep_configs`), keyed by file name.
    override
        ``'on'`` (``--force slicetiming``) or ``'off'`` (``--ignore slicetiming``)
        to skip fMRIPrep's records and force the decision.
    slice_time_ref
        Fraction of the slice acquisition range to correct to, with ``override='on'``
        or when fMRIPrep's records are missing.

    Raises
    ------
    ValueError
        If the records disagree, or correction is applied without usable
        ``SliceTiming``.

    """
    if override not in ('auto', 'on', 'off'):
        raise ValueError(f'Unknown slice-timing override: {override!r}')

    slice_timing = raw_metadata.get('SliceTiming') or []
    if override == 'off':
        return StcDecision(apply=False, tzero=None, slice_timing=None, source='ignore')

    if override == 'on':
        _check_slice_timing(slice_timing, 'Slice-timing correction was forced')
        return StcDecision(
            apply=True,
            tzero=compute_tzero(slice_timing, slice_time_ref),
            slice_timing=tuple(slice_timing),
            source='force',
        )

    from_sidecars = _stc_from_sidecars(preproc_sidecars or {})
    from_configs = _stc_from_configs(slice_timing, fmriprep_configs or {})
    if from_sidecars is None and from_configs is None:
        # Neither record exists (e.g., fMRIPrep 23.2.2 wrote no fmriprep.toml):
        # assume fMRIPrep's defaults
        if not slice_timing:
            return StcDecision(
                apply=False,
                tzero=None,
                slice_timing=None,
                source='fmriprep defaults',
            )

        _check_slice_timing(slice_timing, "fMRIPrep's defaults apply slice-timing correction")
        return StcDecision(
            apply=True,
            tzero=compute_tzero(slice_timing, slice_time_ref),
            slice_timing=tuple(slice_timing),
            source='fmriprep defaults',
        )

    if from_sidecars is not None and from_configs is not None:
        same_apply = from_sidecars[0] == from_configs[0]
        same_tzero = (from_sidecars[1] is None and from_configs[1] is None) or (
            from_sidecars[1] is not None
            and from_configs[1] is not None
            and math.isclose(from_sidecars[1], from_configs[1], abs_tol=1e-6)
        )
        if not (same_apply and same_tzero):
            raise ValueError(
                'The preprocessed BOLD sidecars and fmriprep.toml disagree on slice-timing '
                f'correction: sidecars say applied={from_sidecars[0]}, '
                f'StartTime={from_sidecars[1]}; fmriprep.toml implies '
                f'applied={from_configs[0]}, StartTime={from_configs[1]}. '
                'Use --force slicetiming or --ignore slicetiming.'
            )

    apply, tzero = from_sidecars if from_sidecars is not None else from_configs
    source = 'sidecars' if from_sidecars is not None else 'fmriprep.toml'
    if not apply:
        return StcDecision(apply=False, tzero=None, slice_timing=None, source=source)

    _check_slice_timing(slice_timing, f'The {source} record slice-timing correction')
    return StcDecision(
        apply=True,
        tzero=tzero,
        slice_timing=tuple(slice_timing),
        source=source,
    )


def _check_slice_timing(slice_timing: Sequence[float], context: str) -> None:
    if len(slice_timing) < 2:
        raise ValueError(
            f'{context}, but the raw BOLD metadata have '
            f'{"no" if not slice_timing else "a single-value"} SliceTiming.'
        )


def _stc_from_sidecars(sidecars: Mapping[str, Mapping]) -> tuple[bool, float | None] | None:
    records = {
        label: (bool(meta['SliceTimingCorrected']), meta.get('StartTime'))
        for label, meta in sidecars.items()
        if 'SliceTimingCorrected' in meta
    }
    if not records:
        return None

    if len(set(records.values())) > 1:
        listing = '\n'.join(
            f'- {label}: SliceTimingCorrected={applied}, StartTime={tzero}'
            for label, (applied, tzero) in records.items()
        )
        raise ValueError(
            f'The preprocessed BOLD sidecars of this run disagree on slice timing:\n{listing}'
        )

    applied, tzero = next(iter(records.values()))
    if not applied:
        return False, None

    if tzero is None:
        raise ValueError(
            'The preprocessed BOLD sidecars record slice-timing correction without a '
            f'StartTime: {", ".join(records)}'
        )

    return True, float(tzero)


def _stc_from_configs(
    slice_timing: Sequence[float],
    configs: Mapping[str, Mapping],
) -> tuple[bool, float | None] | None:
    if not configs:
        return None

    ignore = agreed_setting(configs, 'workflow', 'ignore', normalize=_as_names)
    if 'slicetiming' in ignore or not slice_timing:
        return False, None

    if len(slice_timing) == 1:
        # fMRIPrep's fit workflow applies STC whenever SliceTiming is non-empty, but its
        # sidecar writer treats a single value as missing; neither is reliable here.
        raise ValueError(
            'The raw BOLD metadata have a single-value SliceTiming, for which fMRIPrep '
            'records slice-timing correction inconsistently. '
            'Use --force slicetiming or --ignore slicetiming.'
        )

    slice_time_ref = agreed_setting(configs, 'workflow', 'slice_time_ref', 0.5)
    return True, compute_tzero(slice_timing, slice_time_ref)


@dataclasses.dataclass(frozen=True)
class DummyScans:
    """The number of initial volumes fMRIPrep treated as non-steady-state."""

    #: Number of volumes
    count: int
    #: ``'fmriprep.toml'``, ``'confounds'`` or ``'detected'``
    source: str


def count_nss_columns(columns: Iterable[str]) -> int:
    """Count fMRIPrep's ``non_steady_state_outlierXX`` confound columns.

    Examples
    --------
    >>> count_nss_columns(['trans_x', 'non_steady_state_outlier00', 'non_steady_state_outlier01'])
    2
    >>> count_nss_columns(['trans_x'])
    0

    """
    return sum(1 for column in columns if _NSS_COLUMN.fullmatch(column))


def resolve_dummy_scans(
    *,
    fmriprep_configs: Mapping[str, Mapping] | None = None,
    confounds_columns: Iterable[str] | None = None,
    detect: Callable[[], int] | None = None,
) -> DummyScans:
    """Resolve the dummy-scan count fMRIPrep used for a run, in this order.

    1. ``workflow.dummy_scans`` of fMRIPrep's configurations, when the user set it.
       The configurations must agree.
    2. The number of ``non_steady_state_outlierXX`` columns in fMRIPrep's confounds.
       ``detect`` is also run, when given, and a different count raises a warning.
    3. The count ``detect`` returns (a reconstruction of fMRIPrep's detection).

    This count is what fMRIPrep passed to slice-timing correction, and is independent of
    the fMRIPost tool's own ``--dummy-scans``.

    Parameters
    ----------
    fmriprep_configs
        Parsed fMRIPrep configurations that processed the run.
    confounds_columns
        Column names of the run's fMRIPrep confounds file, if there is one.
    detect
        Returns the count detected on the raw BOLD series as fMRIPrep would.

    Raises
    ------
    ValueError
        If none of the sources is available, or the configurations disagree.

    """
    if fmriprep_configs:
        user_set = agreed_setting(fmriprep_configs, 'workflow', 'dummy_scans')
        if user_set is not None:
            return DummyScans(count=int(user_set), source='fmriprep.toml')

    if confounds_columns is not None:
        count = count_nss_columns(confounds_columns)
        if detect is not None and (detected := detect()) != count:
            warnings.warn(
                f'fMRIPrep confounds mark {count} non-steady-state volumes, but detection '
                f'on the raw BOLD series finds {detected}. Using {count}.',
                stacklevel=2,
            )

        return DummyScans(count=count, source='confounds')

    if detect is not None:
        return DummyScans(count=int(detect()), source='detected')

    raise ValueError(
        'Cannot determine the number of dummy scans fMRIPrep used: it was not set in '
        'fmriprep.toml, there is no confounds file, and the raw BOLD series is unavailable.'
    )


@dataclasses.dataclass(frozen=True)
class JacobianDecision:
    """Whether to modulate a run's fieldmap correction by the Jacobian determinant."""

    #: Whether to apply Jacobian modulation
    apply: bool
    #: ``'no fieldmap'``, ``'fmriprep.toml'``, ``'estimator'``, ``'fmriprep defaults'``,
    #: ``'force'`` or ``'ignore'``
    source: str


#: sdcflows' estimation method of each fieldmap-sequence suffix
_FMAP_METHODS = {
    'fieldmap': 'MAPPED',
    'phasediff': 'PHASEDIFF',
    'phase1': 'PHASEDIFF',
    'phase2': 'PHASEDIFF',
}
#: Suffixes of the EPI-type images sdcflows estimates PEPOLAR and SyN fieldmaps from
_EPI_SUFFIXES = frozenset({'bold', 'dwi', 'epi', 'sbref', 'asl', 'm0scan'})
_SUFFIX = re.compile(r'_([a-zA-Z0-9]+)\.nii(?:\.gz)?$')
_PART = re.compile(r'(?:^|_)part-([a-zA-Z0-9]+)_')


def fieldmap_method(raw_sources: Iterable[str]) -> str:
    """Infer the sdcflows estimation method of a fieldmap from its ``RawSources``.

    fMRIPrep's fieldmap derivatives do not record how they were estimated, but their
    ``RawSources`` list the raw images the estimator used, without its anatomical images.
    This follows the order in which sdcflows' ``FieldmapEstimation`` classifies its
    sources:

    1. ``MEDIC``: only ``bold``, ``epi`` or ``sbref`` images, with both ``part-mag`` and
       ``part-phase`` images.
    2. ``MAPPED`` (a ``fieldmap`` image) or ``PHASEDIFF`` (``phasediff``, ``phase1`` or
       ``phase2`` images).
    3. ``PEPOLAR``: two or more EPI-type images (``bold``, ``dwi``, ``epi``, ``sbref``,
       ``asl`` or ``m0scan``).
    4. ``ANAT`` (SyN): a single EPI-type image. sdcflows builds every SyN estimator from
       one anatomical image and one EPI target, and leaves the anatomical image out of
       ``RawSources``.

    Parameters
    ----------
    raw_sources
        The fieldmap's ``RawSources``: paths or BIDS URIs of the raw images.

    Returns
    -------
    method
        The name of an sdcflows ``EstimatorType`` member.

    Raises
    ------
    ValueError
        If the sources fit none of the methods.

    Examples
    --------
    >>> fieldmap_method(['sub-01/fmap/sub-01_dir-AP_epi.nii.gz',
    ...                  'sub-01/fmap/sub-01_dir-PA_epi.nii.gz'])
    'PEPOLAR'
    >>> fieldmap_method(['bids::sub-01/func/sub-01_task-rest_sbref.nii.gz'])
    'ANAT'
    >>> fieldmap_method(['sub-01/fmap/sub-01_phasediff.nii.gz',
    ...                  'sub-01/fmap/sub-01_magnitude1.nii.gz'])
    'PHASEDIFF'
    >>> fieldmap_method(['sub-01/fmap/sub-01_fieldmap.nii.gz',
    ...                  'sub-01/fmap/sub-01_magnitude.nii.gz'])
    'MAPPED'
    >>> fieldmap_method(['sub-01_task-rest_echo-1_part-mag_bold.nii.gz',
    ...                  'sub-01_task-rest_echo-1_part-phase_bold.nii.gz',
    ...                  'sub-01_task-rest_echo-2_part-mag_bold.nii.gz',
    ...                  'sub-01_task-rest_echo-2_part-phase_bold.nii.gz'])
    'MEDIC'

    """
    names = [PurePosixPath(str(source).rpartition('::')[-1]).name for source in raw_sources]
    if not names:
        raise ValueError('The fieldmap lists no RawSources.')

    suffixes = []
    for name in names:
        match = _SUFFIX.search(name)
        if match is None:
            raise ValueError(f'Cannot read the suffix of fieldmap source {name}.')

        suffixes.append(match.group(1))

    parts = {match.group(1) for name in names if (match := _PART.search(name))}
    if set(suffixes) <= {'bold', 'epi', 'sbref'} and {'mag', 'phase'} <= parts:
        return 'MEDIC'

    fmap_methods = {_FMAP_METHODS[suffix] for suffix in suffixes if suffix in _FMAP_METHODS}
    if len(fmap_methods) > 1:
        raise ValueError(f'Incompatible fieldmap sources: {", ".join(names)}.')

    if fmap_methods:
        return fmap_methods.pop()

    epis = [suffix for suffix in suffixes if suffix in _EPI_SUFFIXES]
    if len(epis) > 1:
        return 'PEPOLAR'

    if len(epis) == 1:
        return 'ANAT'

    raise ValueError(f'No estimation method fits the fieldmap sources: {", ".join(names)}.')


def resolve_jacobian(
    fmap_id: str | None,
    *,
    estimator_methods: Mapping[str, object] | Callable[[], Mapping[str, object]] | None = None,
    fmriprep_configs: Mapping[str, Mapping] | None = None,
    override: Override = 'auto',
) -> JacobianDecision:
    """Decide whether to apply Jacobian modulation, as fMRIPrep did.

    Mirrors ``_jacobian_for`` in ``fmriprep/workflows/base.py``: without a fieldmap,
    never; if ``fmap-jacobian`` is in fMRIPrep's ``workflow.force``, always; if it is in
    ``workflow.ignore``, never; otherwise only for PEPOLAR estimators. Without any
    fMRIPrep configuration, fMRIPrep's defaults are assumed (neither ``force`` nor
    ``ignore`` lists ``fmap-jacobian``).

    Parameters
    ----------
    fmap_id
        Identifier of the fieldmap applied to the run, if any.
    estimator_methods
        Estimation method of the run's fieldmap, keyed by ``fmap_id``: sdcflows
        ``EstimatorType`` members or their names (see :func:`fieldmap_method`). May be a
        function returning them, called only when the decision depends on them.
    fmriprep_configs
        Parsed fMRIPrep configurations that processed the run.
    override
        ``'on'`` (``--force fmap-jacobian``) or ``'off'`` (``--ignore fmap-jacobian``)
        to skip fMRIPrep's records and force the decision.

    Raises
    ------
    ValueError
        If the configurations disagree, or the method of ``fmap_id`` is unknown.

    """
    if override not in ('auto', 'on', 'off'):
        raise ValueError(f'Unknown Jacobian override: {override!r}')

    if not fmap_id:
        return JacobianDecision(apply=False, source='no fieldmap')

    if override != 'auto':
        return JacobianDecision(
            apply=override == 'on',
            source='force' if override == 'on' else 'ignore',
        )

    if fmriprep_configs:
        if 'fmap-jacobian' in agreed_setting(
            fmriprep_configs,
            'workflow',
            'force',
            normalize=_as_names,
        ):
            return JacobianDecision(apply=True, source='fmriprep.toml')

        if 'fmap-jacobian' in agreed_setting(
            fmriprep_configs,
            'workflow',
            'ignore',
            normalize=_as_names,
        ):
            return JacobianDecision(apply=False, source='fmriprep.toml')

    if callable(estimator_methods):
        estimator_methods = estimator_methods()

    methods = estimator_methods or {}
    if fmap_id not in methods:
        raise ValueError(
            f'The estimation method of fieldmap {fmap_id} is unknown, so whether fMRIPrep '
            'applied Jacobian modulation cannot be decided. '
            'Use --force fmap-jacobian or --ignore fmap-jacobian.'
        )

    method = methods[fmap_id]
    name = getattr(method, 'name', method)
    return JacobianDecision(
        apply=str(name).upper() == 'PEPOLAR',
        source='estimator' if fmriprep_configs else 'fmriprep defaults',
    )
