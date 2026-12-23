"""Find the runs to postprocess, and obtain their BOLD series in every planned space.

Settings that differ between fMRIPost tools, or come from their command line, are
arguments. Messages go to NiPype's ``nipype.workflow`` logger.

.. autofunction:: bold_filters
.. autofunction:: collect_bold_files
.. autofunction:: estimate_datasink_mem_gb
.. autofunction:: init_space_buffers
.. autofunction:: output_shape
.. autofunction:: resolve_generation
.. autofunction:: space_sources
.. autofunction:: warn_or_raise

"""

import dataclasses
import json
import logging
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import yaml
from nipype.pipeline import engine as pe

LOGGER = logging.getLogger('nipype.workflow')


def bold_filters(
    subject_id: str,
    *,
    bids_filters: dict | None = None,
    task_id: str | None = None,
    session_label: Sequence[str] | None = None,
    echo_idx: int | None = None,
) -> dict:
    """Build the BIDS filters that select a subject's BOLD runs.

    ``bids_filters`` (from ``--bids-filter-file``) are combined with the subject and,
    when given, ``task_id`` (from ``--task-id``), ``session_label`` (the labels of
    ``--session-label``) and ``echo_idx`` (from ``--echo-idx``). If both set an entity,
    the command line's value wins, so it can narrow a shared filter file without editing
    it. ``bids_filters`` is not modified.

    Examples
    --------
    >>> bold_filters('01', bids_filters={'run': 1}, task_id='rest')
    {'run': 1, 'subject': '01', 'task': 'rest'}
    >>> bold_filters('01', session_label=['pre', 'post'], echo_idx=2)
    {'subject': '01', 'session': ['pre', 'post'], 'echo': 2}

    """
    filters = {**(bids_filters or {}), 'subject': subject_id}
    options = (
        ('task', '--task-id', task_id or None),
        ('session', '--session-label', list(session_label) if session_label else None),
        ('echo', '--echo-idx', echo_idx),
    )
    for entity, option, value in options:
        if value is None:
            continue

        previous = filters.get(entity)
        if previous is not None and _as_labels(previous) != _as_labels(value):
            LOGGER.warning(
                f'{option} {value!r} overrides the {entity} filter in --bids-filter-file '
                f'({previous!r}).'
            )

        filters[entity] = value

    return filters


def _as_labels(value) -> set[str]:
    """Return the labels of a filter value, which may be one label or a list, to compare."""
    return {str(label) for label in (value if isinstance(value, list) else [value])}


def collect_bold_files(
    subject_id: str,
    *,
    bids_dir: Path,
    processing_space: tuple[str, dict],
    layout=None,
    derivatives: dict | None = None,
    bids_filters: dict | None = None,
    task_id: str | None = None,
    session_label: Sequence[str] | None = None,
    echo_idx: int | None = None,
) -> list[str]:
    """List the BOLD runs of a subject to postprocess.

    In raw+derivatives mode (``derivatives`` given, from ``--derivatives``), there is
    one run per raw BOLD series in ``layout``, and a multi-echo run is listed once, by
    its first echo (see :func:`~fmripost.utils.collect.first_echoes`). In
    derivatives-only mode, there is one run per preprocessed BOLD series in
    ``processing_space``, in the fMRIPrep derivatives at ``bids_dir``. Both are
    restricted by :func:`bold_filters`.

    With ``echo_idx`` (``--echo-idx``), only that echo of each multi-echo run is listed,
    to be processed on its own, and runs without that echo are left out. In
    derivatives-only mode, fMRIPrep must have written the echo's own series.
    """
    from fmripost.utils.collect import collect_runs, first_echoes

    filters = bold_filters(
        subject_id,
        bids_filters=bids_filters,
        task_id=task_id,
        session_label=session_label,
        echo_idx=echo_idx,
    )

    if derivatives:
        LOGGER.info('Raw+derivatives workflow mode enabled')
        bold_files = layout.get(
            return_type='file',
            **{
                **filters,
                'datatype': 'func',
                'part': ['mag', None],
                'suffix': 'bold',
                'extension': ['.nii.gz', '.nii'],
            },
        )
        return first_echoes(bold_files)

    LOGGER.info('Derivatives-only workflow mode enabled')
    return collect_runs(
        subject_id,
        fmriprep_dir=bids_dir,
        processing_space=processing_space,
        filters=filters,
        echo_idx=echo_idx,
    )


def fmriprep_dirs(*, bids_dir: Path, derivatives: dict | None = None) -> list[Path]:
    """Return the fMRIPrep derivatives datasets to collect runs' inputs from.

    These are the ``derivatives`` datasets (from ``--derivatives``) in
    raw+derivatives mode, and ``bids_dir`` in derivatives-only mode.
    """
    if derivatives:
        return [Path(path) for path in derivatives.values()]

    return [Path(bids_dir)]


def init_space_buffers(
    workflow,
    *,
    plan,
    bold_file,
    metadata,
    run_inputs,
    fmriprep_dirs,
    omp_nthreads,
    layout=None,
    force: Iterable[str] = (),
    ignore: Iterable[str] = (),
    slice_time_ref: float = 0.5,
):
    """Add one buffer per planned space, holding its BOLD series.

    Collected spaces get fMRIPrep's files. Generated volumes share one validated,
    slice-timing corrected series, resampled into each space in one step. The echoes of
    a multi-echo run are combined in the BOLD reference, and the combined series is
    resampled into each other space (see :mod:`fmripost.workflows.echoes`). Generated
    surfaces are sampled from the series in the anatomical reference, and a generated
    CIFTI file combines fsLR and MNI152NLin6Asym series (see
    :mod:`fmripost.workflows.surfaces`). ``layout``, ``force``, ``ignore`` and
    ``slice_time_ref`` are passed to :func:`resolve_generation`.

    Returns
    -------
    buffers
        ``IdentityInterface`` nodes keyed by space key. A volume's has ``bold`` and
        ``bold_mask``; a surface's has ``bold_gifti`` (L and R); a CIFTI file's has
        ``bold_cifti`` and ``cifti_metadata``. An internal surface plan that only a
        generated CIFTI file needs has a buffer that nothing fills: the CIFTI file
        samples fsLR itself, as fMRIPrep does.
    generation
        How fMRIPrep's processing was replayed for the spaces generated from the raw
        data, or ``None`` if none was: every space was collected, or made from
        fMRIPrep's outputs in the BOLD reference (``source='boldref'``), whose timing
        fMRIPrep's sidecars describe, as for collected spaces.

    """
    from nipype.interfaces import utility as niu

    from_input = [space_plan.key for space_plan in plan.generated if space_plan.source == 'input']
    if from_input:
        raise ValueError(
            f'{", ".join(from_input)} are made from a series the caller provides '
            "(plan_run(from_boldref=True)); resample it with the tool's own workflow."
        )

    buffers = {}
    for space_plan in plan.spaces:
        buffers[space_plan.key] = pe.Node(
            niu.IdentityInterface(fields=_BUFFER_FIELDS[_buffer_kind(space_plan)]),
            name=f'buffer_{space_slug(space_plan)}',
        )

    collected = [space_plan for space_plan in plan.spaces if space_plan.action == 'collect']
    for space_plan in collected:
        _fill_collected(buffers[space_plan.key], space_plan)

    if collected:
        workflow.__desc__ += (
            'Preprocessed BOLD series were collected from *fMRIPrep* in '
            f'{", ".join(space_plan.key for space_plan in collected)}.\n'
        )

    generation = _connect_volume_spaces(
        workflow,
        plans=[space for space in plan.generated if _buffer_kind(space) == 'volume'],
        buffers=buffers,
        bold_file=bold_file,
        metadata=metadata,
        run_inputs=run_inputs,
        fmriprep_dirs=fmriprep_dirs,
        omp_nthreads=omp_nthreads,
        layout=layout,
        force=force,
        ignore=ignore,
        slice_time_ref=slice_time_ref,
    )
    _connect_surface_spaces(
        workflow,
        run_plan=plan,
        buffers=buffers,
        bold_file=bold_file,
        metadata=metadata,
        run_inputs=run_inputs,
        omp_nthreads=omp_nthreads,
    )
    return buffers, generation


#: The fields of each kind of buffer
_BUFFER_FIELDS = {
    'volume': ['bold', 'bold_mask'],
    'surface': ['bold_gifti'],
    'cifti': ['bold_cifti', 'cifti_metadata'],
}


def _buffer_kind(space_plan) -> str:
    return space_plan.kind if space_plan.kind in ('surface', 'cifti') else 'volume'


def _fill_collected(buffer, space_plan) -> None:
    """Set a buffer's fields to fMRIPrep's files of a collected space."""
    kind = _buffer_kind(space_plan)
    if kind == 'surface':
        buffer.inputs.bold_gifti = [space_plan.bold['L'], space_plan.bold['R']]
    elif kind == 'cifti':
        buffer.inputs.bold_cifti = space_plan.bold
        sidecar = Path(str(space_plan.bold).replace('.dtseries.nii', '.json'))
        if sidecar.is_file():
            buffer.inputs.cifti_metadata = str(sidecar)
    else:
        buffer.inputs.bold = space_plan.bold
        buffer.inputs.bold_mask = space_plan.mask


def _connect_volume_spaces(
    workflow,
    *,
    plans,
    buffers,
    bold_file,
    metadata,
    run_inputs,
    fmriprep_dirs,
    omp_nthreads,
    layout,
    force,
    ignore,
    slice_time_ref,
):
    """Generate the volume spaces, by their sources; return the :class:`Generation`."""
    from fmripost.workflows.resampling import init_bold_minimal_wf

    single = [space_plan for space_plan in plans if space_plan.source == 'single']
    from_echoes = [space_plan for space_plan in plans if space_plan.source == 'echoes']
    from_boldref = [space_plan for space_plan in plans if space_plan.source == 'boldref']
    if from_boldref:
        _connect_boldref_spaces(
            workflow,
            plans=from_boldref,
            buffers=buffers,
            run_inputs=run_inputs,
            omp_nthreads=omp_nthreads,
        )

    if not (single or from_echoes):
        # Made from fMRIPrep's outputs in the BOLD reference, which fMRIPrep already
        # processed: nothing from the raw data is replayed
        return None

    generation = resolve_generation(
        bold_file=bold_file,
        metadata=metadata,
        run_inputs=run_inputs,
        fmriprep_dirs=fmriprep_dirs,
        layout=layout,
        force=force,
        ignore=ignore,
        slice_time_ref=slice_time_ref,
    )
    if from_echoes:
        _connect_echo_spaces(
            workflow,
            plans=from_echoes,
            buffers=buffers,
            generation=generation,
            metadata=metadata,
            run_inputs=run_inputs,
            omp_nthreads=omp_nthreads,
        )

    if not single:
        return generation

    bold_minimal_wf = init_bold_minimal_wf(
        bold_file=bold_file,
        metadata=metadata,
        stc=generation.stc,
        stc_skip_vols=generation.stc_skip_vols,
    )
    absorb_desc(workflow, bold_minimal_wf)
    for space_plan in single:
        bold_resample_wf = init_generate_wf(
            plan=space_plan,
            generation=generation,
            bold_file=bold_file,
            metadata=metadata,
            run_inputs=run_inputs,
            omp_nthreads=omp_nthreads,
        )
        absorb_desc(workflow, bold_resample_wf)
        workflow.connect([
            (bold_minimal_wf, bold_resample_wf, [
                ('outputnode.bold_minimal', 'inputnode.bold_minimal'),
            ]),
            (bold_resample_wf, buffers[space_plan.key], [
                ('outputnode.bold', 'bold'),
                ('outputnode.bold_mask', 'bold_mask'),
            ]),
        ])  # fmt:skip

    return generation


def _connect_surface_spaces(
    workflow,
    *,
    run_plan,
    buffers,
    bold_file,
    metadata,
    run_inputs,
    omp_nthreads,
):
    """Generate the surface spaces and the CIFTI file from their sources' buffers.

    Plans are connected in dependency order (:meth:`~.RunPlan.topological`). An
    internal surface plan is not generated: only a generated CIFTI file adds one, and
    the CIFTI file samples fsLR itself.
    """
    from fmripost.workflows.surfaces import init_bold_cifti_wf, init_bold_surface_wf

    plans = {space_plan.key: space_plan for space_plan in run_plan.spaces}
    generated = [
        space_plan
        for space_plan in run_plan.topological()
        if space_plan.action == 'generate' and space_plan.kind in ('surface', 'cifti')
    ]
    if not generated:
        return

    mem_gb = _series_gb(bold_file)
    for space_plan in generated:
        if space_plan.kind == 'surface':
            if space_plan.internal:
                continue

            [anat_key] = space_plan.depends_on
            surface_wf = init_bold_surface_wf(
                plan=space_plan,
                run_inputs=run_inputs,
                omp_nthreads=omp_nthreads,
                mem_gb=mem_gb,
            )
            absorb_desc(workflow, surface_wf)
            workflow.connect([
                (buffers[anat_key], surface_wf, [('bold', 'inputnode.bold_anat')]),
                (surface_wf, buffers[space_plan.key], [('outputnode.bold_gifti', 'bold_gifti')]),
            ])  # fmt:skip
            continue

        surface_key, volume_key = space_plan.depends_on
        surface_plan = plans[surface_key]
        cifti_wf = init_bold_cifti_wf(
            plan=space_plan,
            surface_plan=surface_plan,
            run_inputs=run_inputs,
            repetition_time=metadata['RepetitionTime'],
            omp_nthreads=omp_nthreads,
            mem_gb=mem_gb,
        )
        absorb_desc(workflow, cifti_wf)
        workflow.connect([
            (buffers[volume_key], cifti_wf, [('bold', 'inputnode.bold_std')]),
            (cifti_wf, buffers[space_plan.key], [
                ('outputnode.bold_cifti', 'bold_cifti'),
                ('outputnode.cifti_metadata', 'cifti_metadata'),
            ]),
        ])  # fmt:skip
        if surface_plan.action == 'collect':
            workflow.connect([
                (buffers[surface_key], cifti_wf, [('bold_gifti', 'inputnode.bold_fsLR')]),
            ])  # fmt:skip
        else:
            [anat_key] = surface_plan.depends_on
            workflow.connect([(buffers[anat_key], cifti_wf, [('bold', 'inputnode.bold_anat')])])


def _series_gb(bold_file) -> float:
    """Size of a BOLD series as float32, in GB, as fMRIPrep estimates it."""
    import nibabel as nb
    import numpy as np

    return 4 * float(np.prod(nb.load(bold_file).shape)) / 1024**3


def _connect_echo_spaces(
    workflow,
    *,
    plans,
    buffers,
    generation,
    metadata,
    run_inputs,
    omp_nthreads,
):
    """Generate multi-echo spaces from the raw echoes (``source='echoes'``).

    As fMRIPrep does: each echo is validated and slice-timing corrected, and resampled to
    the BOLD reference in one step; the echoes are combined there with fMRIPrep's
    weights; and the combined series is resampled to every other space with the
    coregistration and the chain to it. The BOLD reference is made whether or not it is
    one of ``plans``.
    """
    import nibabel as nb
    from nipype.interfaces import utility as niu

    from fmripost.interfaces.echoes import check_echo_weights, read_echo_time
    from fmripost.interfaces.nipost import estimate_resample_mem_gb
    from fmripost.utils.planning import SpacePlan
    from fmripost.workflows.echoes import (
        _combine_mem_gb,
        init_boldref_resample_wf,
        init_echo_combine_wf,
    )
    from fmripost.workflows.resampling import get_target_grid, init_bold_minimal_wf

    echoes = list(run_inputs.raw_echoes)
    volumes = check_echo_weights(
        run_inputs.echo_weights,
        [read_echo_time(echo) for echo in echoes],
    )
    func_plan = next(
        (space_plan for space_plan in plans if space_plan.kind == 'func'),
        SpacePlan('func', {}, 'generate', 'func', internal=True, source='echoes'),
    )
    func_target = get_target_grid(func_plan, run_inputs)
    merge = pe.Node(niu.Merge(len(echoes)), name='merge_echoes_func')
    echo_wfs = []
    for index, echo in enumerate(echoes, start=1):
        minimal_wf = init_bold_minimal_wf(
            bold_file=echo,
            metadata=metadata,
            stc=generation.stc,
            stc_skip_vols=generation.stc_skip_vols,
            name=f'bold_minimal_echo{index}_wf',
        )
        echo_wf = init_generate_wf(
            plan=func_plan,
            generation=generation,
            bold_file=echo,
            metadata=metadata,
            run_inputs=run_inputs,
            omp_nthreads=omp_nthreads,
            name=f'bold_func_echo{index}_wf',
        )
        echo_wfs.append(echo_wf)
        workflow.connect([
            (minimal_wf, echo_wf, [('outputnode.bold_minimal', 'inputnode.bold_minimal')]),
            (echo_wf, merge, [('outputnode.bold', f'in{index}')]),
        ])  # fmt:skip
        # Every echo is processed alike: describe the first one only
        if index == 1:
            absorb_desc(workflow, minimal_wf)
            absorb_desc(workflow, echo_wf)
        else:
            minimal_wf.__desc__ = ''
            echo_wf.__desc__ = ''

    combine_wf = init_echo_combine_wf(
        n_echoes=len(echoes),
        weights_file=run_inputs.echo_weights,
        weight_volumes=volumes,
        run_inputs=run_inputs,
        plan=func_plan,
        target=func_target,
        mem_gb=_combine_mem_gb(
            (*target_shape(func_target, run_inputs.boldrefs.get('run')), _nvols(echoes[0]))
        ),
        name='echo_combine_func_wf',
    )
    absorb_desc(workflow, combine_wf)
    workflow.connect([
        (merge, combine_wf, [('out', 'inputnode.echo_bold')]),
        (echo_wfs[0], combine_wf, [('outputnode.bold_mask', 'inputnode.bold_mask')]),
    ])  # fmt:skip

    for space_plan in plans:
        if space_plan.kind == 'func':
            workflow.connect([
                (combine_wf, buffers[space_plan.key], [
                    ('outputnode.bold', 'bold'),
                    ('outputnode.bold_mask', 'bold_mask'),
                ]),
            ])  # fmt:skip
            continue

        target = get_target_grid(space_plan, run_inputs)
        resample_wf = init_boldref_resample_wf(
            run_inputs=run_inputs,
            plan=space_plan,
            target=target,
            omp_nthreads=omp_nthreads,
            mem_gb=estimate_resample_mem_gb(
                (*nb.load(run_inputs.boldrefs['run']).shape[:3], _nvols(echoes[0])),
                target_shape(target, run_inputs.boldrefs.get('run')),
            ),
            name=f'boldref_{space_slug(space_plan)}_wf',
        )
        absorb_desc(workflow, resample_wf)
        workflow.connect([
            (combine_wf, resample_wf, [('outputnode.bold', 'inputnode.bold_boldref')]),
            (resample_wf, buffers[space_plan.key], [
                ('outputnode.bold', 'bold'),
                ('outputnode.bold_mask', 'bold_mask'),
            ]),
        ])  # fmt:skip


def _connect_boldref_spaces(workflow, *, plans, buffers, run_inputs, omp_nthreads):
    """Generate multi-echo spaces from the BOLD reference (``source='boldref'``).

    fMRIPrep's combined series there is resampled to each space, or, without one, its
    echoes are combined there with its weights first.
    """
    import nibabel as nb

    from fmripost.interfaces.echoes import check_echo_weights, read_echo_time
    from fmripost.interfaces.nipost import estimate_resample_mem_gb
    from fmripost.workflows.echoes import init_boldref_combine_wf, init_boldref_resample_wf
    from fmripost.workflows.resampling import get_target_grid

    combine_wf = None
    if any(space_plan.boldref_bold is None for space_plan in plans):
        echoes = list(run_inputs.echoes)
        combine_wf = init_boldref_combine_wf(
            echoes=echoes,
            weights_file=run_inputs.echo_weights,
            weight_volumes=check_echo_weights(
                run_inputs.echo_weights,
                [read_echo_time(echo) for echo in echoes],
            ),
        )
        absorb_desc(workflow, combine_wf)

    for space_plan in plans:
        target = get_target_grid(space_plan, run_inputs)
        source = space_plan.boldref_bold or run_inputs.echoes[0]
        resample_wf = init_boldref_resample_wf(
            run_inputs=run_inputs,
            plan=space_plan,
            target=target,
            omp_nthreads=omp_nthreads,
            mem_gb=estimate_resample_mem_gb(
                nb.load(source).shape,
                target_shape(target, run_inputs.boldrefs.get('run')),
            ),
            name=f'boldref_{space_slug(space_plan)}_wf',
        )
        absorb_desc(workflow, resample_wf)
        if space_plan.boldref_bold:
            resample_wf.inputs.inputnode.bold_boldref = space_plan.boldref_bold
        else:
            workflow.connect([
                (combine_wf, resample_wf, [('outputnode.bold', 'inputnode.bold_boldref')]),
            ])  # fmt:skip

        workflow.connect([
            (resample_wf, buffers[space_plan.key], [
                ('outputnode.bold', 'bold'),
                ('outputnode.bold_mask', 'bold_mask'),
            ]),
        ])  # fmt:skip


def _nvols(bold_file) -> int:
    import nibabel as nb

    shape = nb.load(bold_file).shape
    return int(shape[3]) if len(shape) > 3 else 1


@dataclasses.dataclass(frozen=True)
class Generation:
    """How fMRIPrep processed a run, to replay when generating its output spaces."""

    #: Slice-timing decision (:class:`~fmripost.utils.planning.StcDecision`)
    stc: object
    stc_skip_vols: int | None
    jacobian: bool
    fallback_trt: float | str | None
    #: Where the Jacobian decision came from
    jacobian_source: str = 'no fieldmap'


def resolve_generation(
    *,
    bold_file,
    metadata,
    run_inputs,
    fmriprep_dirs,
    layout=None,
    force: Iterable[str] = (),
    ignore: Iterable[str] = (),
    slice_time_ref: float = 0.5,
) -> Generation:
    """Resolve how fMRIPrep processed a run, from its records, --force and --ignore.

    Parameters
    ----------
    layout
        Not used since fmripost 0.2: the fieldmap's estimation method is inferred from
        its derivatives. Accepted so that existing callers keep working.
    force, ignore
        The tool's ``--force`` and ``--ignore`` selections.
    slice_time_ref
        The tool's ``--slice-time-ref``, used when fMRIPrep's records don't say.
    """
    from functools import partial

    from fmripost.utils import fmriprep_records as records
    from fmripost.utils.planning import (
        agreed_setting,
        override_from,
        resolve_dummy_scans,
        resolve_jacobian,
        resolve_stc,
    )

    configs = records.find_fmriprep_configs(fmriprep_dirs, run_inputs.entities)
    log = LOGGER
    log.info(
        f'fMRIPrep configurations of {Path(bold_file).name}: {", ".join(configs) or "none found"}'
    )

    stc = resolve_stc(
        metadata,
        preproc_sidecars=records.load_sidecars(run_inputs.preproc_sidecars),
        fmriprep_configs=configs,
        override=override_from('slicetiming', force=force, ignore=ignore),
        slice_time_ref=slice_time_ref,
    )
    (log.warning if stc.source == 'fmriprep defaults' else log.info)(
        f'Slice-timing correction ({stc.source}): '
        f'{f"tzero={stc.tzero}s" if stc.apply else "not applied"}'
    )

    stc_skip_vols = None
    if stc.apply:
        # Detection reads the whole series, so only run it when no record exists
        dummy = resolve_dummy_scans(
            fmriprep_configs=configs,
            confounds_columns=records.read_confounds_columns(run_inputs.confounds),
            detect=None
            if run_inputs.confounds
            else partial(records.detect_dummy_scans, bold_file),
        )
        stc_skip_vols = dummy.count
        log.info(f'Dummy scans skipped by slice-timing correction ({dummy.source}): {dummy.count}')

    jacobian = resolve_jacobian(
        run_inputs.fmap_id,
        estimator_methods=partial(estimator_methods, run_inputs=run_inputs),
        fmriprep_configs=configs,
        override=override_from('fmap-jacobian', force=force, ignore=ignore),
    )
    (log.warning if jacobian.source == 'fmriprep defaults' else log.info)(
        f'Jacobian modulation ({jacobian.source}): {jacobian.apply}'
    )

    return Generation(
        stc=stc,
        stc_skip_vols=stc_skip_vols,
        jacobian=jacobian.apply,
        fallback_trt=agreed_setting(configs, 'workflow', 'fallback_total_readout_time'),
        jacobian_source=jacobian.source,
    )


def init_generate_wf(
    *,
    plan,
    generation,
    bold_file,
    metadata,
    run_inputs,
    omp_nthreads,
    name=None,
):
    """Build the workflow that resamples the raw BOLD series into one space."""
    import nibabel as nb

    from fmripost.interfaces.nipost import estimate_resample_mem_gb
    from fmripost.workflows.resampling import get_target_grid, init_bold_resample_wf

    target = get_target_grid(plan, run_inputs)
    mem_gb = estimate_resample_mem_gb(
        nb.load(bold_file).shape,
        target_shape(target, run_inputs.boldrefs.get('run')),
        fieldmap=bool(run_inputs.fmap_id),
        jacobian=generation.jacobian,
    )
    return init_bold_resample_wf(
        metadata=metadata,
        run_inputs=run_inputs,
        plan=plan,
        target=target,
        jacobian=generation.jacobian,
        fallback_trt=generation.fallback_trt,
        omp_nthreads=omp_nthreads,
        mem_gb=mem_gb,
        name=name or f'bold_{space_slug(plan)}_wf',
    )


def target_shape(target, boldref=None):
    """Return the shape of a target grid, or an upper bound for a native-resolution one.

    A native-resolution grid covers the extent of ``target.fixed_image`` at the voxel
    size of ``boldref``. Its bound is the world-space bounding box of the image, which
    contains the image even when it is oblique, plus one voxel per axis; clipping to
    ``target.fov_mask`` can only make the grid smaller.
    """
    import itertools

    import nibabel as nb
    import numpy as np

    fixed = nb.load(target.fixed_image)
    if not target.keep_native:
        return tuple(int(size) for size in fixed.shape[:3])

    # Outer corners of the corner voxels, in world coordinates
    edges = [(-0.5, size - 0.5) for size in fixed.shape[:3]]
    corners = np.array([[*corner, 1.0] for corner in itertools.product(*edges)])
    world = (fixed.affine @ corners.T)[:3]
    extent = world.max(axis=1) - world.min(axis=1)
    zooms = np.array(nb.load(boldref).header.get_zooms()[:3])
    return tuple(int(size) + 1 for size in np.ceil(extent / zooms))


def output_shape(plan, run_inputs, n_volumes: int = 1) -> tuple[int, ...] | None:
    """Return the shape of a series (or a map) in an output space.

    For :func:`estimate_datasink_mem_gb`: the grid of a volume space, or the vertices of
    the larger hemisphere of a surface space, and the number of volumes. ``None`` for
    CIFTI files, which datasinks copy without reading.
    """
    import nibabel as nb

    from fmripost.workflows.resampling import get_target_grid

    if plan.kind == 'cifti':
        return None

    if plan.kind == 'surface':
        if plan.action == 'collect':
            files = plan.bold
        else:
            files = plan.template_files.get('sphere') or run_inputs.surfaces['midthickness']

        return (max(_n_vertices(path) for path in files.values()), n_volumes)

    if plan.action == 'collect':
        grid = nb.load(plan.bold).shape
    else:
        target = get_target_grid(plan, run_inputs)
        grid = target_shape(target, run_inputs.boldrefs.get('run'))

    return (*(int(size) for size in grid[:3]), n_volumes)


def _n_vertices(gifti_file) -> int:
    """Read the number of vertices of a GIFTI file from its first data array's attributes.

    Without parsing the file, which may hold a long series.
    """
    head = b''
    with open(gifti_file, 'rb') as fobj:
        while chunk := fobj.read(65536):
            head += chunk
            if match := re.search(rb'\bDim0="(\d+)"', head):
                return int(match.group(1))

    raise ValueError(f'{gifti_file} has no data array.')


def estimate_datasink_mem_gb(shape: Iterable[int] | None = None) -> float:
    """Estimate the peak memory, in GB, of writing out one derivative.

    A datasink takes what Python and its imports do, plus the file it reads whole:

    - a NIfTI file, whose header it corrects: ``shape`` is that of the whole image
      (see :func:`output_shape`);
    - a GIFTI file, one hemisphere at a time: ``shape`` is ``(n_vertices, n_volumes)``.

    It copies CIFTI files, figures and tables without holding them (no ``shape``).
    Data are taken to be float32. Without an estimate, *Nipype* assumes 0.2 GB for any
    node, and runs as many at once as there are processors.

    Examples
    --------
    >>> round(estimate_datasink_mem_gb((110, 110, 72, 243)), 2)
    0.99
    >>> round(estimate_datasink_mem_gb((32492, 243)), 2)
    0.23
    >>> estimate_datasink_mem_gb()
    0.2

    """
    import math

    base = 0.2
    if shape is None:
        return base

    return base + 4 * math.prod(int(size) for size in shape) / 1024**3


def space_sources(space_plan, *, bold_file, run_inputs, run_plan=None):
    """Return the files the BOLD series and brain mask of one space come from.

    A collected series comes from fMRIPrep's series and mask in that space. A
    generated series comes from the raw series, fMRIPrep's mask of the BOLD reference,
    and every transform applied to them. A generated multi-echo series comes from every
    raw echo and fMRIPrep's echo-combination weights (``source='echoes'``), or from
    fMRIPrep's combined series or echoes and weights in the BOLD reference
    (``source='boldref'``).

    A generated surface or CIFTI file comes from fMRIPrep's surfaces, spheres and masks
    and TemplateFlow's files it was sampled with, and from the plans it depends on,
    whose sources are listed too when ``run_plan`` is given.
    """
    if space_plan.action == 'collect':
        if space_plan.kind == 'cifti':
            return [space_plan.bold]

        if space_plan.kind == 'surface':
            return [space_plan.bold['L'], space_plan.bold['R']]

        # The series is masked, and reconstructed, with its mask
        return [space_plan.bold, space_plan.mask]

    if space_plan.kind in ('surface', 'cifti'):
        return _surface_sources(space_plan, bold_file, run_inputs, run_plan)

    static = []
    if space_plan.kind != 'func':
        static = list(run_inputs.coreg_chain or ()) + list(space_plan.anat_chain[0])

    if space_plan.source == 'boldref':
        if space_plan.boldref_bold:
            sources = [space_plan.boldref_bold]
        else:
            sources = [*run_inputs.echoes, run_inputs.echo_weights]

        return [*sources, run_inputs.bold_mask, *static]

    # fMRIPrep's boldref mask is resampled into each space
    sources = [bold_file]
    if space_plan.source == 'echoes':
        sources = [*run_inputs.raw_echoes, run_inputs.echo_weights]

    sources += [run_inputs.bold_mask, run_inputs.hmc, *static]
    if run_inputs.fmap_id:
        from fmripost.workflows.resampling import _listify

        sources += [run_inputs.run2fmap, *_listify(run_inputs.fieldmap['coeffs'])]

    return sources


def _surface_sources(space_plan, bold_file, run_inputs, run_plan):
    """The sources of a generated surface or CIFTI file (see :func:`space_sources`)."""
    plans = {plan.key: plan for plan in run_plan.spaces} if run_plan else {}
    surface_plan = space_plan
    if space_plan.kind == 'cifti':
        surface_plan = plans.get(space_plan.depends_on[0])

    sources = []
    for key in space_plan.depends_on:
        if key in plans:
            sources += space_sources(
                plans[key],
                bold_file=bold_file,
                run_inputs=run_inputs,
                run_plan=run_plan,
            )

    def pair(files):
        return [files['L'], files['R']] if files else []

    surfaces = run_inputs.surfaces
    if surface_plan is not None and surface_plan.action == 'generate':
        for name in ('white', 'pial', 'midthickness'):
            sources += pair(surfaces.get(name))

        if surface_plan.subject_sphere:
            sources += pair(surfaces['spheres'][surface_plan.subject_sphere])

        sources += pair(surface_plan.template_files.get('sphere'))
        sources += pair(surface_plan.resampled_midthickness)
        if surface_plan.goodvoxels_mask:
            sources.append(surface_plan.goodvoxels_mask)

    if space_plan.kind == 'cifti':
        if surface_plan is not None and surface_plan.action == 'generate':
            sources += pair(surfaces.get('cortex_mask'))

        sources += [*pair(space_plan.template_files['dparc']), space_plan.template_files['dseg']]

    return list(dict.fromkeys(str(source) for source in sources))


def space_slug(plan):
    """Return a node-name-safe label of a space, e.g. ``MNI152NLin6Asym_res_2``."""
    return re.sub(r'[^0-9a-zA-Z]+', '_', plan.key).strip('_')


def absorb_desc(workflow, child):
    """Move a nested workflow's boilerplate into its parent's, in order.

    The citation boilerplate also visits nested workflows, so the text is cleared
    from ``child`` to be written once.
    """
    workflow.__desc__ = (workflow.__desc__ or '') + (child.__desc__ or '')
    child.__desc__ = ''


def estimator_methods(*, run_inputs, bold_file=None, configs=None, layout=None):
    """Infer the estimation method of the fieldmap fMRIPrep applied to a run.

    Reads the ``RawSources`` of the run's fieldmap derivatives and classifies them with
    :func:`~fmripost.utils.planning.fieldmap_method`.

    Parameters
    ----------
    run_inputs
        The run's collected derivatives.
    bold_file, configs, layout
        Not used since fmripost 0.2. Accepted so that existing callers keep working.

    Returns
    -------
    methods
        ``{fmap_id: method}``, or an empty dictionary if the derivatives list no
        ``RawSources``.
    """
    from fmripost.utils.planning import fieldmap_method

    images = []
    for value in run_inputs.fieldmap.values():
        images += value if isinstance(value, list | tuple) else [value]

    # RawSources of every derivative of the fieldmap (they share the estimator)
    raw_sources = set()
    for image in images:
        sidecar = Path(str(image).removesuffix('.gz').removesuffix('.nii') + '.json')
        if sidecar.exists():
            raw_sources.update(json.loads(sidecar.read_text()).get('RawSources', []))

    if not raw_sources:
        return {}

    return {run_inputs.fmap_id: fieldmap_method(sorted(raw_sources))}


def log_run_inputs(run_inputs, *, output_dir: Path, run_uuid: str):
    """Log the derivatives collected for a run, and save them in the log directory.

    They are saved in ``<output_dir>/sub-<label>/log/<run_uuid>``.
    """
    collected = run_inputs.as_dict()
    LOGGER.info(
        f'Collected run data for {Path(run_inputs.bold_file).name}:\n'
        f'{yaml.dump(collected, default_flow_style=False, indent=4)}'
    )

    log_dir = Path(output_dir) / f'sub-{run_inputs.entities["subject"]}' / 'log' / run_uuid
    log_dir.mkdir(exist_ok=True, parents=True)
    out_file = log_dir / f'{_get_wf_name(run_inputs.bold_file, "run_inputs")}.json'
    out_file.write_text(json.dumps(collected, indent=2, sort_keys=True))


def get_nss(confounds_file):
    """Get number of non-steady state volumes."""
    import numpy as np
    import pandas as pd

    df = pd.read_table(confounds_file)

    nss_cols = [c for c in df.columns if c.startswith('non_steady_state_outlier')]

    dummy_scans = 0
    if nss_cols:
        initial_volumes_df = df[nss_cols]
        dummy_scans = np.any(initial_volumes_df.to_numpy(), axis=1)
        dummy_scans = np.where(dummy_scans)[0]

        # reasonably assumes all NSS volumes are contiguous
        dummy_scans = int(dummy_scans[-1] + 1)

    return dummy_scans


def clean_datasinks(
    workflow: pe.Workflow,
    source_file: str | None = None,
    *,
    output_dir: Path,
) -> pe.Workflow:
    """Overwrite attributes of DataSinks.

    Every DataSink writes to ``output_dir``, without smriprep's
    ``out_path_base``. With ``source_file``, it also names the outputs, and
    reportlets go to ``figures``.
    """
    for node in workflow.list_node_names():
        node_name = node.split('.')[-1]
        if not node_name.startswith('ds_'):
            continue

        workflow.get_node(node).interface.out_path_base = ''
        workflow.get_node(node).inputs.base_directory = str(output_dir)
        if source_file is None:
            continue

        workflow.get_node(node).inputs.source_file = source_file
        if node_name.startswith('ds_report_'):
            workflow.get_node(node).inputs.datatype = 'figures'

    return workflow


def warn_or_raise(message: str, *, error: bool = False) -> None:
    """Log a failed check as a warning, or raise it as an error.

    ``error`` is the tool's ``--error-on-warnings``.
    """
    if error:
        raise RuntimeError(f'{message} (raised because of --error-on-warnings)')

    LOGGER.warning(message)


def _get_wf_name(bold_fname, prefix):
    """Derive the workflow name for supplied BOLD file.

    >>> _get_wf_name("/completely/made/up/path/sub-01_task-nback_bold.nii.gz", "template")
    'template_task_nback_wf'
    >>> _get_wf_name(
    ...     "/completely/made/up/path/sub-01_task-nback_run-01_echo-1_bold.nii.gz",
    ...     "preproc",
    ... )
    'preproc_task_nback_run_01_echo_1_wf'

    """
    from nipype.utils.filemanip import split_filename

    fname = split_filename(bold_fname)[1]
    fname_nosub = '_'.join(fname.split('_')[1:-1])
    return f'{prefix}_{fname_nosub.replace("-", "_")}_wf'
