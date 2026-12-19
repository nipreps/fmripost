"""Write a 3D or 4D map in every output space of a run.

A tool's derived maps (delays, T2*, component maps, Chimap, ...) are made in one space,
usually the BOLD reference, and written in every output space with
:func:`init_map_to_spaces_wf`. The spaces are planned with
``plan_run(..., from_boldref=True)``: every space is generated from the map, and
nothing fMRIPrep wrote is collected.

- **Volumes:** the map is resampled in one step, with the transforms from its space to
  the target (:func:`map_chain`).
- **Surfaces** (continuous maps only): the map is resampled to the anatomical
  reference, then sampled onto the surfaces as BOLD series are
  (:func:`~fmripost.workflows.surfaces.init_bold_surface_wf`).
- **CIFTI** (continuous maps only): a dense scalar file of the map on fsLR and on the
  HCP atlas's grid (:func:`~fmripost.workflows.surfaces.init_bold_cifti_wf`).

Labels and masks are written only to volumes: sampling onto surfaces averages within
the ribbon and over vertex areas, which would turn labels into fractions.

.. autofunction:: init_map_to_spaces_wf
.. autofunction:: map_chain
.. autofunction:: map_output_plans

"""

from __future__ import annotations

import logging

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from fmripost.utils.collect import RunInputs
from fmripost.utils.planning import RunPlan, SpacePlan, _chain_target, find_anat_chain

LOGGER = logging.getLogger('nipype.workflow')

#: The space of a map in the run's BOLD reference
FUNC = 'func'


def map_chain(
    run_inputs: RunInputs,
    source: str,
    plan: SpacePlan,
) -> tuple[list[str], list[bool]]:
    """Return the transforms from a map's space to a planned space, and which are inverted.

    nipost's convention is followed: ``from-X_to-Y`` maps an image in ``X`` onto ``Y``,
    so the chain starts in the map's space.

    - From the BOLD reference: the forward coregistration, then the chain to the
      target (planned in ``plan``, or searched for).
    - To the BOLD reference: the chain to where the coregistration ends, then the
      coregistration, inverted.
    - Between template and anatomical spaces: the chain between them, from fMRIPrep's
      transforms and TemplateFlow's (see
      :func:`~fmripost.utils.planning.find_anat_chain`). A ``.h5`` transform can't be
      inverted, so going from a template to the anatomical reference needs fMRIPrep's
      reverse file.

    Parameters
    ----------
    run_inputs
        The run's collected derivatives.
    source
        The map's space: ``'func'`` (the BOLD reference), an anatomical space
        (``anat``, ``T1w``, ``T2w``), or a template, as
        :func:`~fmripost.utils.collect.template_key` writes it.
    plan
        The space to write the map in.

    Raises
    ------
    ValueError
        If no chain reaches the target.

    """
    coreg = list(run_inputs.coreg_chain or ())
    if plan.kind == 'func':
        if source == FUNC:
            return [], []

        if not coreg:
            raise ValueError(f'No coregistration transforms to bring the {source} map to func.')

        chain, inverse = find_anat_chain(run_inputs, run_inputs.coreg_target, source=source)
        return [*chain, *reversed(coreg)], [*inverse, *([True] * len(coreg))]

    target = _chain_target(run_inputs, plan.space, plan.spec, plan.kind)
    if target is None:
        raise ValueError(f'No transform chain can reach {plan.key}.')

    if source != FUNC:
        chain, inverse = find_anat_chain(run_inputs, target, source=source)
        return list(chain), list(inverse)

    if not coreg:
        raise ValueError(f'No coregistration transforms to bring the func map to {plan.key}.')

    chain, inverse = plan.anat_chain if plan.action == 'generate' else ((), ())
    if not chain and plan.action != 'generate':
        chain, inverse = find_anat_chain(run_inputs, target)

    return coreg + list(chain), [False] * len(coreg) + list(inverse)


def map_output_plans(run_plan: RunPlan, *, labels: bool) -> tuple[SpacePlan, ...]:
    """Return the output plans a map is written in: all of them, or the volumes for labels."""
    return tuple(
        plan for plan in run_plan.outputs if not labels or plan.kind not in ('surface', 'cifti')
    )


def init_map_to_spaces_wf(
    *,
    run_plan: RunPlan,
    run_inputs: RunInputs,
    order: int,
    output_dtype: str,
    source: str = FUNC,
    data: str = 'map',
    omp_nthreads: int = 1,
    mem_gb: float = 1.0,
    name: str = 'map_to_spaces_wf',
):
    """Write a 3D or 4D map in every output space of a run.

    ``order`` and ``output_dtype`` have no defaults, because nipost's defaults
    (``uint8``, rounded) would ruin continuous maps:

    ========================================  =========  =================
    Map                                       ``order``  ``output_dtype``
    ========================================  =========  =================
    Continuous (delays, T2*, component maps)  1          ``float32``
    Labels and masks                          0          an integer type
    ========================================  =========  =================

    A map with ``order=0`` is a label map, written only to volumes; the surface and
    CIFTI spaces it skips are logged at INFO.

    Parameters
    ----------
    run_plan
        The run's spaces, planned with ``plan_run(..., from_boldref=True)``.
    run_inputs
        The run's collected derivatives.
    order
        Interpolation order of the resampling to volumes.
    output_dtype
        Data type of the map in volumes.
    source
        The map's space (see :func:`map_chain`); the BOLD reference by default.
    data
        What the map is, for the methods text (e.g., ``'delay map'``).
    mem_gb
        Size of the map, in GB.

    Inputs
    ------
    in_file
        The map, in ``source``.

    Outputs
    -------
    One field per space it is written in (:func:`map_output_plans`), named by
    :func:`~fmripost.workflows.runs.space_slug`: a volume, an ``[L, R]`` pair of
    shape GIFTI files (``.shape.gii``) for a surface, or a dense scalar file
    (``.dscalar.nii``) for CIFTI, whose metadata is in ``<slug>_metadata``. Their
    extensions name them in :class:`~fmripost.interfaces.bids.DerivativesDataSink`.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost.workflows.runs import space_slug
    from fmripost.workflows.surfaces import init_bold_cifti_wf, init_bold_surface_wf

    labels = order == 0
    outputs = map_output_plans(run_plan, labels=labels)
    skipped = [plan.key for plan in run_plan.outputs if plan not in outputs]
    if skipped:
        LOGGER.info(
            f'Labels and masks are written only to volumes (order=0): the {data} is not '
            f'written in {", ".join(skipped)}.'
        )

    plans = {plan.key: plan for plan in run_plan.spaces}
    needed = {plan.key for plan in outputs}
    for plan in outputs:
        if plan.kind == 'cifti':
            surface = plans[plan.depends_on[0]]
            needed.update(surface.depends_on)
            needed.update(plan.depends_on[1:])
        elif plan.kind == 'surface':
            needed.update(plan.depends_on)

    fields = [space_slug(plan) for plan in outputs]
    fields += [f'{space_slug(plan)}_metadata' for plan in outputs if plan.kind == 'cifti']
    workflow = Workflow(name=name)
    workflow.__desc__ = ''
    inputnode = pe.Node(niu.IdentityInterface(fields=['in_file']), name='inputnode')
    outputnode = pe.Node(niu.IdentityInterface(fields=fields), name='outputnode')

    volumes = {}
    for plan in run_plan.topological():
        if plan.key not in needed or plan.kind in ('surface', 'cifti'):
            continue

        if plan.kind == 'func' and source == FUNC:
            # Already there
            volumes[plan.key] = (inputnode, 'in_file')
        else:
            resample_wf = _init_map_resample_wf(
                plan=plan,
                run_inputs=run_inputs,
                source=source,
                order=order,
                output_dtype=output_dtype,
                omp_nthreads=omp_nthreads,
                mem_gb=mem_gb,
                name=f'resample_{space_slug(plan)}_wf',
            )
            workflow.connect(inputnode, 'in_file', resample_wf, 'inputnode.in_file')
            volumes[plan.key] = (resample_wf, 'outputnode.out_file')

        if plan in outputs:
            node, field = volumes[plan.key]
            workflow.connect(node, field, outputnode, space_slug(plan))

    written = [
        plan.key
        for plan in outputs
        if plan.kind not in ('surface', 'cifti') and not (plan.kind == 'func' and source == FUNC)
    ]
    if written:
        from fmripost.workflows.resampling import _nipost_version

        interpolation = 'nearest-neighbor' if labels else 'linear'
        workflow.__desc__ += (
            f'The {data} was resampled to {", ".join(written)} in one step, with '
            f'{interpolation} interpolation, with *nipost* {_nipost_version()} and '
            "*fMRIPrep*'s coregistration and normalization transforms.\n"
        )

    for plan in outputs:
        if plan.kind == 'surface':
            surface_wf = init_bold_surface_wf(
                plan=plan,
                run_inputs=run_inputs,
                omp_nthreads=omp_nthreads,
                mem_gb=mem_gb,
                name=f'surf_{space_slug(plan)}_wf',
                data=data,
            )
            # Maps on surfaces are shape GIFTI files, as fMRIPrep names them
            as_shape = pe.Node(
                niu.Function(function=_as_shape_gifti, output_names=['out_files']),
                name=f'shape_gifti_{space_slug(plan)}',
            )
            node, field = volumes[plan.depends_on[0]]
            workflow.connect([
                (node, surface_wf, [(field, 'inputnode.bold_anat')]),
                (surface_wf, as_shape, [('outputnode.bold_gifti', 'in_files')]),
                (as_shape, outputnode, [('out_files', space_slug(plan))]),
            ])  # fmt:skip
            workflow.__desc__ += surface_wf.__desc__
            surface_wf.__desc__ = None
        elif plan.kind == 'cifti':
            surface_key, volume_key = plan.depends_on
            surface_plan = plans[surface_key]
            cifti_wf = init_bold_cifti_wf(
                plan=plan,
                surface_plan=surface_plan,
                run_inputs=run_inputs,
                repetition_time=None,
                omp_nthreads=omp_nthreads,
                mem_gb=mem_gb,
                name=f'cifti_{space_slug(plan)}_wf',
                data=data,
            )
            anat_node, anat_field = volumes[surface_plan.depends_on[0]]
            std_node, std_field = volumes[volume_key]
            workflow.connect([
                (anat_node, cifti_wf, [(anat_field, 'inputnode.bold_anat')]),
                (std_node, cifti_wf, [(std_field, 'inputnode.bold_std')]),
                (cifti_wf, outputnode, [
                    ('outputnode.bold_cifti', space_slug(plan)),
                    ('outputnode.cifti_metadata', f'{space_slug(plan)}_metadata'),
                ]),
            ])  # fmt:skip
            workflow.__desc__ += cifti_wf.__desc__
            cifti_wf.__desc__ = None

    return workflow


def _init_map_resample_wf(
    *,
    plan: SpacePlan,
    run_inputs: RunInputs,
    source: str,
    order: int,
    output_dtype: str,
    omp_nthreads: int,
    mem_gb: float,
    name: str,
):
    """Resample a map to one volume, in one step."""
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost.interfaces.nipost import NiPostResampleImage
    from fmripost.workflows.echoes import _connect_target
    from fmripost.workflows.resampling import get_target_grid

    workflow = Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=['in_file']), name='inputnode')
    outputnode = pe.Node(niu.IdentityInterface(fields=['out_file']), name='outputnode')
    resample = pe.Node(
        NiPostResampleImage(order=order, output_dtype=output_dtype),
        name='resample',
        n_procs=omp_nthreads,
        mem_gb=mem_gb,
    )
    transforms, inverse = map_chain(run_inputs, source, plan)
    if transforms:
        resample.inputs.transforms = transforms
        resample.inputs.inverse = inverse

    _connect_target(workflow, get_target_grid(plan, run_inputs), run_inputs, [resample])
    workflow.connect([
        (inputnode, resample, [('in_file', 'in_file')]),
        (resample, outputnode, [('out_file', 'out_file')]),
    ])  # fmt:skip
    return workflow


def _as_shape_gifti(in_files):
    """Copy a map's functional GIFTI files ([L, R]) to shape GIFTI files."""
    import shutil
    from pathlib import Path

    out_files = []
    for hemi, in_file in zip('LR', in_files, strict=True):
        out_file = Path(f'map_hemi-{hemi}.shape.gii').absolute()
        shutil.copyfile(in_file, out_file)
        out_files.append(str(out_file))

    return out_files
