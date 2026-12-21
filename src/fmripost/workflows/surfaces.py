# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""Sample BOLD series onto surfaces, and make CIFTI dense time series.

These are resampling workflows only: they reuse fMRIPrep's surfaces, registration
spheres, cortex mask and good-voxels mask, and TemplateFlow's spheres and atlases,
and register nothing. The workflows sampling and resampling the series are ported from
fMRIPrep 25.2 (``fmriprep/workflows/bold/resampling.py``) and use Connectome
Workbench through niworkflows' interfaces.

A surface space is made from the series in the anatomical reference (the plan it
``depends_on``):

- fsnative: sampled with the "ribbon-constrained" method, then dilated by 10 mm
  (:func:`init_wb_vol_surf_wf`);
- a surface template: the fsnative series, resampled between the subject's
  registration sphere and the template's (:func:`init_wb_surf_surf_wf`).

fMRIPrep makes fsnative and fsaverage outputs with FreeSurfer instead, so fMRIPost's
are not expected to equal them; fsLR and the other templates follow fMRIPrep's
Workbench steps.

A CIFTI dense time series combines the fsLR series, sampled as in fMRIPrep's HCP-style
path (:func:`init_bold_fsLR_resampling_wf`, with fMRIPrep's cortex mask), with the
MNI152NLin6Asym series (:func:`init_bold_grayords_wf`).

.. autofunction:: init_bold_surface_wf
.. autofunction:: init_bold_cifti_wf
.. autofunction:: init_wb_vol_surf_wf
.. autofunction:: init_wb_surf_surf_wf
.. autofunction:: init_resample_midthickness_wf
.. autofunction:: init_bold_fsLR_resampling_wf
.. autofunction:: init_bold_grayords_wf
.. autofunction:: check_cifti_grid

"""

from __future__ import annotations

from collections.abc import Mapping

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from fmripost.utils.collect import RunInputs
from fmripost.utils.planning import SpacePlan

#: Memory of the nodes that handle no series, as fMRIPrep's ``DEFAULT_MEMORY_MIN_GB``
DEFAULT_MEMORY_MIN_GB = 0.01

HEMIS = ('L', 'R')


def _pair(files: Mapping[str, str]) -> list[str]:
    """Return an ``{'L': path, 'R': path}`` pair as a list in hemisphere order."""
    return [str(files[hemi]) for hemi in HEMIS]


def init_bold_surface_wf(
    *,
    plan: SpacePlan,
    run_inputs: RunInputs,
    omp_nthreads: int = 1,
    mem_gb: float = 1.0,
    name: str | None = None,
    data: str = 'BOLD series',
):
    """Sample the series in the anatomical reference onto one surface space.

    Parameters
    ----------
    plan
        A generated surface plan (see :func:`~fmripost.utils.planning.plan_run`).
    run_inputs
        The run's collected derivatives, with fMRIPrep's surfaces.
    mem_gb
        Size of the series in the anatomical reference, in GB.
    data
        What is sampled, for the methods text (e.g., ``'BOLD series'``, ``'delay map'``).

    Inputs
    ------
    bold_anat
        The series in the anatomical reference (the plan's ``depends_on``).

    Outputs
    -------
    bold_gifti
        The series on the surfaces, one GIFTI file per hemisphere (L, R).

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    if plan.kind != 'surface' or plan.action != 'generate':
        raise ValueError(f'{plan.key} is not a generated surface space.')

    surfaces = run_inputs.surfaces
    workflow = Workflow(name=name or f'bold_surf_{_slug(plan)}_wf')
    inputnode = pe.Node(niu.IdentityInterface(fields=['bold_anat']), name='inputnode')
    outputnode = pe.Node(niu.IdentityInterface(fields=['bold_gifti']), name='outputnode')

    vol_surf_wf = init_wb_vol_surf_wf(omp_nthreads=omp_nthreads, mem_gb=mem_gb)
    for surface in ('white', 'pial', 'midthickness'):
        setattr(vol_surf_wf.inputs.inputnode, surface, _pair(surfaces[surface]))

    if plan.goodvoxels_mask:
        vol_surf_wf.inputs.inputnode.volume_roi = plan.goodvoxels_mask

    workflow.connect([(inputnode, vol_surf_wf, [('bold_anat', 'inputnode.bold_file')])])
    goodvoxels = (
        " Voxels with outlying temporal variability, in *fMRIPrep*'s good-voxels mask, were "
        'excluded.'
        if plan.goodvoxels_mask
        else ' No good-voxels mask was applied.'
    )
    if plan.space == 'fsnative':
        workflow.connect([(vol_surf_wf, outputnode, [('outputnode.bold_fsnative', 'bold_gifti')])])
        workflow.__desc__ = (
            f"The {data} in the anatomical reference was sampled onto the subject's "
            'native surfaces with the "ribbon-constrained" method of the Connectome '
            f'Workbench, and dilated by 10 mm.{goodvoxels} The data were therefore '
            'interpolated twice. *fMRIPrep* samples fsnative outputs with FreeSurfer '
            'instead, so these are not expected to equal its own.\n'
        )
        return workflow

    density = plan.spec['den']
    surf_surf_wf = init_wb_surf_surf_wf(
        template_sphere=_pair(plan.template_files['sphere']),
        omp_nthreads=omp_nthreads,
        mem_gb=mem_gb,
        name=f'wb_surf_surf_{_slug(plan)}_wf',
    )
    subject_sphere = _pair(surfaces['spheres'][plan.subject_sphere])
    surf_surf_wf.inputs.inputnode.current_sphere = subject_sphere
    surf_surf_wf.inputs.inputnode.midthickness = _pair(surfaces['midthickness'])
    if plan.resampled_midthickness:
        surf_surf_wf.inputs.inputnode.midthickness_resampled = _pair(plan.resampled_midthickness)
    else:
        midthickness_wf = init_resample_midthickness_wf(
            template_sphere=_pair(plan.template_files['sphere']),
            name=f'resample_midthickness_{_slug(plan)}_wf',
        )
        midthickness_wf.inputs.inputnode.midthickness = _pair(surfaces['midthickness'])
        midthickness_wf.inputs.inputnode.current_sphere = subject_sphere
        workflow.connect([
            (midthickness_wf, surf_surf_wf, [
                ('outputnode.midthickness_resampled', 'inputnode.midthickness_resampled'),
            ]),
        ])  # fmt:skip

    workflow.connect([
        (vol_surf_wf, surf_surf_wf, [('outputnode.bold_fsnative', 'inputnode.bold_fsnative')]),
        (surf_surf_wf, outputnode, [('outputnode.bold_resampled', 'bold_gifti')]),
    ])  # fmt:skip

    template = plan.space + (f' (cohort {plan.spec["cohort"]})' if 'cohort' in plan.spec else '')
    workflow.__desc__ = (
        f"The {data} in the anatomical reference was sampled onto the subject's "
        'native surfaces with the "ribbon-constrained" method of the Connectome '
        f'Workbench, dilated by 10 mm, and resampled to {template} ({density} vertices '
        'per hemisphere) with adaptive barycentric, area-corrected interpolation between '
        f"*fMRIPrep*'s {plan.subject_sphere} registration sphere and TemplateFlow's "
        f'sphere.{goodvoxels} The data were therefore interpolated three times.\n'
    )
    return workflow


def init_bold_cifti_wf(
    *,
    plan: SpacePlan,
    surface_plan: SpacePlan,
    run_inputs: RunInputs,
    repetition_time: float | None,
    omp_nthreads: int = 1,
    mem_gb: float = 1.0,
    name: str | None = None,
    data: str = 'BOLD series',
):
    """Make the CIFTI dense time series of a run, or the dense scalar file of a map.

    The cortex is sampled onto fsLR as fMRIPrep samples it for its CIFTI outputs: from
    the series in the anatomical reference, masked with fMRIPrep's cortex mask, and
    resampled with the sphere pair of ``surface_plan``. When ``surface_plan`` was
    collected, its series are used instead.

    Parameters
    ----------
    plan
        The generated CIFTI plan.
    surface_plan
        The fsLR surface plan the CIFTI plan depends on.
    repetition_time
        The series' repetition time, or ``None`` for a map, which is written as a dense
        scalar file (``.dscalar.nii``) with one entry per volume.
    data
        What is sampled, for the methods text (e.g., ``'BOLD series'``, ``'delay map'``).

    Inputs
    ------
    bold_anat
        The series in the anatomical reference (when ``surface_plan`` is generated).
    bold_fsLR
        The fsLR series, L and R (when ``surface_plan`` was collected).
    bold_std
        The MNI152NLin6Asym series on the grid of the HCP atlas.

    Outputs
    -------
    bold_cifti
        The dense time series, or the dense scalar file of a map.
    cifti_metadata
        Its sidecar.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    if plan.kind != 'cifti' or plan.action != 'generate':
        raise ValueError(f'{plan.key} is not a generated CIFTI plan.')

    density = plan.spec['den']
    workflow = Workflow(name=name or f'bold_cifti_{density}_wf')
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['bold_anat', 'bold_fsLR', 'bold_std']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['bold_cifti', 'cifti_metadata']),
        name='outputnode',
    )
    grayords_wf = init_bold_grayords_wf(
        grayord_density=density,
        repetition_time=repetition_time,
        atlas=plan.template_files['dseg'],
        mem_gb=mem_gb,
    )
    workflow.connect([
        (inputnode, grayords_wf, [('bold_std', 'inputnode.bold_std')]),
        (grayords_wf, outputnode, [
            ('outputnode.cifti_bold', 'bold_cifti'),
            ('outputnode.cifti_metadata', 'cifti_metadata'),
        ]),
    ])  # fmt:skip

    if surface_plan.action == 'collect':
        workflow.connect([(inputnode, grayords_wf, [('bold_fsLR', 'inputnode.bold_fsLR')])])
        workflow.__desc__ = (
            f'*Grayordinates* files [@hcppipelines] with {density} samples were made from '
            f"*fMRIPrep*'s fsLR surface series and the MNI152NLin6Asym {data}.\n"
        )
        return workflow

    surfaces = run_inputs.surfaces
    fslr_wf = init_bold_fsLR_resampling_wf(
        grayord_density=density,
        template_sphere=_pair(surface_plan.template_files['sphere']),
        omp_nthreads=omp_nthreads,
        mem_gb=mem_gb,
    )
    inputs = fslr_wf.inputs.inputnode
    for surface in ('white', 'pial', 'midthickness'):
        setattr(inputs, surface, _pair(surfaces[surface]))

    subject_sphere = _pair(surfaces['spheres'][surface_plan.subject_sphere])
    inputs.sphere_reg_fsLR = subject_sphere
    inputs.cortex_mask = _pair(surfaces['cortex_mask'])
    if surface_plan.goodvoxels_mask:
        inputs.volume_roi = surface_plan.goodvoxels_mask

    if surface_plan.resampled_midthickness:
        inputs.midthickness_fsLR = _pair(surface_plan.resampled_midthickness)
    else:
        midthickness_wf = init_resample_midthickness_wf(
            template_sphere=_pair(surface_plan.template_files['sphere']),
            name='resample_midthickness_fsLR_wf',
        )
        midthickness_wf.inputs.inputnode.midthickness = _pair(surfaces['midthickness'])
        midthickness_wf.inputs.inputnode.current_sphere = subject_sphere
        workflow.connect([
            (midthickness_wf, fslr_wf, [
                ('outputnode.midthickness_resampled', 'inputnode.midthickness_fsLR'),
            ]),
        ])  # fmt:skip

    workflow.connect([
        (inputnode, fslr_wf, [('bold_anat', 'inputnode.bold_file')]),
        (fslr_wf, grayords_wf, [('outputnode.bold_fsLR', 'inputnode.bold_fsLR')]),
    ])  # fmt:skip
    goodvoxels = (
        " excluding the voxels in *fMRIPrep*'s good-voxels mask,"
        if surface_plan.goodvoxels_mask
        else ''
    )
    workflow.__desc__ = (
        f'*Grayordinates* files [@hcppipelines] with {density} samples were made as '
        f'*fMRIPrep* makes them: the {data} in the anatomical reference was sampled '
        f'onto the native surfaces ("ribbon-constrained"{goodvoxels} then dilated by '
        "10 mm), masked with *fMRIPrep*'s cortex mask, and resampled to fsLR "
        f"between *fMRIPrep*'s {surface_plan.subject_sphere} registration sphere and "
        f"TemplateFlow's; subcortical data came from the MNI152NLin6Asym {data}.\n"
    )
    return workflow


def init_wb_vol_surf_wf(
    omp_nthreads: int,
    mem_gb: float,
    name: str = 'wb_vol_surf_wf',
    dilate: bool = True,
):
    """Resample volume to native surface and dilate it using the Workbench.

    Ported from fMRIPrep 25.2's ``init_wb_vol_surf_wf``, with niworkflows' Workbench
    interfaces. ``volume_roi`` stays optional: leave it unset to sample without a
    good-voxels mask.

    Inputs
    ------
    bold_file
        Path to the BOLD file in the anatomical reference.
    white, pial, midthickness
        Left and right hemisphere GIFTI surfaces.
    volume_roi
        fMRIPrep's good-voxels mask. Not required.

    Outputs
    -------
    bold_fsnative
        The BOLD series on the native surfaces, one functional GIFTI per hemisphere.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.utility import KeySelect
    from niworkflows.interfaces.workbench import MetricDilate, VolumeToSurfaceMapping

    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['bold_file', 'white', 'pial', 'midthickness', 'volume_roi']),
        name='inputnode',
    )
    hemisource = pe.Node(
        niu.IdentityInterface(fields=['hemi']),
        name='hemisource_vol_surf',
        iterables=[('hemi', list(HEMIS))],
    )
    outputnode = pe.JoinNode(
        niu.IdentityInterface(fields=['bold_fsnative']),
        name='outputnode',
        joinsource='hemisource_vol_surf',
    )
    select_surfaces = pe.Node(
        KeySelect(fields=['white', 'pial', 'midthickness'], keys=list(HEMIS)),
        name='select_surfaces',
        run_without_submitting=True,
    )
    # Datasinks take a file's extension from its name, and Workbench's default name is the
    # surface's, with its extension
    volume_to_surface = pe.Node(
        VolumeToSurfaceMapping(method='ribbon-constrained', out_file='bold.func.gii'),
        name='volume_to_surface',
        mem_gb=mem_gb * 3,
        n_procs=omp_nthreads,
    )
    workflow.connect([
        (inputnode, select_surfaces, [
            ('white', 'white'),
            ('pial', 'pial'),
            ('midthickness', 'midthickness'),
        ]),
        (hemisource, select_surfaces, [('hemi', 'key')]),
        (inputnode, volume_to_surface, [
            ('bold_file', 'volume_file'),
            ('volume_roi', 'volume_roi'),
        ]),
        (select_surfaces, volume_to_surface, [
            ('midthickness', 'surface_file'),
            ('white', 'inner_surface'),
            ('pial', 'outer_surface'),
        ]),
    ])  # fmt:skip

    if dilate:
        metric_dilate = pe.Node(
            MetricDilate(distance=10, nearest=True, out_file='bold.func.gii'),
            name='metric_dilate',
            mem_gb=1,
            n_procs=omp_nthreads,
        )
        workflow.connect([
            (select_surfaces, metric_dilate, [('midthickness', 'surf_file')]),
            (volume_to_surface, metric_dilate, [('out_file', 'in_file')]),
            (metric_dilate, outputnode, [('out_file', 'bold_fsnative')]),
        ])  # fmt:skip
    else:
        workflow.connect(volume_to_surface, 'out_file', outputnode, 'bold_fsnative')

    return workflow


def init_wb_surf_surf_wf(
    *,
    template_sphere: list[str],
    omp_nthreads: int,
    mem_gb: float,
    name: str = 'wb_surf_surf_wf',
):
    """Resample BOLD time series from native surface to template surface.

    Ported from fMRIPrep 25.2's ``init_wb_surf_surf_wf``. The template sphere is
    passed in (resolved during planning, see
    :func:`~fmripost.utils.planning.plan_run`), and the subject's sphere is an input
    (``current_sphere``), instead of always ``sphere_reg_fsLR``.

    Inputs
    ------
    bold_fsnative
        The BOLD series on the native surfaces (L, R).
    midthickness
        The native midthickness surfaces.
    midthickness_resampled
        The midthickness surfaces on the template's vertices.
    current_sphere
        The subject's registration sphere matching ``template_sphere``.

    Outputs
    -------
    bold_resampled
        The BOLD series on the template's surfaces (L, R).

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.utility import KeySelect
    from niworkflows.interfaces.workbench import MetricResample

    workflow = Workflow(name=name)
    fields = ['bold_fsnative', 'midthickness', 'midthickness_resampled', 'current_sphere']
    inputnode = pe.Node(niu.IdentityInterface(fields=fields), name='inputnode')
    # Iterables / JoinNode should be unique to avoid overloading
    hemisource = pe.Node(
        niu.IdentityInterface(fields=['hemi']),
        name=f'hemisource_{name}',
        iterables=[('hemi', list(HEMIS))],
    )
    outputnode = pe.JoinNode(
        niu.IdentityInterface(fields=['bold_resampled']),
        name='outputnode',
        joinsource=f'hemisource_{name}',
    )
    select_surfaces = pe.Node(
        KeySelect(fields=[*fields, 'template_sphere'], keys=list(HEMIS)),
        name='select_surfaces',
        run_without_submitting=True,
    )
    select_surfaces.inputs.template_sphere = list(template_sphere)
    resample_to_template = pe.Node(
        # Named here, as niworkflows names it after the sphere, with '.out'
        MetricResample(method='ADAP_BARY_AREA', area_surfs=True, out_file='bold.func.gii'),
        name='resample_to_template',
        mem_gb=mem_gb,
        n_procs=omp_nthreads,
    )
    workflow.connect([
        (inputnode, select_surfaces, [(field, field) for field in fields]),
        (hemisource, select_surfaces, [('hemi', 'key')]),
        (select_surfaces, resample_to_template, [
            ('bold_fsnative', 'in_file'),
            ('current_sphere', 'current_sphere'),
            ('template_sphere', 'new_sphere'),
            ('midthickness', 'current_area'),
            ('midthickness_resampled', 'new_area'),
        ]),
        (resample_to_template, outputnode, [('out_file', 'bold_resampled')]),
    ])  # fmt:skip
    return workflow


def init_resample_midthickness_wf(
    *,
    template_sphere: list[str],
    name: str = 'resample_midthickness_wf',
):
    """Put the midthickness surfaces on a template's vertices, for area correction.

    As smriprep's ``init_resample_surfaces_wf(surfaces=['midthickness'])``, which
    fMRIPrep uses, but with the template sphere resolved during planning: the mesh is
    resampled with the same sphere pair as the BOLD series, and nothing is registered.

    Inputs
    ------
    midthickness
        The native midthickness surfaces (L, R).
    current_sphere
        The subject's registration sphere matching ``template_sphere`` (L, R).

    Outputs
    -------
    midthickness_resampled
        The midthickness surfaces on the template's vertices (L, R).

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from smriprep.interfaces.workbench import SurfaceResample

    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['midthickness', 'current_sphere', 'template_sphere']),
        name='inputnode',
    )
    inputnode.inputs.template_sphere = list(template_sphere)
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['midthickness_resampled']),
        name='outputnode',
    )
    resampler = pe.MapNode(
        SurfaceResample(method='BARYCENTRIC'),
        iterfield=['surface_in', 'current_sphere', 'new_sphere'],
        name='resampler',
    )
    workflow.connect([
        (inputnode, resampler, [
            ('midthickness', 'surface_in'),
            ('current_sphere', 'current_sphere'),
            ('template_sphere', 'new_sphere'),
        ]),
        (resampler, outputnode, [('surface_out', 'midthickness_resampled')]),
    ])  # fmt:skip
    return workflow


def init_bold_fsLR_resampling_wf(  # noqa: N802
    *,
    grayord_density: str,
    template_sphere: list[str],
    omp_nthreads: int,
    mem_gb: float,
    name: str = 'bold_fsLR_resampling_wf',
):
    """Resample BOLD time series to fsLR surface, as fMRIPrep does for CIFTI outputs.

    Ported from fMRIPrep 25.2's ``init_bold_fsLR_resampling_wf``, itself derived from
    the DCAN-HCP pipelines' ``RibbonVolumeToSurfaceMapping.sh``. The fsLR sphere is
    passed in (resolved during planning) and the subject sphere is ``sphere_reg_fsLR``.

    Inputs
    ------
    bold_file
        Path to the BOLD file in the anatomical reference.
    white, pial, midthickness
        Left and right hemisphere GIFTI surfaces.
    midthickness_fsLR
        The midthickness surfaces on fsLR's vertices.
    sphere_reg_fsLR
        The subject's fsLR registration sphere.
    cortex_mask
        fMRIPrep's cortex masks.
    volume_roi
        fMRIPrep's good-voxels mask. Not required.

    Outputs
    -------
    bold_fsLR
        The BOLD series on fsLR's surfaces (L, R).

    """
    import smriprep.data
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.utility import KeySelect
    from niworkflows.interfaces.workbench import (
        MetricDilate,
        MetricMask,
        MetricResample,
        VolumeToSurfaceMapping,
    )

    fslr_density = '32k' if grayord_density == '91k' else '59k'
    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold_file',
                'white',
                'pial',
                'midthickness',
                'midthickness_fsLR',
                'sphere_reg_fsLR',
                'cortex_mask',
                'volume_roi',
            ]
        ),
        name='inputnode',
    )
    hemisource = pe.Node(
        niu.IdentityInterface(fields=['hemi']),
        name='hemisource',
        iterables=[('hemi', list(HEMIS))],
    )
    joinnode = pe.JoinNode(
        niu.IdentityInterface(fields=['bold_fsLR']),
        name='joinnode',
        joinsource='hemisource',
    )
    outputnode = pe.Node(niu.IdentityInterface(fields=['bold_fsLR']), name='outputnode')
    select_surfaces = pe.Node(
        KeySelect(
            fields=[
                'white',
                'pial',
                'midthickness',
                'midthickness_fsLR',
                'sphere_reg_fsLR',
                'template_sphere',
                'cortex_mask',
                'template_roi',
            ],
            keys=list(HEMIS),
        ),
        name='select_surfaces',
        run_without_submitting=True,
    )
    select_surfaces.inputs.template_sphere = list(template_sphere)
    atlases = smriprep.data.load('atlases')
    select_surfaces.inputs.template_roi = [
        str(atlases / f'{hemi}.atlasroi.{fslr_density}_fs_LR.shape.gii') for hemi in HEMIS
    ]

    # RibbonVolumeToSurfaceMapping.sh
    # Line 85 thru ...
    volume_to_surface = pe.Node(
        VolumeToSurfaceMapping(method='ribbon-constrained'),
        name='volume_to_surface',
        mem_gb=mem_gb * 3,
        n_procs=omp_nthreads,
    )
    metric_dilate = pe.Node(
        MetricDilate(distance=10, nearest=True),
        name='metric_dilate',
        mem_gb=1,
        n_procs=omp_nthreads,
    )
    mask_native = pe.Node(MetricMask(), name='mask_native')
    resample_to_fsLR = pe.Node(  # noqa: N806
        # Named here, as niworkflows names it after the sphere, with '.out'
        MetricResample(method='ADAP_BARY_AREA', area_surfs=True, out_file='bold.func.gii'),
        name='resample_to_fsLR',
        mem_gb=1,
        n_procs=omp_nthreads,
    )
    # ... line 89
    mask_fsLR = pe.Node(MetricMask(), name='mask_fsLR')  # noqa: N806

    workflow.connect([
        (inputnode, select_surfaces, [
            ('white', 'white'),
            ('pial', 'pial'),
            ('midthickness', 'midthickness'),
            ('midthickness_fsLR', 'midthickness_fsLR'),
            ('sphere_reg_fsLR', 'sphere_reg_fsLR'),
            ('cortex_mask', 'cortex_mask'),
        ]),
        (hemisource, select_surfaces, [('hemi', 'key')]),
        # Resample BOLD to native surface, dilate and mask
        (inputnode, volume_to_surface, [
            ('bold_file', 'volume_file'),
            ('volume_roi', 'volume_roi'),
        ]),
        (select_surfaces, volume_to_surface, [
            ('midthickness', 'surface_file'),
            ('white', 'inner_surface'),
            ('pial', 'outer_surface'),
        ]),
        (select_surfaces, metric_dilate, [('midthickness', 'surf_file')]),
        (select_surfaces, mask_native, [('cortex_mask', 'mask')]),
        (volume_to_surface, metric_dilate, [('out_file', 'in_file')]),
        (metric_dilate, mask_native, [('out_file', 'in_file')]),
        # Resample BOLD to fsLR and mask
        (select_surfaces, resample_to_fsLR, [
            ('sphere_reg_fsLR', 'current_sphere'),
            ('template_sphere', 'new_sphere'),
            ('midthickness', 'current_area'),
            ('midthickness_fsLR', 'new_area'),
            ('cortex_mask', 'roi_metric'),
        ]),
        (mask_native, resample_to_fsLR, [('out_file', 'in_file')]),
        (select_surfaces, mask_fsLR, [('template_roi', 'mask')]),
        (resample_to_fsLR, mask_fsLR, [('out_file', 'in_file')]),
        # Output
        (mask_fsLR, joinnode, [('out_file', 'bold_fsLR')]),
        (joinnode, outputnode, [('bold_fsLR', 'bold_fsLR')]),
    ])  # fmt:skip
    return workflow


def init_bold_grayords_wf(
    *,
    grayord_density: str,
    repetition_time: float | None,
    atlas: str,
    mem_gb: float,
    name: str = 'bold_grayords_wf',
):
    """Sample grayordinates files onto the fsLR atlas, as a CIFTI-2 dense time series.

    Ported from fMRIPrep 25.2's ``init_bold_grayords_wf``. Before ``GenerateCifti``,
    which only resamples the volume when its shape differs from the atlas's, the
    volume's grid is checked against ``atlas`` (:func:`check_cifti_grid`), so a volume
    of the right shape on another grid can't be combined wrongly.

    Without ``repetition_time``, the inputs are maps, and a dense scalar file is
    written instead (:class:`~fmripost.interfaces.cifti.GenerateCiftiScalar`).

    Inputs
    ------
    bold_fsLR
        The BOLD series on fsLR's surfaces (L, R).
    bold_std
        The MNI152NLin6Asym series.

    Outputs
    -------
    cifti_bold
        The dense time series.
    cifti_metadata
        Its sidecar.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.cifti import GenerateCifti

    workflow = Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=['bold_std', 'bold_fsLR']), name='inputnode')
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['cifti_bold', 'cifti_metadata']),
        name='outputnode',
    )
    check_grid = pe.Node(
        niu.Function(
            function=check_cifti_grid,
            input_names=['bold_file', 'atlas'],
            output_names=['bold_file'],
        ),
        name='check_grid',
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    check_grid.inputs.atlas = atlas
    if repetition_time is None:
        from fmripost.interfaces.cifti import GenerateCiftiScalar

        interface = GenerateCiftiScalar(grayordinates=grayord_density)
        volume_field, surface_field = 'in_file', 'surface_maps'
    else:
        interface = GenerateCifti(TR=repetition_time, grayordinates=grayord_density)
        volume_field, surface_field = 'bold_file', 'surface_bolds'

    gen_cifti = pe.Node(interface, name='gen_cifti', mem_gb=mem_gb)
    workflow.connect([
        (inputnode, check_grid, [('bold_std', 'bold_file')]),
        (check_grid, gen_cifti, [('bold_file', volume_field)]),
        (inputnode, gen_cifti, [('bold_fsLR', surface_field)]),
        (gen_cifti, outputnode, [
            ('out_file', 'cifti_bold'),
            ('out_metadata', 'cifti_metadata'),
        ]),
    ])  # fmt:skip
    return workflow


def check_cifti_grid(bold_file, atlas):
    """Check that a volume is on the grid of the CIFTI atlas, and pass it on.

    Raises
    ------
    ValueError
        If the shape or the affine (to 1e-4 mm) differs from the atlas's.

    """
    import nibabel as nb
    import numpy as np

    bold, reference = nb.load(bold_file), nb.load(atlas)
    if bold.shape[:3] != reference.shape[:3] or not np.allclose(
        bold.affine,
        reference.affine,
        atol=1e-4,
    ):
        raise ValueError(
            f'{bold_file} (shape {bold.shape[:3]}) is not on the grid of the CIFTI atlas '
            f'{atlas} (shape {reference.shape[:3]}):\n{bold.affine}\n{reference.affine}'
        )

    return bold_file


def _slug(plan: SpacePlan) -> str:
    from fmripost.workflows.runs import space_slug

    return space_slug(plan)
