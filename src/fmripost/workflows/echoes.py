"""Generate output spaces of multi-echo runs, combining the echoes with fMRIPrep's weights.

As fMRIPrep does, the echoes are combined in the BOLD reference, and the combined series
is resampled to each other space (:func:`init_boldref_resample_wf`), so the data of
those spaces are interpolated twice. Two routes, chosen per space by
:func:`~fmripost.utils.planning.plan_run`
(:attr:`~fmripost.utils.planning.SpacePlan.source`), give the series in the BOLD
reference:

``echoes``
    Each raw echo is validated and slice-timing corrected, and resampled to the BOLD
    reference in one step, as a single-echo series is. fMRIPrep's echo-combination
    weights, which are in the BOLD reference, combine the echoes there
    (:func:`init_echo_combine_wf`).

``boldref``
    Without the raw echoes, the combined series in the BOLD reference is fMRIPrep's, or
    its echoes combined there with the weights (:func:`init_boldref_combine_wf`).

:func:`init_echo_combine_wf` can also combine echoes in another space, with the weights
resampled to it. Nothing here does: on real data, a series combined in a template space
differed from one combined in the BOLD reference where the weights change from voxel to
voxel (at the edge of the brain, and where tedana drops late echoes).

.. autofunction:: init_echo_combine_wf
.. autofunction:: init_boldref_combine_wf
.. autofunction:: init_boldref_resample_wf

"""

from __future__ import annotations

from collections.abc import Sequence

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from fmripost.utils.collect import RunInputs
from fmripost.utils.planning import SpacePlan
from fmripost.workflows.resampling import TargetGrid


def _combine_mem_gb(shape: Sequence[int]) -> float:
    """Peak memory, in GB, of combining echoes on a grid: three float32 series."""
    import numpy as np

    nvols = int(shape[3]) if len(shape) > 3 else 1
    return 3 * 4 * nvols * int(np.prod(shape[:3])) / 1024**3


def _static_chain(run_inputs: RunInputs, plan: SpacePlan) -> tuple[list[str], list[bool]]:
    """The transforms from the BOLD reference to a target, and which are inverted."""
    if plan.kind == 'func':
        return [], []

    coreg = list(run_inputs.coreg_chain or ())
    chain, inverse = plan.anat_chain
    return coreg + list(chain), [False] * len(coreg) + list(inverse)


def _connect_target(workflow, target: TargetGrid, run_inputs: RunInputs, nodes):
    """Set the target grid of resampling nodes, generating it for native resolution."""
    if not target.keep_native:
        for node in nodes:
            node.inputs.target_ref = target.fixed_image

        return

    from niworkflows.interfaces.nibabel import GenerateSamplingReference

    gen_ref = pe.Node(
        GenerateSamplingReference(
            fixed_image=target.fixed_image,
            moving_image=run_inputs.boldrefs['run'],
            keep_native=True,
        ),
        name='gen_ref',
        mem_gb=0.3,
    )
    if target.fov_mask:
        gen_ref.inputs.fov_mask = target.fov_mask

    workflow.connect([(gen_ref, node, [('out_file', 'target_ref')]) for node in nodes])


def init_echo_combine_wf(
    *,
    n_echoes: int,
    weights_file: str,
    weight_volumes: Sequence[int],
    run_inputs: RunInputs,
    plan: SpacePlan,
    target: TargetGrid,
    mem_gb: float,
    name: str = 'echo_combine_wf',
):
    """Combine the echoes of a multi-echo run, each resampled to one output space.

    Parameters
    ----------
    n_echoes
        How many echoes are combined. The caller resamples each to the target (see
        :func:`~fmripost.workflows.resampling.init_bold_resample_wf`) and connects
        them, and the brain mask, to the inputs.
    weights_file
        fMRIPrep's echo-combination weights, in the BOLD reference.
    weight_volumes
        The volume of the weights that belongs to each echo (see
        :func:`~fmripost.interfaces.echoes.check_echo_weights`).
    plan, target
        The output space, and its grid. In the BOLD reference, the weights are used as
        they are: resampling them to their own grid would leave rounding errors in the
        voxels without weights, which :class:`~fmripost.interfaces.echoes.CombineEchoes`
        would scale up to weights that sum to 1.
    mem_gb
        Memory estimate of combining the echoes.

    Inputs
    ------
    echo_bold
        The resampled echoes, in echo order (connected by the caller).
    bold_mask
        The brain mask in the target space.

    Outputs
    -------
    bold
        The combined series.
    bold_mask
        The brain mask in the target space.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost.interfaces.echoes import CombineEchoes
    from fmripost.interfaces.nipost import NiPostResampleImage

    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['echo_bold', 'bold_mask']),
        name='inputnode',
    )
    outputnode = pe.Node(niu.IdentityInterface(fields=['bold', 'bold_mask']), name='outputnode')

    combine = pe.Node(
        CombineEchoes(weight_volumes=list(weight_volumes)),
        name='combine',
        mem_gb=mem_gb,
    )
    workflow.connect([
        (inputnode, combine, [('echo_bold', 'in_files')]),
        (combine, outputnode, [('out_file', 'bold')]),
        (inputnode, outputnode, [('bold_mask', 'bold_mask')]),
    ])  # fmt:skip

    if plan.kind == 'func':
        combine.inputs.weights = weights_file
        workflow.__desc__ = (
            f'Each of the {n_echoes} echoes was resampled to its BOLD reference in this '
            "way, and they were combined there with *fMRIPrep*'s echo-combination "
            'weights.\n'
        )
    else:
        transforms, inverse = _static_chain(run_inputs, plan)
        # Linear, so that the weights of a voxel stay between those of its neighbors
        resample_weights = pe.Node(
            NiPostResampleImage(
                in_file=weights_file,
                transforms=transforms,
                inverse=inverse,
                order=1,
                output_dtype='float32',
            ),
            name='resample_weights',
            mem_gb=0.5,
        )
        _connect_target(workflow, target, run_inputs, [resample_weights])
        workflow.connect([(resample_weights, combine, [('out_file', 'weights')])])
        workflow.__desc__ = (
            f'Each of the {n_echoes} echoes was resampled to {plan.key} in this way, '
            "and they were combined there with *fMRIPrep*'s echo-combination weights, "
            'which were resampled to the same grid with linear interpolation and '
            'renormalized to sum to 1 in each voxel.\n'
        )

    return workflow


def init_boldref_combine_wf(
    *,
    echoes: Sequence[str],
    weights_file: str,
    weight_volumes: Sequence[int],
    name: str = 'boldref_combine_wf',
):
    """Combine fMRIPrep's echoes in the BOLD reference with its echo-combination weights.

    Outputs
    -------
    bold
        The combined series, in the BOLD reference.

    """
    import nibabel as nb
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost.interfaces.echoes import CombineEchoes

    workflow = Workflow(name=name)
    outputnode = pe.Node(niu.IdentityInterface(fields=['bold']), name='outputnode')
    combine = pe.Node(
        CombineEchoes(
            in_files=list(echoes),
            weights=weights_file,
            weight_volumes=list(weight_volumes),
        ),
        name='combine',
        mem_gb=_combine_mem_gb(nb.load(echoes[0]).shape),
    )
    workflow.connect([(combine, outputnode, [('out_file', 'bold')])])
    workflow.__desc__ = (
        f"*fMRIPrep*'s {len(echoes)} preprocessed echoes in the BOLD reference were "
        'combined with its echo-combination weights.\n'
    )
    return workflow


def init_boldref_resample_wf(
    *,
    run_inputs: RunInputs,
    plan: SpacePlan,
    target: TargetGrid,
    omp_nthreads: int = 1,
    mem_gb: float = 1.0,
    name: str = 'boldref_resample_wf',
):
    """Resample a combined series in the BOLD reference to one output space.

    Head motion and distortion are already corrected in the BOLD reference, so only the
    coregistration and the chain to the target are applied, with cubic interpolation.
    The series is fMRIPrep's (``source='boldref'``), or the raw echoes resampled to the
    BOLD reference and combined there (``source='echoes'``).

    Inputs
    ------
    bold_boldref
        The combined series in the BOLD reference.

    Outputs
    -------
    bold
        The series in the target space.
    bold_mask
        The brain mask in the target space.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost.interfaces.nipost import NiPostResampleImage
    from fmripost.workflows.resampling import _nipost_version

    if plan.action != 'generate' or plan.source not in ('boldref', 'echoes'):
        raise ValueError(f'{plan.key} is not planned to be generated in the BOLD reference.')

    workflow = Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=['bold_boldref']), name='inputnode')
    outputnode = pe.Node(niu.IdentityInterface(fields=['bold', 'bold_mask']), name='outputnode')

    transforms, inverse = _static_chain(run_inputs, plan)
    resample = pe.Node(
        NiPostResampleImage(order=3, output_dtype='float32'),
        name='resample',
        n_procs=omp_nthreads,
        mem_gb=mem_gb,
    )
    resample_mask = pe.Node(
        NiPostResampleImage(in_file=run_inputs.bold_mask, order=0),
        name='resample_mask',
    )
    if transforms:
        for node in (resample, resample_mask):
            node.inputs.transforms = transforms
            node.inputs.inverse = inverse

    _connect_target(workflow, target, run_inputs, [resample, resample_mask])
    workflow.connect([
        (inputnode, resample, [('bold_boldref', 'in_file')]),
        (resample, outputnode, [('out_file', 'bold')]),
        (resample_mask, outputnode, [('out_file', 'bold_mask')]),
    ])  # fmt:skip

    target_name = 'its BOLD reference' if plan.kind == 'func' else plan.key
    if plan.source == 'echoes':
        workflow.__desc__ = (
            f'The combined BOLD series was resampled from the BOLD reference to '
            f"{target_name} with *nipost* {_nipost_version()}, with *fMRIPrep*'s "
            'coregistration and normalization transforms, as *fMRIPrep* resamples '
            'multi-echo series. Its data were therefore interpolated twice: into the '
            'BOLD reference, and again into the output space.\n'
        )
    else:
        workflow.__desc__ = (
            f'As the raw echoes were not available, the combined BOLD series in the BOLD '
            f'reference was resampled to {target_name} with *nipost* {_nipost_version()}, '
            "with *fMRIPrep*'s coregistration and normalization transforms. Its data were "
            'therefore interpolated twice: by *fMRIPrep* into the BOLD reference, and '
            'again into the output space.\n'
        )

    return workflow
