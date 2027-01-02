"""Remove thermal noise from the raw data of a run.

Thermal noise is independent between voxels only until the data are interpolated, so this
is the first step of a tool: before slice-timing, head-motion and distortion correction.

.. autofunction:: init_thermal_denoise_wf

"""

from __future__ import annotations

from collections.abc import Sequence

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

#: Methods of :func:`init_thermal_denoise_wf`, e.g., as choices of a command-line option
THERMAL_DENOISE_METHODS = ('svht', 'tensor')


def _series_mem_gb(shape: Sequence[int], bytes_per_voxel: float) -> float:
    """Memory, in GB, of a program that needs this much per voxel and volume of a series.

    Examples
    --------
    >>> round(_series_mem_gb((110, 110, 72, 243), 4), 2)
    1.09

    """
    import numpy as np

    return 0.3 + bytes_per_voxel * float(np.prod(shape, dtype='f8')) / 1024**3


def init_thermal_denoise_wf(
    *,
    method: str | None,
    shape: Sequence[int],
    n_echoes: int = 1,
    has_phase: bool = False,
    has_noise_scans: bool = False,
    separate_parts: bool | None = None,
    omp_nthreads: int = 1,
    name: str = 'thermal_denoise_wf',
):
    """Remove thermal noise from the raw magnitude, and phase, of the echoes of a run.

    With the phase, the real and imaginary parts are denoised, whose noise is Gaussian,
    and the phase changes over time are kept. Magnitude data alone have Rician noise, so
    they are variance-stabilized while they are denoised, which also removes the noise floor.

    Parameters
    ----------
    method
        How the data are denoised:

        ``'svht'``
            Each echo on its own, with ``svht_denoise``
            (:class:`~fmripost.interfaces.denoising.SVHTDenoise`), which must be installed.
            With the phase, the real and imaginary parts are denoised separately.
            svht_denoise's own mode for complex data (``-phase``) would remove the phase
            changes over time, and return only the real part.
        ``'tensor'``
            All echoes together (:class:`~fmripost.interfaces.denoising.TensorDenoise`),
            as tensors of voxels, echoes and volumes. A single echo is denoised by
            matrices of voxels and volumes. With the phase, the real and imaginary parts
            are denoised separately, unless ``separate_parts`` is ``False``.
        ``None``
            Not at all. The data pass through, and the other outputs are undefined.
    shape
        The shape of each series, with time last, for memory estimates.
    n_echoes
        How many echoes the run has.
    has_phase
        Whether ``phase`` will be connected.
    has_noise_scans
        Whether ``noise_scans`` will be connected. Only with ``'tensor'``, which then fails
        without them.
    separate_parts
        Whether ``'tensor'`` denoises the real and imaginary parts separately, as ``'svht'``
        always does. By default, it does with ``has_phase``, and cannot without.
    omp_nthreads
        How many threads each denoising program can use.

    Inputs
    ------
    magnitude
        The raw magnitude series of each echo, in echo order.
    phase
        The raw phase series of each echo, in radians. Only with ``has_phase``.
    noise_scans
        The magnitudes of a scan without excitation (noRF) of each echo, to measure the noise
        level instead of estimating it. Only with ``has_noise_scans``.

    Outputs
    -------
    magnitude
        The denoised magnitude series, in echo order.
    phase
        The denoised phase series, in radians (-pi to pi). Only with ``has_phase``.
    noise
        For each echo, a map of the standard deviation of the noise (of the real and
        imaginary parts, whose noise is that of the magnitude where the signal is high).
    rank
        For each echo, a map of the number of components retained. With ``'tensor'``,
        the same one for all echoes.
    report
        For each echo, a figure of both maps, for the caller's datasink.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    if method is not None and method not in THERMAL_DENOISE_METHODS:
        raise ValueError(
            f'Unknown thermal denoising method {method!r}; '
            f'choose from {", ".join(THERMAL_DENOISE_METHODS)}.'
        )

    if has_noise_scans and method == 'svht':
        raise ValueError('Noise scans can only be used with the "tensor" method.')

    if separate_parts is None:
        separate_parts = has_phase
    elif separate_parts and method == 'tensor' and not has_phase:
        raise ValueError('Separate parts can only be denoised with the phase.')

    in_fields = ['magnitude', 'phase'] if has_phase else ['magnitude']
    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=[*in_fields, *(['noise_scans'] if has_noise_scans else [])]),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=[*in_fields, 'noise', 'rank', 'report']),
        name='outputnode',
    )
    if method is None:
        workflow.connect([(inputnode, outputnode, [(field, field) for field in in_fields])])
        return workflow

    from fmripost.interfaces.denoising import ThermalNoisePlot

    plot_noise = pe.MapNode(
        ThermalNoisePlot(),
        iterfield=['noise_file', 'rank_file'],
        name='plot_noise',
        mem_gb=0.5,
    )
    workflow.connect([(plot_noise, outputnode, [('out_file', 'report')])])

    if method == 'tensor':
        denoise = _add_tensor(
            workflow,
            inputnode,
            outputnode,
            plot_noise,
            shape,
            n_echoes,
            omp_nthreads,
        )
        denoise.inputs.separate_parts = separate_parts
        denoise.inputs.require_noise_scans = has_noise_scans
    else:
        _add_svht(workflow, inputnode, outputnode, plot_noise, shape, omp_nthreads)

    data = 'complex-valued (magnitude and phase) data' if has_phase else 'magnitude data'
    if method == 'tensor':
        together = f'of the {n_echoes} echoes together ' if n_echoes > 1 else ''
        text = (
            f'Thermal noise was removed from the raw {data} {together}by decomposing '
            'overlapping local patches '
            + (
                'as tensors of voxels, echoes and volumes [after @olesen2022]'
                if n_echoes > 1
                else 'by singular value decomposition'
            )
            + (
                '. The noise level was measured in scans without excitation, '
                if has_noise_scans
                else '. The noise level was estimated from the median singular value '
                '[@gavish2014], '
            )
            + 'and the components were shrunk with the optimal rule of @gavish2017.'
        )
        if separate_parts:
            text += (
                ' The mean phase of each voxel was removed, the real and imaginary parts were '
                'denoised separately, and the mean phase was restored.'
            )
    else:
        each = ' of each echo separately' if n_echoes > 1 else ''
        text = (
            f'Thermal noise was removed from the raw {data}{each} with *svht_denoise* '
            '[@svht_denoise], which shrinks the singular values of overlapping local patches '
            'with the optimal rule of @gavish2017, against a noise level estimated from '
            'their median [@gavish2014].'
        )
        if has_phase:
            text += ' The real and imaginary parts were denoised separately.'

    if not has_phase:
        text += ' The data were variance-stabilized for Rician noise [@foi2011].'

    workflow.__desc__ = f'{text}\n'
    return workflow


def _add_tensor(workflow, inputnode, outputnode, plot_noise, shape, n_echoes, omp_nthreads):
    """Denoise the echoes together, and return the node that does."""
    from fmripost.interfaces.denoising import TensorDenoise
    from fmripost.utils.denoising import estimate_tensor_mem_gb

    denoise = pe.Node(
        TensorDenoise(num_threads=omp_nthreads),
        name='denoise',
        n_procs=omp_nthreads,
        mem_gb=estimate_tensor_mem_gb(shape, n_echoes, num_threads=omp_nthreads),
    )
    # One rank map for all echoes
    ranks = pe.Node(niu.Merge(n_echoes), name='ranks', run_without_submitting=True)
    fields = inputnode.interface._fields
    workflow.connect([
        (inputnode, denoise, [(field, field) for field in fields]),
        (denoise, outputnode, [
            *[((f'out_{field}', _as_list), field) for field in fields if field != 'noise_scans'],
            (('noise_images', _as_list), 'noise'),
        ]),
        (denoise, ranks, [('rank_image', f'in{i + 1}') for i in range(n_echoes)]),
        (denoise, plot_noise, [('noise_images', 'noise_file')]),
        (ranks, plot_noise, [('out', 'rank_file')]),
        (ranks, outputnode, [('out', 'rank')]),
    ])  # fmt:skip
    return denoise


def _as_list(in_files):
    """Return a list, also for one file (which nipype takes out of its list).

    Examples
    --------
    >>> _as_list('echo1.nii.gz')
    ['echo1.nii.gz']
    >>> _as_list(['echo1.nii.gz', 'echo2.nii.gz'])
    ['echo1.nii.gz', 'echo2.nii.gz']

    """
    return [in_files] if isinstance(in_files, str) else in_files


def _add_svht(workflow, inputnode, outputnode, plot_noise, shape, omp_nthreads):
    """Denoise each echo on its own with svht_denoise."""
    from fmripost.interfaces.complex import CartesianToPolar, PolarToCartesian
    from fmripost.interfaces.denoising import AverageImages, SVHTDenoise

    has_phase = 'phase' in inputnode.interface._fields

    def _denoise_node(name):
        return pe.MapNode(
            # The real and imaginary parts are signed, with Gaussian noise
            SVHTDenoise(vst=not has_phase, nthreads=omp_nthreads),
            iterfield=['in_file'],
            name=name,
            n_procs=omp_nthreads,
            # About 9 bytes in svht_denoise's own benchmark (297 volumes)
            mem_gb=_series_mem_gb(shape, 10),
        )

    if not has_phase:
        denoise = _denoise_node('denoise_magnitude')
        workflow.connect([
            (inputnode, denoise, [('magnitude', 'in_file')]),
            (denoise, outputnode, [
                ('out_file', 'magnitude'),
                ('noise_image', 'noise'),
                ('rank_image', 'rank'),
            ]),
            (denoise, plot_noise, [
                ('noise_image', 'noise_file'),
                ('rank_image', 'rank_file'),
            ]),
        ])  # fmt:skip
        return

    to_cartesian = pe.MapNode(
        PolarToCartesian(),
        iterfield=['magnitude', 'phase'],
        name='to_cartesian',
        mem_gb=_series_mem_gb(shape, 28),
    )
    to_polar = pe.MapNode(
        CartesianToPolar(),
        iterfield=['real', 'imaginary'],
        name='to_polar',
        mem_gb=_series_mem_gb(shape, 28),
    )
    workflow.connect([
        (inputnode, to_cartesian, [('magnitude', 'magnitude'), ('phase', 'phase')]),
        (to_polar, outputnode, [('magnitude', 'magnitude'), ('phase', 'phase')]),
    ])  # fmt:skip

    parts = [_denoise_node(f'denoise_{part}') for part in ('real', 'imaginary')]
    for part, denoise in zip(('real', 'imaginary'), parts, strict=True):
        workflow.connect([
            (to_cartesian, denoise, [(part, 'in_file')]),
            (denoise, to_polar, [('out_file', part)]),
        ])  # fmt:skip

    for field in ('noise', 'rank'):
        # The maps of both parts, paired by echo
        pair = pe.Node(
            niu.Merge(2, axis='hstack'),
            name=f'pair_{field}',
            run_without_submitting=True,
        )
        average = pe.MapNode(
            AverageImages(),
            iterfield=['in_files'],
            name=f'average_{field}',
            mem_gb=0.3,
        )
        workflow.connect([
            *[
                (denoise, pair, [(f'{field}_image', f'in{i}')])
                for i, denoise in enumerate(parts, start=1)
            ],
            (pair, average, [('out', 'in_files')]),
            (average, outputnode, [('out_file', field)]),
            (average, plot_noise, [('out_file', f'{field}_file')]),
        ])  # fmt:skip
