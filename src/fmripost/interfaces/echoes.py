"""Combine the echoes of a multi-echo run with fMRIPrep's echo-combination weights.

fMRIPrep writes the weights tedana combined the echoes with as a 4D image in the BOLD
reference: one volume per echo, in the order of the ``EchoTime`` list of its sidecar.
In every voxel with signal they sum to 1; elsewhere they are all 0. The fMRIPost tools
resample them, and each echo, to an output space, and combine the echoes there.

.. autoclass:: CombineEchoes
.. autofunction:: check_echo_weights
.. autofunction:: read_echo_time
.. autofunction:: match_echoes

"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    InputMultiObject,
    SimpleInterface,
    TraitedSpec,
    traits,
)
from nipype.utils.filemanip import fname_presuffix

#: How far the weights of a voxel may sum from 1
SUM_TOLERANCE = 1e-3
#: How far, in seconds, an echo time may be from the weights' to match
TE_TOLERANCE = 1e-5


def read_echo_time(bold_file: str | Path) -> float | None:
    """Read ``EchoTime`` from the sidecar next to a series, or ``None`` if it has none.

    Examples
    --------
    >>> read_echo_time('/nonexistent/sub-01_echo-1_bold.nii.gz') is None
    True

    """
    path = Path(bold_file)
    stem = path.name.split('.')[0]
    sidecar = path.with_name(f'{stem}.json')
    if not sidecar.exists():
        return None

    echo_time = json.loads(sidecar.read_text()).get('EchoTime')
    return float(echo_time) if echo_time is not None else None


def weight_echo_times(weights_file: str | Path) -> list[float]:
    """Read the ``EchoTime`` list of a weights map's sidecar, in volume order."""
    path = Path(weights_file)
    sidecar = path.with_name(f'{path.name.split(".")[0]}.json')
    if not sidecar.exists():
        raise ValueError(f'The echo-combination weights {path} have no sidecar ({sidecar.name}).')

    echo_times = json.loads(sidecar.read_text()).get('EchoTime')
    if not isinstance(echo_times, list) or not echo_times:
        raise ValueError(
            f'The sidecar of the echo-combination weights {path} has no EchoTime list.'
        )

    return [float(echo_time) for echo_time in echo_times]


def match_echoes(
    echo_times: Sequence[float | None],
    weights_echo_times: Sequence[float],
    *,
    weights_file: str = 'the echo-combination weights',
) -> list[int]:
    """Return, for each echo, the volume of the weights that belongs to it.

    Echoes with a known echo time are matched to volumes by it. Echoes whose time is
    unknown (``None``) take the remaining volumes in order. Then the echo times of the
    volumes must increase from echo to echo, as the echo numbers do, so that no echo
    can be matched to another's weights.

    Examples
    --------
    >>> match_echoes([0.03, 0.01, 0.02], [0.01, 0.02, 0.03])
    [2, 0, 1]
    >>> match_echoes([None, None], [0.01, 0.02])
    [0, 1]
    >>> match_echoes([None, 0.01, None], [0.03, 0.01, 0.02])
    Traceback (most recent call last):
    ...
    ValueError: The echo times of some echoes are unknown, ...

    """
    if len(echo_times) != len(weights_echo_times):
        raise ValueError(
            f'{weights_file} has {len(weights_echo_times)} volumes, for {len(echo_times)} echoes.'
        )

    volumes = [
        None if echo_time is None else _match_time(echo_time, weights_echo_times, weights_file)
        for echo_time in echo_times
    ]
    known = [volume for volume in volumes if volume is not None]
    if len(set(known)) != len(known):
        raise ValueError(f'Two echoes match the same volume of {weights_file}.')

    if len(known) == len(volumes):
        return volumes

    remaining = iter(index for index in range(len(volumes)) if index not in known)
    volumes = [next(remaining) if volume is None else volume for volume in volumes]
    times = [weights_echo_times[volume] for volume in volumes]
    if any(later <= earlier for earlier, later in zip(times, times[1:], strict=False)):
        raise ValueError(
            'The echo times of some echoes are unknown, and matching the others to '
            f'{weights_file} does not put its volumes in echo order: echo times '
            f'{list(echo_times)}, volumes with echo times {list(weights_echo_times)}.'
        )

    return volumes


def _match_time(echo_time: float, weights_echo_times: Sequence[float], weights_file: str) -> int:
    """Return the one volume of the weights with ``echo_time``."""
    matches = [
        index
        for index, weights_time in enumerate(weights_echo_times)
        if abs(weights_time - echo_time) <= TE_TOLERANCE
    ]
    if len(matches) != 1:
        raise ValueError(
            f'Echo time {echo_time} matches {len(matches)} volumes of {weights_file}, '
            f'whose echo times are {list(weights_echo_times)}.'
        )

    return matches[0]


def check_echo_weights(weights_file: str | Path, echo_times: Sequence[float | None]) -> list[int]:
    """Check fMRIPrep's echo-combination weights against the echoes they combine.

    The weights must have one volume per echo, an ``EchoTime`` list in their sidecar
    that matches the echoes', and sum to 1 (within :data:`SUM_TOLERANCE`) in every
    voxel where any is above 0.

    Returns
    -------
    volumes
        For each echo, the volume of the weights that belongs to it (see
        :func:`match_echoes`).

    Raises
    ------
    ValueError
        If any check fails, naming the weights file.

    """
    import nibabel as nb
    import numpy as np

    weights_file = str(weights_file)
    img = nb.load(weights_file)
    nvols = img.shape[3] if len(img.shape) > 3 else 1
    weights_times = weight_echo_times(weights_file)
    if nvols != len(weights_times):
        raise ValueError(
            f'{weights_file} has {nvols} volumes, but its sidecar lists '
            f'{len(weights_times)} echo times.'
        )

    volumes = match_echoes(echo_times, weights_times, weights_file=weights_file)

    data = np.asanyarray(img.dataobj, dtype='float32')
    if (data < 0).any():
        raise ValueError(f'{weights_file} has negative weights.')

    sums = data.sum(axis=3)
    deviation = np.abs(sums[sums > 0] - 1)
    if deviation.size and deviation.max() > SUM_TOLERANCE:
        raise ValueError(
            f'The weights in {weights_file} do not sum to 1 in '
            f'{int((deviation > SUM_TOLERANCE).sum())} voxels (largest difference: '
            f'{deviation.max():.3g}).'
        )

    return volumes


class _CombineEchoesInputSpec(BaseInterfaceInputSpec):
    in_files = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='Series of each echo, on one grid',
    )
    weights = File(exists=True, mandatory=True, desc='4D weights, on the same grid')
    weight_volumes = traits.List(
        traits.Int,
        mandatory=True,
        desc='The volume of the weights that belongs to each of in_files',
    )


class _CombineEchoesOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Combined series')


class CombineEchoes(SimpleInterface):
    """Combine the echoes of a series with per-voxel weights.

    ``combined = sum_e(w_e * echo_e) / sum_e(w_e)`` where the weights sum to more than
    0, and 0 elsewhere. Dividing by the sum restores weights that sum to 1 after
    interpolation, which mixes voxels with and without signal at the edge of the
    brain. Echoes are read one at a time, so memory grows with one echo, not all.
    """

    input_spec = _CombineEchoesInputSpec
    output_spec = _CombineEchoesOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        import numpy as np

        in_files = list(self.inputs.in_files)
        volumes = list(self.inputs.weight_volumes)
        if len(volumes) != len(in_files):
            raise ValueError(f'{len(volumes)} weight volumes for {len(in_files)} echoes.')

        weights_img = nb.load(self.inputs.weights)
        weights = np.asanyarray(weights_img.dataobj, dtype='float32')
        if weights.ndim != 4 or max(volumes) >= weights.shape[3]:
            raise ValueError(
                f'{self.inputs.weights} has shape {weights.shape}; volumes {volumes} needed.'
            )

        first = nb.load(in_files[0])
        if first.shape[:3] != weights.shape[:3]:
            raise ValueError(
                f'The echoes ({first.shape[:3]}) and the weights ({weights.shape[:3]}) '
                'are on different grids.'
            )

        total = weights[..., volumes].sum(axis=3)
        combined = None
        for in_file, volume in zip(in_files, volumes, strict=True):
            img = nb.load(in_file)
            if img.shape != first.shape:
                raise ValueError(f'{in_file} has shape {img.shape}, not {first.shape}.')

            data = np.asanyarray(img.dataobj, dtype='float32')
            if data.ndim == 3:
                data = data[..., np.newaxis]

            weighted = data * weights[..., volume, np.newaxis]
            combined = weighted if combined is None else combined + weighted
            del data, weighted

        has_weight = total > 0
        combined[has_weight] /= total[has_weight, np.newaxis]
        combined[~has_weight] = 0
        if len(first.shape) == 3:
            combined = combined[..., 0]

        header = first.header.copy()
        header.set_data_dtype('float32')
        header.set_slope_inter(1, 0)
        out_file = fname_presuffix(in_files[0], suffix='_combined', newpath=runtime.cwd)
        nb.Nifti1Image(combined, first.affine, header).to_filename(out_file)
        self._results['out_file'] = out_file
        return runtime
