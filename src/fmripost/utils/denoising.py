"""Tensor-based thermal denoising of multi-echo series.

:func:`denoise_tensor` denoises local patches of all echoes together. A patch is a tensor
of voxels, echoes and volumes. As Olesen et al. (2022) do, it is projected in turn on its
signal components over the echoes and over the voxels, and the components that remain over
time are kept or removed. Signal that the echoes share is thus separated from noise with
the data of all of them, whereas their different weightings (T2* decay) are kept.

This is not tMPPCA. The noise level is not found by fitting the Marchenko-Pastur
distribution, but with the median estimator of Gavish and Donoho (2014), and the
components over time are shrunk with their optimal rule (2017), as ``svht_denoise`` does.

Complex data have Gaussian noise. Their mean phase over time is removed from each voxel
and echo first, and restored afterwards: it differs between voxels and echoes, so it would
add components. Phase changes over time are kept. Magnitude data have Rician noise, so they
are variance-stabilized first (Foi, 2011), and the inverse transform removes the noise floor.

The real and imaginary parts of complex data are denoised separately, unless it is turned off.
Once the mean phase is removed, small changes of the magnitude are in the real part, and small
changes of the phase in the imaginary part, so each of them only has to exceed the noise of one
part. On a five-echo run, more of small phase changes was kept than by decomposing complex
values, and the temporal signal-to-noise ratio was slightly higher.

The noise level can be measured in scans without excitation (noRF) instead of estimated
(:func:`noise_from_scans`).

Two limits, seen on a five-echo run with noise-only scans to compare with:

* Many signal components raise the median, so the noise level can be too high: by about 30%
  in the first echo there, and up to 5% in the others. Leaving out the components found, and
  estimating it again, made it too low instead, as real noise is slightly correlated between
  voxels. Measuring it in noise scans avoids this.
* Without the phase, voxels whose signal is below the noise level can become 0 in all
  volumes, mostly in late echoes. With the phase, they keep a low signal.

References
----------
* Foi A (2011). Noise estimation and removal in MR imaging: the variance-stabilization
  approach. IEEE ISBI. https://doi.org/10.1109/ISBI.2011.5872758
* Gavish M, Donoho DL (2014). The optimal hard threshold for singular values is 4/sqrt(3).
  IEEE Trans Inf Theory. https://doi.org/10.1109/TIT.2014.2323359
* Gavish M, Donoho DL (2017). Optimal shrinkage of singular values.
  IEEE Trans Inf Theory. https://doi.org/10.1109/TIT.2017.2653801
* Olesen JL, et al. (2022). Tensor denoising of multidimensional MRI data.
  Magn Reson Med. https://doi.org/10.1002/mrm.29478

.. autofunction:: denoise_tensor
.. autofunction:: estimate_tensor_mem_gb
.. autofunction:: noise_levels
.. autofunction:: noise_from_scans
.. autoclass:: RicianStabilizer

"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

#: Fewest volumes with which a noise level is estimated
MIN_VOLUMES = 10
#: Patches decomposed together by one thread
BATCH_SIZE = 8
#: Ratios of the estimated to the measured noise level that are not suspicious
NOISE_RATIOS = (0.8, 1.25)


def estimate_tensor_mem_gb(
    shape: Sequence[int],
    n_echoes: int,
    *,
    extent: int = 5,
    num_threads: int = 1,
) -> float:
    """Estimate the peak memory, in GB, of :class:`~fmripost.interfaces.denoising.TensorDenoise`.

    The echoes are kept in a file, so memory grows with one echo (while it is read or
    written) or with one slab of all echoes (while it is denoised), whichever is larger.

    Examples
    --------
    >>> round(estimate_tensor_mem_gb((110, 110, 72, 243), 5, num_threads=8), 1)
    6.0

    """
    nvols = int(shape[3]) if len(shape) > 3 else 1
    n_slab = float(np.prod(shape[:2], dtype='f8')) * min(extent, shape[2]) * n_echoes * nvols
    n_echo = float(np.prod(shape[:3], dtype='f8')) * nvols
    n_batch = float(extent**3) * n_echoes * nvols * BATCH_SIZE
    # Complex64 slab, its rearranged copy and the sums; complex128 copies in each thread
    denoise = 32 * n_slab + 16 * 8 * n_batch * num_threads
    return 0.5 + max(denoise, 28 * n_echo) / 1024**3


@lru_cache(maxsize=1024)
def _mp_median(beta: float) -> float:
    """Median of the Marchenko-Pastur distribution with aspect ratio ``beta`` (0 to 1).

    Examples
    --------
    >>> round(_mp_median(1.0), 3)  # 1 / 2.858 ** 2 * (4 / 3 ** 0.5) ** 2, in the 2014 paper
    0.653

    """
    from scipy.integrate import quad
    from scipy.optimize import brentq

    center, width = 1 + beta, 2 * beta**0.5

    # With x = center + width * cos(angle), the density has no singular slope at its ends
    def _density(angle):
        # Never 0 when beta is 1, as quad does not evaluate the ends of the interval
        x = center + width * np.cos(angle)
        return (width * np.sin(angle)) ** 2 / (2 * np.pi * beta * x)

    angle = brentq(lambda angle: quad(_density, 0, angle)[0] - 0.5, 0, np.pi)
    return float(center + width * np.cos(angle))


def _decompose(data):
    """Decompose matrices of shape (batch, rows, columns) over their rows.

    Returns the squared singular values, in descending order, and the left singular
    vectors. There are as many as rows.
    """
    values, vectors = np.linalg.eigh(data @ data.conj().swapaxes(1, 2))
    return np.maximum(values[:, ::-1], 0), vectors[:, :, ::-1]


def _noise_variance(values, n_rows, n_cols: int):
    """Estimate the noise variance of matrices from their squared singular values.

    ``n_rows`` counts the rows with data of each matrix. ``values`` may hold more values
    than the matrices have singular values; the surplus ones, which are 0, are ignored.
    """
    variance = np.zeros(len(values))
    for n_row in np.unique(n_rows):
        small, large = sorted((int(n_row), n_cols))
        if small < 2:
            continue

        these = n_rows == n_row
        median = np.median(values[these, :small], axis=1)
        variance[these] = median / (large * _mp_median(small / large))

    return variance


def _upper_edge(variance, n_rows, n_cols):
    """Return the largest squared singular value expected of noise alone."""
    return variance * (np.sqrt(n_rows) + np.sqrt(n_cols)) ** 2


def _shrinkage(values, variance, n_rows, n_cols: int):
    """Return the factors that shrink singular values optimally (Frobenius loss)."""
    variance = variance[:, np.newaxis]
    n_rows = n_rows[:, np.newaxis]
    keep = (values > _upper_edge(variance, n_rows, n_cols)) & (variance > 0)
    squared = (values - (n_rows + n_cols) * variance) ** 2 - 4 * n_rows * n_cols * variance**2
    factors = np.sqrt(np.maximum(squared, 0)) / np.where(keep, values, 1)
    return np.where(keep, factors, 0)


def _project(vectors, keep):
    """Zero the vectors that are not kept, and leave out those no matrix keeps."""
    n_kept = max(int(keep.sum(axis=1).max()), 1)
    return (vectors * keep[:, np.newaxis])[:, :, :n_kept]


def _denoise_patches(data, n_voxels, variance=None):
    """Denoise patches of shape (batch, voxels, echoes, volumes).

    ``n_voxels`` counts the voxels with data of each patch; the others must be 0. The noise
    ``variance`` of a value is estimated in each patch if it is not known.

    Returns the denoised patches, their noise variance and the number of components kept.
    """
    n_batch, n_vox, n_echoes, n_vols = data.shape

    if variance is None:
        # Noise level, from the voxels against the volumes of all echoes
        matrix = data.reshape(n_batch, n_vox, n_echoes * n_vols)
        if n_vox <= n_echoes * n_vols:
            values = np.linalg.eigvalsh(matrix @ matrix.conj().swapaxes(1, 2))
        else:
            values = np.linalg.eigvalsh(matrix.conj().swapaxes(1, 2) @ matrix)

        variance = _noise_variance(np.maximum(values[:, ::-1], 0), n_voxels, n_echoes * n_vols)
    else:
        variance = np.full(n_batch, float(variance))

    # Signal components over the echoes. A single echo is always kept
    core = data.transpose(0, 2, 1, 3).reshape(n_batch, n_echoes, n_vox * n_vols)
    echo_vectors = None
    n_echo_kept = np.ones(n_batch)
    if n_echoes > 1:
        values, echo_vectors = _decompose(core)
        keep = values > _upper_edge(variance, n_echoes, n_voxels * n_vols)[:, np.newaxis]
        n_echo_kept = np.maximum(keep.sum(axis=1), 1)
        echo_vectors = _project(echo_vectors, keep)
        core = echo_vectors.conj().swapaxes(1, 2) @ core

    n_echo_max = core.shape[1]

    # Signal components over the voxels
    core = core.reshape(n_batch, n_echo_max, n_vox, n_vols)
    core = core.transpose(0, 2, 1, 3).reshape(n_batch, n_vox, n_echo_max * n_vols)
    values, voxel_vectors = _decompose(core)
    keep = values > _upper_edge(variance, n_voxels, n_echo_kept * n_vols)[:, np.newaxis]
    n_voxel_kept = np.maximum(keep.sum(axis=1), 1)
    voxel_vectors = _project(voxel_vectors, keep)
    core = voxel_vectors.conj().swapaxes(1, 2) @ core
    n_voxel_max = core.shape[1]

    # Shrink the components over time
    core = core.reshape(n_batch, n_voxel_max * n_echo_max, n_vols)
    transpose = core.shape[1] > n_vols
    if transpose:
        core = core.swapaxes(1, 2)

    values, vectors = _decompose(core)
    factors = _shrinkage(values, variance, n_voxel_kept * n_echo_kept, n_vols)
    core = (vectors * factors[:, np.newaxis]) @ (vectors.conj().swapaxes(1, 2) @ core)
    if transpose:
        core = core.swapaxes(1, 2)

    # Back to voxels, echoes and volumes
    core = voxel_vectors @ core.reshape(n_batch, n_voxel_max, n_echo_max * n_vols)
    core = core.reshape(n_batch, n_vox, n_echo_max, n_vols).transpose(0, 2, 1, 3)
    core = core.reshape(n_batch, n_echo_max, n_vox * n_vols)
    if echo_vectors is not None:
        core = echo_vectors @ core

    denoised = core.reshape(n_batch, n_echoes, n_vox, n_vols).transpose(0, 2, 1, 3)
    return denoised, variance, (factors > 0).sum(axis=1)


def _denoise_parts(data, n_voxels, variance=None):
    """Denoise the real and imaginary parts of patches separately.

    Takes and returns the same as :func:`_denoise_patches`. The variance is that of complex
    values, so twice that of a part, and the number of components is that of a part. Both are
    means of the two parts. A part without a noise level is kept as it is, and left out.
    """
    if variance is not None:
        variance = variance / 2

    parts, variances, ranks = [], [], []
    for part in (data.real, data.imag):
        denoised, part_variance, rank = _denoise_patches(part, n_voxels, variance)
        has_noise = (part_variance > 0)[:, np.newaxis, np.newaxis, np.newaxis]
        parts.append(np.where(has_noise, denoised, part))
        variances.append(part_variance)
        ranks.append(rank)

    variances, ranks = np.array(variances), np.array(ranks)
    n_denoised = np.maximum((variances > 0).sum(axis=0), 1)
    return (
        parts[0] + 1j * parts[1],
        2 * variances.sum(axis=0) / n_denoised,
        np.where(variances > 0, ranks, 0).sum(axis=0) / n_denoised,
    )


def _starts(size: int, extent: int, stride: int) -> list[int]:
    """Return where patches start along an axis, so that they cover all of it.

    Examples
    --------
    >>> _starts(10, 5, 2)
    [0, 2, 4, 5]
    >>> _starts(3, 5, 2)
    [0]

    """
    last = max(size - extent, 0)
    return sorted({*range(0, last, stride), last})


def _patch_indices(plane: Sequence[int], extents: Sequence[int], stride: int):
    """Return the voxels of each patch of a slab (patches by voxels), as flat indices."""
    n_slices, *sizes = plane
    corners = [_starts(size, extent, stride) for size, extent in zip(sizes, extents, strict=True)]
    corner_y, corner_x = (grid.ravel() for grid in np.meshgrid(*corners, indexing='ij'))
    z, y, x = (
        grid.ravel()
        for grid in np.meshgrid(
            np.arange(n_slices),
            np.arange(extents[0]),
            np.arange(extents[1]),
            indexing='ij',
        )
    )
    return np.ravel_multi_index(
        (
            np.broadcast_to(z, (corner_y.size, z.size)),
            corner_y[:, np.newaxis] + y,
            corner_x[:, np.newaxis] + x,
        ),
        tuple(plane),
    )


def _patch_extents(shape: Sequence[int], extent: int) -> tuple[int, int, int]:
    """Return the size of the patches along the (z, y, x) axes of ``data``."""
    return min(extent, shape[0]), min(extent, shape[2]), min(extent, shape[3])


def noise_levels(data, valid, *, extent: int = 5, rician: bool = False, pool=None):
    """Estimate the noise level of each echo, in patches that do not overlap.

    The echoes of a run usually have the same noise, but their images can be scaled
    differently. One map is made from all echoes, with a factor for each of them.

    Parameters
    ----------
    data
        Series of all echoes, with axes (z, echo, y, x, volume).
    valid
        Voxels with data, with axes (z, y, x).
    extent
        Width of the patches, in voxels.
    rician
        Whether the data are magnitudes. Their standard deviation is below the noise
        level where the signal is low, which is corrected with their mean.
    pool
        Executor for the patches of a slab.

    Returns
    -------
    noise_map
        Standard deviation of the noise (of the real part, for complex data) in every
        voxel, with axes (z, y, x), or ``None`` if no patch has noise.
    factors
        For each echo, the ratio of its noise level to the map.

    """
    from scipy.interpolate import NearestNDInterpolator
    from scipy.ndimage import gaussian_filter

    n_slices, n_echoes, n_y, n_x, n_vols = data.shape
    extents = _patch_extents(data.shape, extent)
    is_complex = np.iscomplexobj(data)
    patches = _patch_indices((extents[0], n_y, n_x), extents[1:], extent)
    run = map if pool is None else pool.map

    def _estimate(job):
        slab, these, n_voxels = job
        matrix = slab[these].astype('complex128' if is_complex else 'float64')
        if matrix.shape[1] <= n_vols:
            gram = matrix @ matrix.conj().swapaxes(1, 2)
        else:
            gram = matrix.conj().swapaxes(1, 2) @ matrix

        values = np.maximum(np.linalg.eigvalsh(gram)[:, ::-1], 0)
        level = np.sqrt(_noise_variance(values, n_voxels, n_vols) / (2 if is_complex else 1))
        if rician:
            mean = matrix.sum(axis=(1, 2)) / (n_voxels * n_vols)
            level = rician_stabilizer().noise_level(mean, level)

        return level

    centers, levels = [], []
    for start in _starts(n_slices, extents[0], extent):
        slab_valid = valid[start : start + extents[0]].ravel()
        n_voxels = slab_valid[patches].sum(axis=1)
        # Patches with few voxels have too few components for a noise level
        used = np.flatnonzero(n_voxels >= min(MIN_VOLUMES, patches.shape[1]))
        if not used.size:
            continue

        batches = np.array_split(used, int(np.ceil(used.size / BATCH_SIZE)))
        slab_levels = []
        for echo in range(n_echoes):
            slab = np.array(data[start : start + extents[0], echo]).reshape(-1, n_vols)
            slab[~slab_valid] = 0
            jobs = [(slab, patches[batch], n_voxels[batch]) for batch in batches]
            slab_levels.append(np.concatenate(list(run(_estimate, jobs))))

        levels.append(np.stack(slab_levels, axis=1))
        center = np.stack(np.unravel_index(patches[used], (extents[0], n_y, n_x)), axis=-1)
        centers.append(center.mean(axis=1) + [start, 0, 0])

    if not levels:
        return None, np.ones(n_echoes)

    levels = np.concatenate(levels)
    centers = np.concatenate(centers)
    used = (levels > 0).all(axis=1)
    if not used.any():
        return None, np.ones(n_echoes)

    levels, centers = levels[used], centers[used]
    ratios = levels / np.exp(np.log(levels).mean(axis=1, keepdims=True))
    factors = np.median(ratios, axis=0)
    level = np.median(levels / factors, axis=1)

    grid = np.stack(np.meshgrid(*map(np.arange, valid.shape), indexing='ij'), axis=-1)
    noise_map = NearestNDInterpolator(centers, level)(grid)
    return gaussian_filter(noise_map, extent / 2, mode='nearest'), factors


def noise_from_scans(scans, *, extent: int = 5):
    """Measure the noise level in scans without excitation (noRF).

    Parameters
    ----------
    scans
        Magnitudes of the noise-only scans, with axes (z, echo, y, x, volume), in the units of
        the data to denoise. Without signal, they follow a Rayleigh distribution, whose mean
        square is twice the variance of the real and imaginary parts. This does not hold if
        signal is left in them, or if coils were combined in a way that changes the
        distribution (e.g., the root of their sum of squares).
        Voxels that are 0 in all volumes are taken as masked.
    extent
        Width of the cubes of voxels whose mean square is taken, in voxels.

    Returns
    -------
    noise
        Standard deviation of the noise of the real (or imaginary) part, with axes
        (z, echo, y, x). Where there are no data around a voxel, it is the median of the echo.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> scans = np.hypot(*rng.normal(0, 3, (2, 9, 1, 9, 9, 3)))
    >>> round(float(np.median(noise_from_scans(scans))), 1)
    3.0

    """
    from scipy.ndimage import uniform_filter

    scans = np.asarray(scans)
    noise = np.zeros(scans.shape[:-1], dtype='float64')
    for echo in range(scans.shape[1]):
        scan = scans[:, echo]
        # In the other voxels, 0 is a magnitude like any other, e.g., a rounded one
        used = scan.any(axis=-1)
        # The mean square of each voxel, without a copy of the scan in double precision
        power = np.einsum('...v,...v->...', scan, scan, dtype='float64') / scan.shape[-1]
        power = uniform_filter(power, extent)
        count = uniform_filter(used.astype('float64'), extent)
        measured = count > 1e-6
        if not measured.any():
            raise ValueError(f'The noise scan of echo {echo + 1} has no data.')

        level = np.sqrt(np.maximum(power, 0) / (2 * np.where(measured, count, 1)))
        measured &= level > 0
        noise[:, echo] = np.where(measured, level, np.median(level[measured]))

    return noise


def _check_noise(noise, noise_map, factors, valid):
    """Warn if the measured noise level of an echo is far from the estimated one.

    Scans stored with another scale than the data would make all of it wrong.
    """
    low, high = NOISE_RATIOS
    for echo, factor in enumerate(factors):
        ratio = float(np.median(factor * noise_map[valid] / noise[:, echo][valid]))
        if not low <= ratio <= high:
            warnings.warn(
                (
                    f'The noise level estimated from echo {echo + 1} is {ratio:.2f} times the '
                    'one measured in its noise scan. Check that both are in the same units.'
                ),
                stacklevel=4,
            )


class RicianStabilizer:
    """Variance-stabilizing transform of magnitude data with Rician noise (Foi, 2011).

    Works on data divided by their noise level. :meth:`forward` gives data whose noise
    has a standard deviation close to 1 whatever the signal. :meth:`inverse` returns the
    signal whose transformed data have the given mean, which removes the noise floor. It is
    meant for denoised data, as estimates of that mean: noise left in them causes a small
    bias where the signal is close to 0, as signals cannot be negative.
    """

    #: Signal above which the transform is the data plus a constant
    LIMIT = 40.0

    def __init__(self):
        from scipy.integrate import cumulative_trapezoid, trapezoid
        from scipy.special import ive

        signal = np.concatenate([np.arange(0, 6, 0.01), np.arange(6, self.LIMIT + 0.05, 0.1)])
        half = signal**2 / 4
        self.signal = signal
        #: Mean and standard deviation of the magnitude, for each signal
        self.mean = np.sqrt(np.pi / 2) * ((1 + 2 * half) * ive(0, half) + 2 * half * ive(1, half))
        self.std = np.sqrt(2 + signal**2 - self.mean**2)
        # The slope of the transform is one over the standard deviation
        self._forward = cumulative_trapezoid(1 / self.std, self.mean, initial=0)

        # The mean of the transformed data, for each signal
        offsets = np.linspace(-9, 9, 1801)
        magnitude = np.maximum(signal[:, np.newaxis] + offsets, 0)
        density = (
            magnitude
            * np.exp(-((magnitude - signal[:, np.newaxis]) ** 2) / 2)
            * ive(0, magnitude * signal[:, np.newaxis])
        )
        density /= trapezoid(density, magnitude, axis=1)[:, np.newaxis]
        self._transformed_mean = trapezoid(self.forward(magnitude) * density, magnitude, axis=1)

    def forward(self, magnitude):
        """Transform magnitudes, in units of the noise level."""
        transformed = np.interp(magnitude, self.mean, self._forward)
        # Straight lines on both sides of the table
        below = np.minimum(magnitude - self.mean[0], 0) / self.std[0]
        above = np.maximum(magnitude - self.mean[-1], 0) / self.std[-1]
        return transformed + below + above

    def inverse(self, transformed):
        """Return the signal whose transformed magnitudes have these means."""
        signal = np.interp(transformed, self._transformed_mean, self.signal)
        above = np.maximum(transformed - self._transformed_mean[-1], 0) * self.std[-1]
        return signal + above

    def noise_level(self, mean, std):
        """Return the noise level of magnitudes with a given mean and standard deviation."""
        ratio = np.divide(mean, std, out=np.zeros_like(mean), where=std > 0)
        return std / np.interp(ratio, self.mean / self.std, self.std)


@lru_cache(maxsize=1)
def rician_stabilizer() -> RicianStabilizer:
    """Return the transform, whose tables are computed once."""
    return RicianStabilizer()


def denoise_tensor(
    data,
    *,
    extent: int = 5,
    stride: int = 2,
    num_threads: int = 1,
    separate_parts: bool | None = None,
    noise=None,
):
    """Denoise the echoes of a series together, in place.

    Overlapping patches are denoised, and averaged where they overlap. The result does not
    depend on the number of threads.

    Parameters
    ----------
    data
        Series of all echoes, with axes (z, echo, y, x, volume): complex, or real
        magnitudes. It can be a memory map, as only a slab is read at a time. The denoised
        series are written into it. Voxels without data in some echo are left as they are.
    extent
        Width of the patches, in voxels.
    stride
        Distance between patches, in voxels.
    num_threads
        How many threads decompose patches.
    separate_parts
        Whether to denoise the real and imaginary parts of complex data separately, after
        the mean phase is removed. By default, they are, if the data are complex.
    noise
        Standard deviation of the noise (of the real part, for complex data), if it is known,
        e.g., from :func:`noise_from_scans`, with axes (z, echo, y, x). Otherwise, it is
        estimated from the data.

    Returns
    -------
    noise
        Standard deviation of the noise (of the real part, for complex data) of each echo,
        with axes (z, echo, y, x).
    rank
        Number of components over time retained in each voxel, with axes (z, y, x). With
        ``separate_parts``, the mean of the parts that were denoised.

    """
    from threadpoolctl import threadpool_limits

    if data.shape[-1] < MIN_VOLUMES:
        raise ValueError(
            f'Thermal denoising needs at least {MIN_VOLUMES} volumes, not {data.shape[-1]}.'
        )

    if not 1 <= stride <= extent:
        raise ValueError(f'The stride ({stride}) must be between 1 and the extent ({extent}).')

    if separate_parts is None:
        separate_parts = np.iscomplexobj(data)
    elif separate_parts and not np.iscomplexobj(data):
        raise ValueError('Only complex data have parts to denoise separately.')

    if noise is not None:
        noise = np.asarray(noise, dtype='float64')
        if noise.shape != data.shape[:-1]:
            raise ValueError(f'The noise has shape {noise.shape}, not {data.shape[:-1]}.')

        if not (np.isfinite(noise) & (noise > 0)).all():
            raise ValueError('The noise level must be positive and finite in all voxels.')

    # The patches are decomposed in parallel, so each decomposition runs in one thread
    with threadpool_limits(1), ThreadPoolExecutor(max(num_threads, 1)) as pool:
        return _denoise_slabs(data, extent, stride, pool, separate_parts, noise)


def _denoise_slabs(data, extent: int, stride: int, pool, separate_parts: bool, known=None):
    """Denoise ``data`` slab by slab (see :func:`denoise_tensor`)."""
    n_slices, n_echoes, n_y, n_x, n_vols = data.shape
    is_complex = np.iscomplexobj(data)

    # Voxels with data that change over time, in every echo
    valid = np.stack(
        [(data[z] != data[z][..., :1]).any(axis=-1).all(axis=0) for z in range(n_slices)]
    )
    noise = np.zeros((n_slices, n_echoes, n_y, n_x), dtype='float32')
    rank = np.zeros((n_slices, n_y, n_x), dtype='float32')
    noise_map, factors = noise_levels(
        data,
        valid,
        extent=extent,
        rician=not is_complex,
        pool=pool,
    )
    if known is None and noise_map is None:
        return noise, rank

    # What the noise of each echo is divided by, to be equal in all of them
    variance = None
    if known is None:
        scales = np.broadcast_to(factors[:, np.newaxis, np.newaxis], noise.shape)
    else:
        # A measured level can be used where there is too little data to estimate one
        if noise_map is not None:
            _check_noise(known, noise_map, factors, valid)

        scales, noise_map = known, np.ones(valid.shape)
        # A complex value has the variance of two parts
        variance = 2.0 if is_complex else 1.0

    def _prepare(z):
        """Read a slice as (voxels, echoes, volumes), with equal Gaussian noise."""
        series = np.array(data[z])
        scale = scales[z]
        if is_complex:
            mean = series.mean(axis=-1, dtype='complex128', keepdims=True)
            rotation = np.exp(1j * np.angle(mean))
            series = series * (rotation.conj() / scale[..., np.newaxis]).astype(data.dtype)
        else:
            rotation = None
            level = (scale * noise_map[z])[..., np.newaxis]
            series = rician_stabilizer().forward(series / level).astype(data.dtype)

        series[:, ~valid[z]] = 0
        return series.transpose(1, 2, 0, 3).reshape(-1, n_echoes, n_vols), rotation

    def _restore(z, series, rotation, covered):
        """Write a denoised slice into the data."""
        scale = scales[z]
        series = series.reshape(n_y, n_x, n_echoes, n_vols).transpose(2, 0, 1, 3)
        if is_complex:
            series = series * (rotation * scale[..., np.newaxis])
        else:
            level = (scale * noise_map[z])[..., np.newaxis]
            series = rician_stabilizer().inverse(series) * level

        original = np.array(data[z])
        original[:, covered] = series[:, covered]
        data[z] = original

    denoise_batch = _denoise_parts if separate_parts else _denoise_patches

    def _denoise(job):
        slab, these, n_voxels = job
        return denoise_batch(
            slab[these].astype('complex128' if is_complex else 'float64'),
            n_voxels,
            variance,
        )

    extents = _patch_extents(data.shape, extent)
    patches = _patch_indices((extents[0], n_y, n_x), extents[1:], stride)
    starts = _starts(n_slices, extents[0], stride)
    n_plane = n_y * n_x
    slices = {}
    sums = np.zeros((extents[0], n_plane, n_echoes, n_vols), dtype=data.dtype)
    counts, variances, ranks = np.zeros((3, extents[0], n_plane))
    for start, following in zip(starts, [*starts[1:], n_slices], strict=True):
        stop = start + extents[0]
        for z in range(start, stop):
            if z not in slices:
                slices[z] = _prepare(z)

        slab = np.concatenate([slices[z][0] for z in range(start, stop)])
        slab_valid = valid[start:stop].ravel()
        n_voxels = slab_valid[patches].sum(axis=1)
        used = np.flatnonzero(n_voxels >= min(MIN_VOLUMES, patches.shape[1]))
        batches = np.array_split(used, int(np.ceil(used.size / BATCH_SIZE))) if used.size else []
        flat_sums = sums.reshape(-1, n_echoes, n_vols)
        flat_maps = [array.reshape(-1) for array in (counts, variances, ranks)]
        # A few batches per thread at a time, so that finished patches do not pile up
        step = 4 * pool._max_workers
        for first in range(0, len(batches), step):
            group = batches[first : first + step]
            jobs = [(slab, patches[batch], n_voxels[batch]) for batch in group]
            for batch, results in zip(group, pool.map(_denoise, jobs), strict=True):
                for patch, denoised, level, n_kept in zip(batch, *results, strict=True):
                    if level <= 0:
                        continue

                    voxels = patches[patch]
                    flat_sums[voxels] += denoised.astype(data.dtype)
                    for flat, value in zip(flat_maps, (1, level, n_kept), strict=True):
                        flat[voxels] += value

        # No later patch covers the slices before the next slab
        for z in range(start, following):
            index = z - start
            count = np.maximum(counts[index], 1)
            covered = (counts[index] > 0).reshape(n_y, n_x) & valid[z]
            rotation = slices.pop(z)[1]
            _restore(z, sums[index] / count[:, np.newaxis, np.newaxis], rotation, covered)
            rank[z] = np.where(covered, (ranks[index] / count).reshape(n_y, n_x), 0)
            level = np.sqrt((variances[index] / count).reshape(n_y, n_x))
            level = level / 2**0.5 if is_complex else noise_map[z]
            noise[z] = np.where(covered, level * scales[z], 0)

        shift = following - start
        for array in (sums, counts, variances, ranks):
            array[: extents[0] - shift] = array[shift:].copy()
            array[extents[0] - shift :] = 0

    return noise, rank
