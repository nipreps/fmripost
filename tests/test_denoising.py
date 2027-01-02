"""Tests for thermal denoising (algorithm, interfaces and workflow)."""

import itertools
import shutil
import subprocess

import nibabel as nb
import numpy as np
import pytest

from fmripost.interfaces.complex import CartesianToPolar, PolarToCartesian
from fmripost.interfaces.denoising import (
    AverageImages,
    SVHTDenoise,
    TensorDenoise,
    ThermalNoisePlot,
)
from fmripost.utils import denoising
from fmripost.utils.misc import check_deps
from fmripost.workflows.denoising import init_thermal_denoise_wf

SHAPE = (12, 11, 8)
NVOLS = 40
ECHO_TIMES = np.array([0.015, 0.035, 0.055])
AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])


def _simulate(sigma=40.0, seed=0, nvols=NVOLS):
    """Complex echoes (x, y, z, echo, volume), without and with noise.

    The background phase wraps and grows with the echo time, and the phase of half the
    voxels changes over time.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(nvols)
    x = np.linspace(-1, 1, SHAPE[0])[:, None, None] * np.ones(SHAPE)
    te = ECHO_TIMES[:, None]
    s0 = (1000 + 200 * x)[..., None, None]
    r2 = 25 + 3 * np.sin(2 * np.pi * t / 9) * (x > 0)[..., None, None]
    field = 20 * x[..., None, None] + np.sin(2 * np.pi * t / 14) * (x < 0)[..., None, None]
    clean = s0 * np.exp(-te * r2 + 2j * np.pi * te * field)
    noise = rng.normal(0, sigma, (2, *clean.shape))
    return clean, clean + noise[0] + 1j * noise[1]


def _to_data(series, dtype):
    """Put (x, y, z, echo, volume) in the order of denoise_tensor."""
    return series.transpose(2, 3, 1, 0, 4).astype(dtype)


def _write(path, data):
    nb.Nifti1Image(np.asarray(data, dtype='float32'), AFFINE).to_filename(path)
    return str(path)


def _write_echoes(folder, series):
    magnitude = [
        _write(folder / f'mag{echo}.nii.gz', np.abs(series[..., echo, :]))
        for echo in range(series.shape[3])
    ]
    phase = [
        _write(folder / f'phase{echo}.nii.gz', np.angle(series[..., echo, :]))
        for echo in range(series.shape[3])
    ]
    return magnitude, phase


def _load(files):
    return np.stack([nb.load(file).get_fdata() for file in files], axis=3)


def _error(data, truth):
    return np.sqrt(np.mean(np.abs(data - truth) ** 2))


@pytest.mark.parametrize('beta', [0.05, 0.3, 0.9])
def test_mp_median(beta):
    """The median matches the singular values of large noise matrices."""
    n_cols = 1200
    n_rows = int(beta * n_cols)
    noise = np.random.default_rng(0).normal(size=(n_rows, n_cols))
    median = np.median(np.linalg.eigvalsh(noise @ noise.T)) / n_cols
    assert denoising._mp_median(n_rows / n_cols) == pytest.approx(median, rel=0.02)


def test_denoise_tensor_complex():
    """Complex denoising removes noise, keeps phase changes, and beats separate echoes."""
    clean, noisy = _simulate()
    clean = _to_data(clean, 'complex64')
    noisy = _to_data(noisy, 'complex64')
    together = noisy.copy()
    noise, rank = denoising.denoise_tensor(together)
    separate = noisy.copy()
    for echo in range(len(ECHO_TIMES)):
        denoising.denoise_tensor(separate[:, echo : echo + 1])

    assert _error(together, clean) < 0.8 * _error(separate, clean)
    assert _error(together, clean) < 0.25 * _error(noisy, clean)
    assert noise.shape == (SHAPE[2], len(ECHO_TIMES), SHAPE[1], SHAPE[0])
    np.testing.assert_allclose(np.median(noise, axis=(0, 2, 3)), 40, rtol=0.05)
    assert rank.min() >= 1

    # The phase changes over time in half of the voxels survive
    voxels = (slice(2, 6), 2, slice(2, 9), slice(1, 4))
    change, truth = (
        np.angle(data[voxels] * data[voxels].mean(axis=-1, keepdims=True).conj()).mean((0, 1, 2))
        for data in (together, clean)
    )
    assert np.corrcoef(change, truth)[0, 1] > 0.98
    assert change.std() == pytest.approx(truth.std(), rel=0.1)


def _noise_scans(sigma=40.0, seed=1, nvols=3):
    """Magnitudes without signal (x, y, z, echo, volume)."""
    rng = np.random.default_rng(seed)
    return np.hypot(*rng.normal(0, sigma, (2, *SHAPE, len(ECHO_TIMES), nvols)))


def _small_effect(data, clean, unit):
    """Estimate a change in one voxel over time, along a direction relative to the signal."""
    regressor = np.where(np.arange(data.shape[-1]) // 10 % 2, 0.5, -0.5)
    regressor -= regressor.mean()
    mean = clean.mean(axis=-1, keepdims=True)
    return ((data / mean) * np.conj(unit)).real @ regressor / (regressor @ regressor)


@pytest.mark.parametrize('unit', [1j, 1], ids=['phase', 'magnitude'])
def test_denoise_tensor_separate_parts(unit):
    """Small changes in the phase or magnitude of one voxel are kept better by parts."""
    nvols = 120
    task = np.where(np.arange(nvols) // 10 % 2, 0.5, -0.5)
    effect = 3 * ECHO_TIMES[:, None] * task * unit
    kept = {False: [], True: []}
    for seed in range(3):
        clean, noisy = _simulate(sigma=20, seed=seed, nvols=nvols)
        noise = noisy - clean
        before = clean[6, 5, 4].copy()
        clean[6, 5] *= np.exp(effect)
        truth = _small_effect(clean[6, 5, 4], clean[6, 5, 4], unit)
        truth -= _small_effect(before, clean[6, 5, 4], unit)
        for separate_parts, results in kept.items():
            data = _to_data(clean + noise, 'complex64')
            denoising.denoise_tensor(data, separate_parts=separate_parts)
            assert _error(data, _to_data(clean, 'complex64')) < 6
            found = _small_effect(data[4, :, 5, 6], clean[6, 5, 4], unit)
            found -= _small_effect(before, clean[6, 5, 4], unit)
            results.append((found / truth)[1])

    assert np.mean(kept[True]) > np.mean(kept[False]) + 0.05
    assert np.mean(kept[True]) > 0.7


def test_denoise_tensor_parts_rotation():
    """The background phase does not change the result, and the noise level is that of a part."""
    _, noisy = _simulate()
    data = _to_data(noisy, 'complex64')
    rotation = np.exp(1j * np.linspace(0, 9, data[..., 0].size)).reshape(data[..., :1].shape)
    rotated = (data * rotation).astype('complex64')
    noise, rank = denoising.denoise_tensor(data)
    denoising.denoise_tensor(rotated)
    np.testing.assert_allclose(rotated * rotation.conj(), data, atol=0.01)
    np.testing.assert_allclose(np.median(noise, axis=(0, 2, 3)), 40, rtol=0.05)
    assert rank.min() >= 1


def test_denoise_tensor_default_parts(tmp_path):
    """The parts are denoised separately by default, but only if there is a phase."""
    _, noisy = _simulate()
    results = {}
    for separate_parts in (None, True, False):
        results[separate_parts] = _to_data(noisy, 'complex64')
        denoising.denoise_tensor(results[separate_parts], separate_parts=separate_parts)

    np.testing.assert_array_equal(results[None], results[True])
    assert _error(results[None], results[False]) > 1

    magnitudes = [_to_data(np.abs(noisy), 'float32') for _ in range(2)]
    denoising.denoise_tensor(magnitudes[0])
    denoising.denoise_tensor(magnitudes[1], separate_parts=False)
    np.testing.assert_array_equal(*magnitudes)

    # The interface has the same default, and passes on False
    magnitude, phase = _write_echoes(tmp_path, noisy)
    for settings, expected in (({}, None), ({'separate_parts': False}, False)):
        interface = TensorDenoise(magnitude=magnitude, phase=phase, **settings)
        denoised = _load(interface.run(cwd=tmp_path).outputs.out_magnitude)
        np.testing.assert_allclose(
            _to_data(denoised, 'float32'),
            np.abs(results[expected]),
            atol=0.1,
        )


def test_denoise_tensor_noiseless_part():
    """A part without noise is kept, and the other one is still denoised."""
    clean, _ = _simulate()
    clean = _to_data(np.abs(clean), 'complex64')
    noise = np.random.default_rng(0).normal(0, 40, clean.shape).astype('float32')
    data = clean + noise
    level, rank = denoising.denoise_tensor(data)
    assert not data.imag.any()
    assert _error(data, clean) < 0.3 * _error(clean + noise, clean)

    # The maps are those of the part with noise, as if there were no other one
    np.testing.assert_allclose(np.median(level, axis=(0, 2, 3)), 40, rtol=0.05)
    assert rank.min() >= 1


def test_denoise_tensor_few_voxels():
    """A measured noise level is used where there are too few voxels to estimate one."""
    rng = np.random.default_rng(0)
    data = np.zeros((20, 2, 20, 20, 60), dtype='complex64')
    column = (slice(None), slice(None), slice(4, 6), slice(4, 6))
    noise = rng.normal(0, 10, (2, *data[column].shape))
    data[column] = 500 + noise[0] + 1j * noise[1]
    before = data.copy()
    estimated = data.copy()
    noise, _ = denoising.denoise_tensor(estimated)
    np.testing.assert_array_equal(estimated, before)
    assert not noise.any()

    noise, rank = denoising.denoise_tensor(data, noise=np.full(data.shape[:-1], 10.0))
    assert _error(data[column], 500) < 0.5 * _error(before[column], 500)
    np.testing.assert_allclose(noise[column], 10)
    assert rank[:, 4:6, 4:6].min() > 0
    assert not rank[:, 10:].any()

    # Nothing to denoise
    empty = np.zeros_like(data)
    noise, _ = denoising.denoise_tensor(empty, noise=np.ones(data.shape[:-1]))
    assert not noise.any()
    assert not empty.any()


@pytest.mark.parametrize('kind', ['joint', 'parts', 'magnitude'])
def test_denoise_tensor_noise_scans(kind):
    """A noise level measured in scans is used, also when it differs between voxels."""
    clean, noisy = _simulate()
    gain = np.linspace(0.5, 1.5, SHAPE[0])[:, None, None, None, None]
    series = clean + (noisy - clean) * gain
    scans = _noise_scans(nvols=20) * gain
    measured = denoising.noise_from_scans(_to_data(scans, 'float32'))
    truth = np.broadcast_to(40 * gain[:, 0, 0, 0, 0], measured.shape)
    np.testing.assert_allclose(measured[..., 3:-3], truth[..., 3:-3], rtol=0.1)

    if kind == 'magnitude':
        clean, series = np.abs(clean), np.abs(series)

    dtype = 'float32' if kind == 'magnitude' else 'complex64'
    data = _to_data(series, dtype)
    noise, _ = denoising.denoise_tensor(data, separate_parts=kind == 'parts', noise=measured)
    np.testing.assert_allclose(noise, measured, rtol=1e-5)
    assert _error(data, _to_data(clean, dtype)) < 0.3 * _error(series, clean)


@pytest.mark.parametrize('sigma', [1, 2, 20])
def test_noise_scans_rounded(sigma):
    """Magnitudes that were rounded to 0 count, but not voxels that are always 0."""
    rng = np.random.default_rng(0)
    scans = np.round(np.hypot(*rng.normal(0, sigma, (2, 16, 1, 16, 16, 10))))
    scans[..., 10:, :] = 0
    noise = denoising.noise_from_scans(scans)
    # Rounding itself adds a variance of 1/12
    expected = np.sqrt(sigma**2 + 1 / 24)
    assert np.median(noise[..., :10]) == pytest.approx(expected, rel=0.02)


def test_noise_scan_units():
    """Noise scans with another scale cause a warning, and empty ones an error."""
    _, noisy = _simulate()
    data = _to_data(noisy, 'complex64')
    scans = _to_data(_noise_scans(), 'float32')
    with pytest.warns(UserWarning, match='echo 2 is 0.5'):
        denoising.denoise_tensor(
            data.copy(),
            noise=denoising.noise_from_scans(scans * np.array([1, 2, 1])[:, None, None, None]),
        )

    # Masked voxels do not lower the noise level, and get the median far from data
    scans[..., 6:, :] = 0
    noise = denoising.noise_from_scans(scans)
    np.testing.assert_allclose(noise, 40, rtol=0.2)

    scans[:, 1] = 0
    with pytest.raises(ValueError, match='echo 2 has no data'):
        denoising.noise_from_scans(scans)

    with pytest.raises(ValueError, match='The noise has shape'):
        denoising.denoise_tensor(data, noise=noise[:2])

    for value in (0, np.inf, np.nan):
        wrong = noise.copy()
        wrong[2, 0, 3, 3] = value
        with pytest.raises(ValueError, match='must be positive and finite'):
            denoising.denoise_tensor(data, noise=wrong)

    with pytest.raises(ValueError, match='Only complex data'):
        denoising.denoise_tensor(np.abs(data), separate_parts=True)


def test_tensor_interface_noise_scans(tmp_path):
    """The interface reads the noise scans of each echo, and checks them."""
    clean, noisy = _simulate()
    magnitude, phase = _write_echoes(tmp_path, noisy)
    scans = [
        _write(tmp_path / f'norf{echo}.nii.gz', _noise_scans()[..., echo, :])
        for echo in range(len(ECHO_TIMES))
    ]
    settings = {'magnitude': magnitude, 'phase': phase}
    result = TensorDenoise(noise_scans=scans, **settings).run(cwd=tmp_path).outputs
    np.testing.assert_allclose(_load(result.noise_images), 40, rtol=0.25)
    denoised = _load(result.out_magnitude) * np.exp(1j * _load(result.out_phase))
    assert _error(denoised, clean) < 0.3 * _error(noisy, clean)

    with pytest.raises(ValueError, match='2 noise scans for 3'):
        TensorDenoise(noise_scans=scans[:2], **settings).run(cwd=tmp_path)

    volume = _write(tmp_path / 'volume.nii.gz', _noise_scans()[..., 0, 0])
    result = TensorDenoise(noise_scans=[*scans[:2], volume], **settings).run(cwd=tmp_path).outputs
    np.testing.assert_allclose(np.median(_load(result.noise_images), (0, 1, 2)), 40, rtol=0.1)

    with pytest.raises(ValueError, match='no noise scans'):
        TensorDenoise(require_noise_scans=True, **settings).run(cwd=tmp_path)

    masked = _write(tmp_path / 'masked.nii.gz', np.zeros((*SHAPE, 3)))
    with pytest.raises(ValueError, match='masked.nii.gz has no data'):
        TensorDenoise(noise_scans=[*scans[:2], masked], **settings).run(cwd=tmp_path)

    signed = _write(tmp_path / 'signed.nii.gz', -_noise_scans()[..., 0, :])
    with pytest.raises(ValueError, match='negative values'):
        TensorDenoise(noise_scans=[*scans[:2], signed], **settings).run(cwd=tmp_path)

    small = _write(tmp_path / 'small.nii.gz', np.ones((4, 4, 4, 3)))
    with pytest.raises(ValueError, match='not on the grid'):
        TensorDenoise(noise_scans=[*scans[:2], small], **settings).run(cwd=tmp_path)


def test_tensor_interface_noise_scan_memory(tmp_path):
    """Long noise scans are not all in memory, as the memory estimate leaves them out."""
    import tracemalloc

    magnitude, phase = _write_echoes(tmp_path, _simulate()[1])
    scans = _noise_scans(nvols=2000).astype('float32')
    files = [
        _write(tmp_path / f'norf{echo}.nii', scans[..., echo, :])
        for echo in range(len(ECHO_TIMES))
    ]
    size = scans.nbytes
    del scans
    interface = TensorDenoise(magnitude=magnitude, phase=phase, noise_scans=files)
    tracemalloc.start()
    interface.run(cwd=tmp_path)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 2 * size


def test_denoise_tensor_magnitude():
    """Magnitude denoising removes the noise, and its floor."""
    clean, noisy = _simulate(sigma=150)
    clean = _to_data(np.abs(clean), 'float32')
    data = _to_data(np.abs(noisy), 'float32')
    bias = (data - clean).mean(axis=(0, 2, 3, 4))
    error = _error(data, clean)
    noise, _ = denoising.denoise_tensor(data)
    assert bias[-1] > 40
    assert np.abs((data - clean).mean(axis=(0, 2, 3, 4))).max() < 10
    assert _error(data, clean) < 0.3 * error
    np.testing.assert_allclose(np.median(noise, axis=(0, 2, 3)), 150, rtol=0.07)


def test_denoise_tensor_scaled_echoes():
    """Echoes stored with other scales are denoised as without them."""
    _, noisy = _simulate()
    data = _to_data(noisy, 'complex64')
    scales = np.array([1, 4, 0.5], dtype='float32')[:, None, None, None]
    scaled = data * scales
    noise, _ = denoising.denoise_tensor(data)
    scaled_noise, _ = denoising.denoise_tensor(scaled)
    np.testing.assert_allclose(scaled / scales, data, rtol=1e-3, atol=0.5)
    np.testing.assert_allclose(scaled_noise / scales[..., 0], noise, rtol=1e-3)


@pytest.mark.parametrize('dtype', ['complex64', 'float32'])
def test_denoise_tensor_threads_and_masked(dtype):
    """Threads do not change the result, and voxels without data are kept."""
    clean, noisy = _simulate()
    series = noisy if dtype == 'complex64' else np.abs(noisy)
    data = _to_data(series, dtype)
    # A masked half, a slice without data, and a voxel without one echo
    data[..., :5, :] = 0
    data[0] = 0
    data[4, 1, 5, 8] = 0
    kept = data[4, :, 5, 8].copy()
    threaded = data.copy()
    noise, rank = denoising.denoise_tensor(data)
    denoising.denoise_tensor(threaded, num_threads=3)
    np.testing.assert_array_equal(threaded, data)
    np.testing.assert_array_equal(data[4, :, 5, 8], kept)
    assert not data[..., :5, :].any()
    assert not data[0].any()
    assert not noise[..., :5].any()
    assert not rank[0].any()
    # The masked voxels in a patch do not lower its noise level
    assert noise[4, 0, 5, 5] == pytest.approx(40, rel=0.15)


def test_denoise_tensor_edge_cases():
    """Data without noise are unchanged, thin slabs work, and short series are refused."""
    constant = np.ones((3, 2, 8, 8, 12), dtype='float32')
    noise, _ = denoising.denoise_tensor(constant)
    assert not noise.any()
    assert (constant == 1).all()

    # Fewer slices than the patches are wide, and more volumes than voxels in a patch
    rng = np.random.default_rng(0)
    thin = rng.normal(500, 10, (1, 1, 6, 6, 60)).astype('float32')
    denoising.denoise_tensor(thin, extent=3)
    assert thin.std() < 5

    with pytest.raises(ValueError, match='at least 10 volumes'):
        denoising.denoise_tensor(np.ones((3, 1, 8, 8, 4), dtype='float32'))

    with pytest.raises(ValueError, match='stride'):
        denoising.denoise_tensor(np.ones((3, 1, 8, 8, 12), dtype='float32'), stride=6)


def test_denoise_tensor_without_noise():
    """Where the data have no noise, there is no noise level, and they are kept."""
    empty = np.zeros((3, 2, 6, 6, 12), dtype='complex64')
    noise_map, factors = denoising.noise_levels(empty, np.ones((3, 6, 6), dtype=bool))
    assert noise_map is None
    assert (factors == 1).all()

    # A matrix of one voxel has no median singular value
    variance = denoising._noise_variance(np.ones((1, 3)), np.array([1]), 20)
    assert variance.tolist() == [0]

    # Half of the image has noise, and the other one has data in the first volume only
    rng = np.random.default_rng(0)
    data = np.zeros((5, 1, 6, 20, 12), dtype='complex64')
    data[..., :10, :] = 100 + rng.normal(0, 5, (5, 1, 6, 10, 12))
    data[..., 10:, 0] = 100
    before = data.copy()
    noise, rank = denoising.denoise_tensor(data)
    np.testing.assert_array_equal(data[..., 15:, :], before[..., 15:, :])
    assert not noise[..., 15:].any()
    assert not rank[..., 15:].any()
    assert (noise[..., :10] > 0).all()
    assert data[..., :5, :].std() < 0.5 * before[..., :5, :].std()


def test_denoise_patches_many_components():
    """More components over the voxels and echoes than volumes are denoised too."""
    rng = np.random.default_rng(0)
    signal = np.einsum(
        'bvk,bket->bvet',
        rng.normal(0, 10, (2, 125, 8)),
        rng.normal(0, 10, (2, 8, 2, 12)),
    )
    noisy = signal + rng.normal(0, 5, signal.shape)
    denoised, variance, rank = denoising._denoise_patches(noisy, np.array([125, 125]))
    assert _error(denoised, signal) < 0.8 * _error(noisy, signal)
    np.testing.assert_allclose(np.sqrt(variance), 5, rtol=0.25)
    assert (rank == 12).all()


def test_denoise_tensor_phase_only():
    """Voxels whose phase alone changes over time are denoised too."""
    rng = np.random.default_rng(0)
    phase = rng.normal(0, 0.05, (4, 2, 6, 6, 30))
    data = (100 * np.exp(1j * phase)).astype('complex64')
    data.real[1, 0, 2, 2] = 100
    data.imag[1, 0, 2, 2] = np.where(np.arange(30) % 2, 3, -3)
    before = np.angle(data).std()
    noise, _ = denoising.denoise_tensor(data)
    assert (noise > 0).all()
    assert np.angle(data).std() < 0.5 * before


@pytest.mark.parametrize(
    ('n_slices', 'extent', 'stride'),
    [(1, 3, 2), (4, 5, 2), (7, 3, 1), (9, 3, 3), (8, 5, 3)],
)
@pytest.mark.parametrize('separate_parts', [True, False])
def test_denoise_tensor_slabs(n_slices, extent, stride, separate_parts):
    """Working slab by slab, in place, gives the mean of all patches of the input."""
    rng = np.random.default_rng(0)
    shape = (n_slices, 2, 6, 5, 16)
    signal = rng.normal(500, 100, (*shape[:-1], 1)) + 20 * np.sin(np.arange(16) / 2)
    data = signal + rng.normal(0, 10, shape) + 1j * rng.normal(0, 10, shape)
    data = data.astype('complex64')
    _, factors = denoising.noise_levels(data, np.ones((n_slices, 6, 5), bool), extent=extent)
    rotation = np.exp(1j * np.angle(data.mean(axis=-1, keepdims=True, dtype='complex128')))
    scale = rotation * factors[:, None, None, None]
    sums = np.zeros(shape, dtype='complex128')
    counts = np.zeros(shape)
    sizes = [min(size, extent) for size in (n_slices, 6, 5)]
    corners = itertools.product(
        *(
            denoising._starts(size, width, stride)
            for size, width in zip((n_slices, 6, 5), sizes, strict=True)
        )
    )
    for corner in corners:
        z, y, x = (slice(start, start + size) for start, size in zip(corner, sizes, strict=True))
        patch = (data / scale)[z, :, y, x].transpose(0, 2, 3, 1, 4)
        denoised = [
            denoising._denoise_patches(part.reshape(1, -1, 2, 16), np.array([np.prod(sizes)]))[0]
            for part in ((patch.real, patch.imag) if separate_parts else (patch,))
        ]
        denoised = denoised[0] + 1j * denoised[1] if separate_parts else denoised[0]
        sums[z, :, y, x] += denoised.reshape(patch.shape).transpose(0, 3, 1, 2, 4)
        counts[z, :, y, x] += 1

    expected = sums / counts * scale
    denoising.denoise_tensor(data, extent=extent, stride=stride, separate_parts=separate_parts)
    np.testing.assert_allclose(data, expected, atol=0.01)


def test_rician_stabilizer():
    """The noise is stable, and the inverse unbiased, at every signal level."""
    stabilizer = denoising.rician_stabilizer()
    rng = np.random.default_rng(0)
    for signal in (0, 1, 2, 5, 30, 200):
        noise = rng.normal(size=(2, 400_000))
        magnitude = np.hypot(signal + noise[0], noise[1])
        transformed = stabilizer.forward(magnitude)
        assert transformed.std() == pytest.approx(1, abs=0.12)
        assert stabilizer.inverse(transformed.mean()) == pytest.approx(signal, abs=0.15)
        level = stabilizer.noise_level(magnitude.mean(keepdims=True), magnitude.std(keepdims=True))
        assert level[0] == pytest.approx(1, abs=0.02)


def test_complex_round_trip(tmp_path):
    """Magnitude and phase survive the conversion to real and imaginary parts."""
    _, noisy = _simulate()
    magnitude, phase = _write_echoes(tmp_path, noisy[..., :1, :])
    parts = PolarToCartesian(magnitude=magnitude[0], phase=phase[0]).run(cwd=tmp_path).outputs
    real = nb.load(parts.real)
    np.testing.assert_allclose(real.get_fdata(), noisy[..., 0, :].real, atol=0.01)
    assert real.get_data_dtype() == 'float32'
    polar = CartesianToPolar(real=parts.real, imaginary=parts.imaginary).run(cwd=tmp_path).outputs
    np.testing.assert_allclose(
        nb.load(polar.magnitude).get_fdata(),
        _load(magnitude)[..., 0, :],
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        np.exp(1j * nb.load(polar.phase).get_fdata()),
        np.exp(1j * _load(phase)[..., 0, :]),
        atol=1e-5,
    )


@pytest.mark.parametrize('has_phase', [True, False])
def test_tensor_denoise_interface(tmp_path, has_phase):
    """The interface denoises files as the function does arrays, and removes its scratch file."""
    _, noisy = _simulate()
    magnitude, phase = _write_echoes(tmp_path, noisy)
    interface = TensorDenoise(magnitude=magnitude, num_threads=2)
    data = _to_data(np.abs(noisy), 'float32')
    if has_phase:
        interface.inputs.phase = phase
        data = _to_data(noisy, 'complex64')

    outputs = interface.run(cwd=tmp_path).outputs
    denoising.denoise_tensor(data)
    denoised = _load(outputs.out_magnitude)
    if has_phase:
        denoised = denoised * np.exp(1j * _load(outputs.out_phase))

    np.testing.assert_allclose(_to_data(denoised, data.dtype), data, atol=0.05)
    assert len(outputs.noise_images) == 3
    np.testing.assert_array_equal(nb.load(outputs.rank_image).affine, AFFINE)
    assert not (tmp_path / 'echoes.dat').exists()


def test_tensor_denoise_bad_inputs(tmp_path):
    """Inputs that do not belong together, or in other units, raise errors."""
    _, noisy = _simulate(nvols=12)
    magnitude, phase = _write_echoes(tmp_path, noisy)
    with pytest.raises(ValueError, match='1 phase series for 3'):
        TensorDenoise(magnitude=magnitude, phase=phase[:1]).run(cwd=tmp_path)

    degrees = _write(tmp_path / 'degrees.nii.gz', np.degrees(_load(phase[:1])[..., 0, :]))
    with pytest.raises(ValueError, match='not in radians'):
        TensorDenoise(magnitude=magnitude[:1], phase=degrees).run(cwd=tmp_path)

    with pytest.raises(ValueError, match='negative values'):
        TensorDenoise(magnitude=phase).run(cwd=tmp_path)

    short = _write(tmp_path / 'short.nii.gz', np.ones((*SHAPE, 11)))
    with pytest.raises(ValueError, match='has shape'):
        TensorDenoise(magnitude=[magnitude[0], short]).run(cwd=tmp_path)

    moved = str(tmp_path / 'moved.nii.gz')
    nb.Nifti1Image(np.ones((*SHAPE, 12), dtype='float32'), 2 * AFFINE).to_filename(moved)
    with pytest.raises(ValueError, match='another affine'):
        TensorDenoise(magnitude=magnitude[:1], phase=moved).run(cwd=tmp_path)

    with pytest.raises(ValueError, match='another affine'):
        PolarToCartesian(magnitude=magnitude[0], phase=moved).run(cwd=tmp_path)

    volume = _write(tmp_path / 'volume.nii.gz', np.ones(SHAPE))
    with pytest.raises(ValueError, match='not a series'):
        TensorDenoise(magnitude=volume).run(cwd=tmp_path)

    assert not (tmp_path / 'echoes.dat').exists()


def test_svht_cmdline(tmp_path):
    """svht_denoise's switches are spelled y and n."""
    in_file = _write(tmp_path / 'real.nii.gz', np.zeros((2, 2, 2, 3)))
    cmdline = SVHTDenoise(in_file=in_file, vst=False, nthreads=2).cmdline
    assert cmdline.startswith(f'svht_denoise {in_file} ')
    assert ' -vst n' in cmdline
    assert ' -nthreads 2' in cmdline
    assert '-noise ' in cmdline
    assert '-rank ' in cmdline
    assert ' -vst y' in SVHTDenoise(in_file=in_file, vst=True).cmdline


def test_average_and_plot(tmp_path):
    """The maps of two parts are averaged, and plotted even when empty."""
    ones = _write(tmp_path / 'ones.nii.gz', np.ones(SHAPE))
    threes = _write(tmp_path / 'threes.nii.gz', np.full(SHAPE, 3))
    average = AverageImages(in_files=[ones, threes]).run(cwd=tmp_path).outputs.out_file
    assert (nb.load(average).get_fdata() == 2).all()
    empty = _write(tmp_path / 'empty.nii.gz', np.zeros(SHAPE))
    for noise_file in (average, empty):
        plot = ThermalNoisePlot(noise_file=noise_file, rank_file=ones).run(cwd=tmp_path)
        with open(plot.outputs.out_file) as svg:
            assert '<svg' in svg.read()


def _collect(**outputs):  # pragma: no cover (nipype runs a copy of it)
    return outputs


def _run(wf, tmp_path):
    """Run the workflow, and return its outputs that are defined."""
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe

    fields = wf.get_node('outputnode').interface._fields
    sink = pe.Node(
        niu.Function(input_names=fields, output_names=['outputs'], function=_collect),
        name='sink',
    )
    top = pe.Workflow(name='top', base_dir=str(tmp_path / 'work'))
    top.config['execution'] = {'crashdump_dir': str(tmp_path), 'remove_unnecessary_outputs': False}
    top.connect([(wf, sink, [(f'outputnode.{field}', field) for field in fields])])
    graph = top.run()
    return next(node for node in graph.nodes if node.name == 'sink').result.outputs.outputs


@pytest.mark.parametrize(('n_echoes', 'has_phase'), [(3, True), (3, False), (1, True), (1, False)])
def test_tensor_wf(tmp_path, n_echoes, has_phase):
    """The workflow returns a list with one file per echo, also for one echo."""
    clean, noisy = _simulate()
    clean, noisy = clean[..., :n_echoes, :], noisy[..., :n_echoes, :]
    magnitude, phase = _write_echoes(tmp_path, noisy)
    wf = init_thermal_denoise_wf(
        method='tensor',
        shape=(*SHAPE, NVOLS),
        n_echoes=n_echoes,
        has_phase=has_phase,
    )
    wf.inputs.inputnode.magnitude = magnitude
    if has_phase:
        wf.inputs.inputnode.phase = phase

    outputs = _run(wf, tmp_path)
    for field in ('magnitude', 'noise', 'rank', 'report'):
        assert isinstance(outputs[field], list)
        assert len(outputs[field]) == n_echoes

    truth = np.abs(clean)
    assert _error(_load(outputs['magnitude']), truth) < 0.5 * _error(np.abs(noisy), truth)
    assert ('phase' in outputs) == has_phase
    if has_phase:
        assert len(outputs['phase']) == n_echoes

    assert ('variance-stabilized' in wf.__desc__) != has_phase
    assert ('olesen2022' in wf.__desc__) == (n_echoes > 1)


def test_tensor_wf_noise_scans(tmp_path):
    """Noise scans and separate parts reach the interface, and the description."""
    clean, noisy = _simulate()
    magnitude, phase = _write_echoes(tmp_path, noisy)
    settings = {'shape': (*SHAPE, NVOLS), 'n_echoes': 3, 'has_noise_scans': True}
    wf = init_thermal_denoise_wf(
        method='tensor',
        has_phase=True,
        **settings,
    )
    wf.inputs.inputnode.magnitude = magnitude
    wf.inputs.inputnode.phase = phase
    wf.inputs.inputnode.noise_scans = [
        _write(tmp_path / f'norf{echo}.nii.gz', _noise_scans()[..., echo, :]) for echo in range(3)
    ]
    outputs = _run(wf, tmp_path)
    assert len(outputs['phase']) == 3
    assert _error(_load(outputs['magnitude']), np.abs(clean)) < 0.5 * _error(noisy, clean)
    assert 'scans without excitation' in wf.__desc__
    assert 'parts were denoised separately' in wf.__desc__

    joint = init_thermal_denoise_wf(
        method='tensor',
        has_phase=True,
        separate_parts=False,
        **settings,
    )
    assert 'parts were denoised separately' not in joint.__desc__
    magnitude_only = init_thermal_denoise_wf(method='tensor', **settings)
    assert 'parts were denoised separately' not in magnitude_only.__desc__

    # The description is wrong without them, so the node fails
    assert wf.get_node('denoise').inputs.require_noise_scans
    wf.inputs.inputnode.noise_scans = []
    with pytest.raises(Exception, match='no noise scans'):
        _run(wf, tmp_path / 'without')

    with pytest.raises(ValueError, match='only be used with the "tensor"'):
        init_thermal_denoise_wf(method='svht', has_phase=True, **settings)

    with pytest.raises(ValueError, match='only be denoised with the phase'):
        init_thermal_denoise_wf(method='tensor', separate_parts=True, **settings)


def test_passthrough_wf(tmp_path):
    """Without a method, the data pass through."""
    magnitude, phase = _write_echoes(tmp_path, _simulate(nvols=3)[1])
    wf = init_thermal_denoise_wf(method=None, shape=(*SHAPE, 3), n_echoes=3, has_phase=True)
    wf.inputs.inputnode.magnitude = magnitude
    wf.inputs.inputnode.phase = phase
    outputs = _run(wf, tmp_path)
    assert outputs['magnitude'] == magnitude
    assert outputs['phase'] == phase


def test_wf_structure(monkeypatch):
    """The svht workflow converts complex data, and stabilizes only magnitude data."""
    settings = {'method': 'svht', 'shape': (*SHAPE, NVOLS), 'n_echoes': 3, 'omp_nthreads': 4}
    wf = init_thermal_denoise_wf(has_phase=True, **settings)
    for part in ('real', 'imaginary'):
        node = wf.get_node(f'denoise_{part}')
        assert node.interface.inputs.vst is False
        assert node.interface.inputs.nthreads == node.n_procs == 4

    assert 'real and imaginary parts were denoised separately' in wf.__desc__
    monkeypatch.setenv('PATH', '')
    assert check_deps(wf) == [('SVHTDenoise', 'svht_denoise')] * 2
    wf = init_thermal_denoise_wf(has_phase=False, **settings)
    assert wf.get_node('denoise_magnitude').interface.inputs.vst is True
    assert wf.get_node('to_cartesian') is None
    assert 'variance-stabilized' in wf.__desc__
    with pytest.raises(ValueError, match='Unknown thermal denoising method'):
        init_thermal_denoise_wf(method='nordic', shape=(*SHAPE, NVOLS))


FAKE_SVHT = """#!/bin/bash
# svht_denoise IN OUT -noise NOISE -rank RANK ...: copies its input
set -euo pipefail
cp "$1" "$2"
while [ $# -gt 0 ]; do
    case "$1" in
        -noise|-rank) cp "$MAP" "$2"; shift ;;
    esac
    shift
done
"""


@pytest.mark.parametrize(('n_echoes', 'has_phase'), [(3, True), (3, False), (1, True), (1, False)])
def test_svht_wf_order(tmp_path, monkeypatch, n_echoes, has_phase):
    """Every echo gets its own data back, with a stand-in for svht_denoise that copies them."""
    script = tmp_path / 'bin' / 'svht_denoise'
    script.parent.mkdir()
    script.write_text(FAKE_SVHT)
    script.chmod(0o755)
    monkeypatch.setenv('PATH', str(script.parent), prepend=':')
    monkeypatch.setenv('MAP', _write(tmp_path / 'map.nii.gz', np.ones(SHAPE)))
    _, noisy = _simulate(nvols=5)
    noisy = noisy[..., :n_echoes, :]
    magnitude, phase = _write_echoes(tmp_path, noisy)
    wf = init_thermal_denoise_wf(
        method='svht',
        shape=(*SHAPE, 5),
        n_echoes=n_echoes,
        has_phase=has_phase,
    )
    wf.inputs.inputnode.magnitude = magnitude
    if has_phase:
        wf.inputs.inputnode.phase = phase

    outputs = _run(wf, tmp_path)
    for field in ('noise', 'rank', 'report'):
        assert len(outputs[field]) == n_echoes

    denoised = _load(outputs['magnitude'])
    expected = np.abs(noisy)
    if has_phase:
        denoised = denoised * np.exp(1j * _load(outputs['phase']))
        expected = noisy

    np.testing.assert_allclose(denoised, expected, atol=0.01)


# CI does not have svht_denoise
@pytest.mark.skipif(  # pragma: no cover
    shutil.which('svht_denoise') is None,
    reason='svht_denoise not found',
)
@pytest.mark.parametrize('has_phase', [True, False])
def test_svht_wf(tmp_path, has_phase):
    """svht_denoise itself removes noise from the magnitude and phase."""
    subprocess.run(['svht_denoise', '-version'], check=True)  # noqa: S607
    clean, noisy = _simulate()
    magnitude, phase = _write_echoes(tmp_path, noisy)
    wf = init_thermal_denoise_wf(
        method='svht',
        shape=(*SHAPE, NVOLS),
        n_echoes=3,
        has_phase=has_phase,
    )
    wf.inputs.inputnode.magnitude = magnitude
    if has_phase:
        wf.inputs.inputnode.phase = phase

    outputs = _run(wf, tmp_path)
    denoised, truth = _load(outputs['magnitude']), np.abs(clean)
    before = np.abs(noisy)
    if has_phase:
        denoised = denoised * np.exp(1j * _load(outputs['phase']))
        truth, before = clean, noisy

    assert _error(denoised, truth) < 0.6 * _error(before, truth)
