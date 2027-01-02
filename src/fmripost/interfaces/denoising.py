"""Interfaces for thermal denoising.

`svht_denoise <https://github.com/PennLINC/svht_denoise>`_ denoises one series by local PCA,
shrinking the singular values of each patch with the optimal rule of Gavish and Donoho
(2017), against a noise level from their median estimator (2014).
Unlike MRtrix3's ``dwidenoise``, it is not restricted to non-commercial use.

:class:`TensorDenoise` denoises all echoes together (:mod:`fmripost.utils.denoising`).

.. autoclass:: SVHTDenoise
.. autoclass:: TensorDenoise
.. autoclass:: AverageImages
.. autoclass:: ThermalNoisePlot

"""

from __future__ import annotations

import os

from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    CommandLine,
    CommandLineInputSpec,
    File,
    InputMultiObject,
    OutputMultiObject,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)


class _SVHTDenoiseInputSpec(CommandLineInputSpec):
    in_file = File(
        exists=True,
        argstr='%s',
        position=0,
        mandatory=True,
        desc='Input series',
    )
    out_file = File(
        name_template='%s_denoised.nii.gz',
        name_source=['in_file'],
        keep_extension=False,
        argstr='%s',
        position=1,
        desc='Denoised series',
    )
    noise_image = File(
        name_template='%s_noise.nii.gz',
        name_source=['in_file'],
        keep_extension=False,
        argstr='-noise %s',
        desc='Noise map (the standard deviation of the noise in each voxel)',
    )
    rank_image = File(
        name_template='%s_rank.nii.gz',
        name_source=['in_file'],
        keep_extension=False,
        argstr='-rank %s',
        desc='Number of components retained in each voxel',
    )
    vst = traits.Bool(
        argstr='-vst %s',
        desc=(
            'Variance-stabilize the input before denoising. '
            'Only for magnitude data, whose noise is Rician.'
        ),
    )
    nthreads = traits.Int(argstr='-nthreads %d', nohash=True, desc='Number of threads')


class _SVHTDenoiseOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Denoised series')
    noise_image = File(exists=True, desc='Noise map')
    rank_image = File(exists=True, desc='Number of components retained in each voxel')


class SVHTDenoise(CommandLine):
    """Denoise a series with svht_denoise, writing its noise and rank maps."""

    _cmd = 'svht_denoise'
    input_spec = _SVHTDenoiseInputSpec
    output_spec = _SVHTDenoiseOutputSpec

    def _format_arg(self, name, spec, value):
        if name == 'vst':
            # svht_denoise spells its switches y/n
            return spec.argstr % ('y' if value else 'n')

        return super()._format_arg(name, spec, value)


class _TensorDenoiseInputSpec(BaseInterfaceInputSpec):
    magnitude = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='Magnitude series of each echo, on one grid',
    )
    phase = InputMultiObject(
        File(exists=True),
        desc='Phase series of each echo, in radians. Without it, the magnitude is denoised alone',
    )
    noise_scans = InputMultiObject(
        File(exists=True),
        desc=(
            'Magnitudes of a scan without excitation (noRF) of each echo, on the grid and in '
            'the units of the series. Without them, the noise level is estimated from the series'
        ),
    )
    require_noise_scans = traits.Bool(
        False,
        usedefault=True,
        desc='Raise an error without ``noise_scans``, instead of estimating the noise level',
    )
    separate_parts = traits.Bool(
        desc=(
            'Denoise the real and imaginary parts separately. Only with the phase, '
            'and then the default'
        ),
    )
    extent = traits.Range(low=2, value=5, usedefault=True, desc='Width of the patches, in voxels')
    stride = traits.Range(
        low=1,
        value=2,
        usedefault=True,
        desc='Distance between patches, in voxels',
    )
    num_threads = traits.Range(low=1, value=1, usedefault=True, nohash=True, desc='Threads')


class _TensorDenoiseOutputSpec(TraitedSpec):
    out_magnitude = OutputMultiObject(File(exists=True), desc='Denoised magnitude of each echo')
    out_phase = OutputMultiObject(
        File(exists=True),
        desc='Denoised phase of each echo, in radians (-pi to pi)',
    )
    noise_images = OutputMultiObject(File(exists=True), desc='Noise map of each echo')
    rank_image = File(exists=True, desc='Number of components over time retained in each voxel')


def _measure_noise(scan_files, imgs, extent):
    """Measure the noise level in the noise scan of each echo, with axes (z, echo, y, x).

    They must be on the grid of the series (``imgs``), but can have any number of volumes.
    One is loaded at a time, as the node's memory estimate does not count them.
    """
    import nibabel as nb
    import numpy as np

    from fmripost.utils.denoising import noise_from_scans

    if len(scan_files) != len(imgs):
        raise ValueError(f'{len(scan_files)} noise scans for {len(imgs)} magnitude series.')

    levels = []
    for scan_file, img in zip(scan_files, imgs, strict=True):
        scan = nb.load(scan_file)
        same_affine = np.allclose(scan.affine, img.affine, rtol=0, atol=0.01)
        if scan.shape[:3] != img.shape[:3] or not same_affine:
            raise ValueError(f'{scan_file} is not on the grid of the series.')

        array = np.nan_to_num(np.asanyarray(scan.dataobj, dtype='float32'))
        if array.min() < 0:
            raise ValueError(f'{scan_file} has negative values, so is not a magnitude.')

        if not array.any():
            raise ValueError(f'{scan_file} has no data.')

        array = array.reshape(*img.shape[:3], -1).transpose(2, 1, 0, 3)
        levels.append(noise_from_scans(array[:, np.newaxis], extent=extent))
        del array

    return np.concatenate(levels, axis=1)


class TensorDenoise(SimpleInterface):
    """Denoise all echoes of a run together (:func:`fmripost.utils.denoising.denoise_tensor`).

    The echoes are held in a temporary file in the working directory: 8 bytes per voxel and
    volume of every echo, or 4 without the phase. A single echo can be denoised as well.
    """

    input_spec = _TensorDenoiseInputSpec
    output_spec = _TensorDenoiseOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        import numpy as np

        from fmripost.interfaces.complex import check_grids, check_radians, float_image
        from fmripost.utils.denoising import denoise_tensor

        separate_parts = self.inputs.separate_parts
        if not isdefined(separate_parts):
            separate_parts = None

        magnitude_files = list(self.inputs.magnitude)
        phase_files = list(self.inputs.phase) if self.inputs.phase else []
        if phase_files and len(phase_files) != len(magnitude_files):
            raise ValueError(
                f'{len(phase_files)} phase series for {len(magnitude_files)} magnitude series.'
            )

        imgs = [nb.load(magnitude_file) for magnitude_file in magnitude_files]
        shape = imgs[0].shape
        if len(shape) != 4:
            raise ValueError(f'{magnitude_files[0]} is not a series: its shape is {shape}.')

        check_grids([*magnitude_files, *phase_files])
        noise = None
        if self.inputs.noise_scans:
            noise = _measure_noise(self.inputs.noise_scans, imgs, self.inputs.extent)
        elif self.inputs.require_noise_scans:
            raise ValueError('There are no noise scans to measure the noise level in.')

        scratch = os.path.join(runtime.cwd, 'echoes.dat')
        n_x, n_y, n_slices, n_vols = shape
        data = np.memmap(
            scratch,
            dtype='complex64' if phase_files else 'float32',
            mode='w+',
            shape=(n_slices, len(imgs), n_y, n_x, n_vols),
        )
        try:
            for echo, img in enumerate(imgs):
                series = np.nan_to_num(np.asanyarray(img.dataobj, dtype='float32'))
                if phase_files:
                    phase_img = nb.load(phase_files[echo])
                    phase = np.nan_to_num(np.asanyarray(phase_img.dataobj, dtype='float32'))
                    check_radians(phase, phase_files[echo])
                    series = series * np.exp(1j * phase)
                    del phase
                elif series.min() < 0:
                    raise ValueError(f'{magnitude_files[echo]} has negative values.')

                data[:, echo] = series.transpose(2, 1, 0, 3)
                del series

            noise, rank = denoise_tensor(
                data,
                extent=self.inputs.extent,
                stride=self.inputs.stride,
                num_threads=self.inputs.num_threads,
                separate_parts=separate_parts,
                noise=noise,
            )

            def _save(array, img, name):
                out_file = os.path.join(runtime.cwd, name)
                float_image(array, img).to_filename(out_file)
                return out_file

            outputs = {'out_magnitude': [], 'out_phase': [], 'noise_images': []}
            for echo, img in enumerate(imgs):
                series = np.array(data[:, echo]).transpose(2, 1, 0, 3)
                name = f'echo-{echo + 1}'
                outputs['out_magnitude'].append(
                    _save(np.abs(series), img, f'{name}_magnitude.nii.gz')
                )
                if phase_files:
                    outputs['out_phase'].append(
                        _save(np.angle(series), img, f'{name}_phase.nii.gz')
                    )

                del series
                outputs['noise_images'].append(
                    _save(noise[:, echo].T, img, f'{name}_noise.nii.gz')
                )

            self._results.update(outputs)
            self._results['rank_image'] = _save(rank.T, imgs[0], 'rank.nii.gz')
        finally:
            del data
            os.unlink(scratch)

        return runtime


class _AverageImagesInputSpec(BaseInterfaceInputSpec):
    in_files = InputMultiObject(File(exists=True), mandatory=True, desc='Images on one grid')


class _AverageImagesOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Their mean')


class AverageImages(SimpleInterface):
    """Average images, e.g., the noise maps of the real and imaginary parts."""

    input_spec = _AverageImagesInputSpec
    output_spec = _AverageImagesOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        import numpy as np

        from fmripost.interfaces.complex import float_image

        imgs = [nb.load(in_file) for in_file in self.inputs.in_files]
        mean = np.mean([img.get_fdata(dtype='float32') for img in imgs], axis=0)
        self._results['out_file'] = os.path.join(runtime.cwd, 'average.nii.gz')
        float_image(mean, imgs[0]).to_filename(self._results['out_file'])
        return runtime


class _ThermalNoisePlotInputSpec(BaseInterfaceInputSpec):
    noise_file = File(exists=True, mandatory=True, desc='Noise map')
    rank_file = File(
        exists=True,
        mandatory=True,
        desc='Map of the number of components retained',
    )
    out_file = File('thermal_noise.svg', usedefault=True, desc='Output figure')


class _ThermalNoisePlotOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Output figure')


class ThermalNoisePlot(SimpleInterface):
    """Plot the noise level and the number of components that denoising retained."""

    input_spec = _ThermalNoisePlotInputSpec
    output_spec = _ThermalNoisePlotOutputSpec

    def _run_interface(self, runtime):
        import matplotlib as mpl

        mpl.use('Agg')
        import matplotlib.pyplot as plt
        import nibabel as nb
        import numpy as np
        from nilearn.plotting import plot_img

        noise = nb.load(self.inputs.noise_file)
        rank = nb.load(self.inputs.rank_file)
        # The same slices in both rows, spanning the voxels with a noise estimate
        z = np.flatnonzero(noise.get_fdata().any(axis=(0, 1)))
        slices = np.unique(np.linspace(z[0], z[-1], 9)[1:-1]) if z.size else [0]
        cut_coords = [float((noise.affine @ [0, 0, k, 1])[2]) for k in slices]
        fig, axes = plt.subplots(2, 1, figsize=(14, 5.5))
        for ax, img, title, cmap in (
            (axes[0], noise, 'Noise level (standard deviation)', 'viridis'),
            (axes[1], rank, 'Number of components retained', 'magma'),
        ):
            data = img.get_fdata()
            positive = data[data > 0]
            vmax = float(np.percentile(positive, 99)) if positive.size else 1.0
            plot_img(
                img,
                display_mode='z',
                cut_coords=cut_coords,
                cmap=cmap,
                vmin=0,
                vmax=vmax,
                colorbar=True,
                cbar_tick_format='%.3g',
                black_bg=True,
                axes=ax,
                title=title,
            )

        self._results['out_file'] = os.path.join(runtime.cwd, self.inputs.out_file)
        fig.savefig(self._results['out_file'], bbox_inches='tight')
        plt.close(fig)
        return runtime
