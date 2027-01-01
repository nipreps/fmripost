"""Conversion of complex-valued series between polar and Cartesian images.

.. autoclass:: PolarToCartesian
.. autoclass:: CartesianToPolar
.. autofunction:: check_radians
.. autofunction:: check_grids

"""

from __future__ import annotations

import os

from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
)


def float_image(data, reference):
    """Make a float32 image of ``data``, with the affine and header of ``reference``."""
    import nibabel as nb

    img = nb.Nifti1Image(data.astype('float32'), reference.affine, reference.header)
    img.set_data_dtype('float32')
    img.header.set_slope_inter(1, 0)
    # The display range of the input, which is in other units
    img.header['cal_min'] = img.header['cal_max'] = 0
    return img


def check_radians(phase, name: str = 'The phase'):
    """Raise an error if phase data span more than a full turn, so are not in radians.

    Examples
    --------
    >>> import numpy as np
    >>> check_radians(np.array([-np.pi, np.pi]))
    >>> check_radians(np.array([-4096, 4095]))
    Traceback (most recent call last):
    ...
    ValueError: The phase is not in radians: its values go from -4096 to 4095.

    """
    import numpy as np

    low, high = float(np.nanmin(phase)), float(np.nanmax(phase))
    if high - low > 2 * np.pi + 0.01:
        raise ValueError(f'{name} is not in radians: its values go from {low:g} to {high:g}.')


def check_grids(in_files):
    """Raise an error if images do not have the same shape and affine (within 0.01 mm)."""
    import nibabel as nb
    import numpy as np

    first = nb.load(in_files[0])
    for in_file in in_files[1:]:
        img = nb.load(in_file)
        if img.shape != first.shape:
            raise ValueError(f'{in_file} has shape {img.shape}, not {first.shape}.')

        if not np.allclose(img.affine, first.affine, rtol=0, atol=0.01):
            raise ValueError(f'{in_file} has another affine than {in_files[0]}.')


class _PolarToCartesianInputSpec(BaseInterfaceInputSpec):
    magnitude = File(exists=True, mandatory=True, desc='Magnitude image')
    phase = File(exists=True, mandatory=True, desc='Phase image, in radians')


class _PolarToCartesianOutputSpec(TraitedSpec):
    real = File(exists=True, desc='Real part')
    imaginary = File(exists=True, desc='Imaginary part')


class PolarToCartesian(SimpleInterface):
    """Convert magnitude and phase images into the real and imaginary parts."""

    input_spec = _PolarToCartesianInputSpec
    output_spec = _PolarToCartesianOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        import numpy as np

        check_grids([self.inputs.magnitude, self.inputs.phase])
        img = nb.load(self.inputs.magnitude)
        magnitude = img.get_fdata(dtype='float32')
        phase = nb.load(self.inputs.phase).get_fdata(dtype='float32')
        check_radians(phase, self.inputs.phase)
        for part, function in (('real', np.cos), ('imaginary', np.sin)):
            self._results[part] = os.path.join(runtime.cwd, f'{part}.nii.gz')
            float_image(magnitude * function(phase), img).to_filename(self._results[part])

        return runtime


class _CartesianToPolarInputSpec(BaseInterfaceInputSpec):
    real = File(exists=True, mandatory=True, desc='Real part')
    imaginary = File(exists=True, mandatory=True, desc='Imaginary part')


class _CartesianToPolarOutputSpec(TraitedSpec):
    magnitude = File(exists=True, desc='Magnitude image')
    phase = File(exists=True, desc='Phase image, in radians (-pi to pi)')


class CartesianToPolar(SimpleInterface):
    """Convert the real and imaginary parts into magnitude and phase images."""

    input_spec = _CartesianToPolarInputSpec
    output_spec = _CartesianToPolarOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        import numpy as np

        check_grids([self.inputs.real, self.inputs.imaginary])
        img = nb.load(self.inputs.real)
        real = img.get_fdata(dtype='float32')
        imaginary = nb.load(self.inputs.imaginary).get_fdata(dtype='float32')
        for part, data in (
            ('magnitude', np.hypot(real, imaginary)),
            ('phase', np.arctan2(imaginary, real)),
        ):
            self._results[part] = os.path.join(runtime.cwd, f'{part}.nii.gz')
            float_image(data, img).to_filename(self._results[part])

        return runtime
