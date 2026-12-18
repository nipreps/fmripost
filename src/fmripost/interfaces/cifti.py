"""Write CIFTI-2 dense scalar files of maps, as niworkflows writes dense time series.

.. autoclass:: GenerateCiftiScalar

"""

import json
from pathlib import Path

import nibabel as nb
import numpy as np
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    traits,
)


class _GenerateCiftiScalarInputSpec(BaseInterfaceInputSpec):
    in_file = File(
        mandatory=True,
        exists=True,
        desc='3D or 4D map in MNI152NLin6Asym, on the grid of the HCP atlas',
    )
    surface_maps = traits.List(
        File(exists=True),
        mandatory=True,
        minlen=2,
        maxlen=2,
        desc='the map on fsLR, as functional GIFTI files (L, R)',
    )
    grayordinates = traits.Enum('91k', '170k', usedefault=True, desc='grayordinate density')
    map_names = traits.List(
        traits.Str,
        desc='a name per map (volume), or none to number them',
    )


class _GenerateCiftiScalarOutputSpec(TraitedSpec):
    out_file = File(desc='the dense scalar file (.dscalar.nii)')
    out_metadata = File(desc='its metadata, as a JSON file')


class GenerateCiftiScalar(SimpleInterface):
    """Combine a map's fsLR surfaces and its MNI152NLin6Asym volume in a dense scalar file.

    Modeled on niworkflows' ``GenerateCifti``, whose code builds the brain models, so
    the grayordinates are the same as those of fMRIPrep's dense time series. The series
    axis is replaced with a scalar axis, with one entry per map. Like ``GenerateCifti``,
    it doesn't check the volume's grid: check it first (see
    :func:`~fmripost.workflows.surfaces.check_cifti_grid`).
    """

    input_spec = _GenerateCiftiScalarInputSpec
    output_spec = _GenerateCiftiScalarOutputSpec

    def _run_interface(self, runtime):
        from niworkflows.interfaces.cifti import _create_cifti_image, _prepare_cifti

        volume = nb.load(self.inputs.in_file)
        data = np.asanyarray(volume.dataobj, dtype='float32')
        if data.ndim == 3:
            data = data[..., np.newaxis]

        n_maps = data.shape[3]
        names = list(self.inputs.map_names) if self.inputs.map_names else []
        if names and len(names) != n_maps:
            raise ValueError(f'{len(names)} map names were given for {n_maps} maps.')

        names = names or [f'map{index:03d}' for index in range(n_maps)]
        for hemi, path in zip('LR', self.inputs.surface_maps, strict=True):
            n_surface = len(nb.load(path).darrays)
            if n_surface != n_maps:
                raise ValueError(
                    f'The hemi-{hemi} surface map has {n_surface} maps, and the volume '
                    f'{n_maps}: {path}'
                )

        # niworkflows builds a dense time series of a 4D image: build it, then replace
        # its series axis
        series_file = Path(runtime.cwd) / 'map.nii.gz'
        nb.Nifti1Image(data, volume.affine, volume.header).to_filename(series_file)
        surface_labels, volume_labels, metadata = _prepare_cifti(self.inputs.grayordinates)
        dense = nb.load(
            _create_cifti_image(
                str(series_file),
                volume_labels,
                list(self.inputs.surface_maps),
                surface_labels,
                1.0,
                metadata,
            )
        )
        header = nb.cifti2.Cifti2Header.from_axes(
            (nb.cifti2.ScalarAxis(names), dense.header.get_axis(1)),
        )
        header.matrix.metadata = dense.header.matrix.metadata
        scalar = nb.Cifti2Image(
            np.asanyarray(dense.dataobj, dtype='float32'),
            header=header,
        )
        scalar.nifti_header.set_intent('NIFTI_INTENT_CONNECTIVITY_DENSE_SCALARS')
        out_file = Path(runtime.cwd) / 'map.dscalar.nii'
        scalar.to_filename(out_file)
        Path(dense.get_filename()).unlink()
        series_file.unlink()

        metadata_file = Path(runtime.cwd) / 'map.dscalar.json'
        metadata_file.write_text(json.dumps(metadata, indent=2))
        self._results['out_file'] = str(out_file)
        self._results['out_metadata'] = str(metadata_file)
        return runtime
