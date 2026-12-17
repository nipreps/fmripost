# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2024 The NiPreps Developers <nipreps@gmail.com>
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
"""Interfaces for confounds files.

``FilterDropped``, ``AFNIMotionParams`` and ``FMRISummary`` are copied from fMRIPrep's
``fmriprep.interfaces.confounds`` (fMRIPrep 26.0.0rc1).
"""

import nibabel as nb
import nitransforms as nt
import numpy as np
import pandas as pd
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)
from nipype.utils.filemanip import fname_presuffix
from nireports.reportlets.modality.func import fMRIPlot
from niworkflows.interfaces.confounds import (
    _FSLMotionParamsInputSpec as MotionParamsInputSpec,
)
from niworkflows.interfaces.confounds import (
    _FSLMotionParamsOutputSpec as MotionParamsOutputSpec,
)
from niworkflows.utils.timeseries import _cifti_timeseries, _nifti_timeseries

from fmripost.utils.transforms import ras_to_volreg


class _FilterDroppedInputSpec(BaseInterfaceInputSpec):
    in_file = File(exists=True, desc='input CompCor metadata')


class _FilterDroppedOutputSpec(TraitedSpec):
    out_file = File(desc='filtered CompCor metadata')


class FilterDropped(SimpleInterface):
    """Filter dropped components from CompCor metadata files.

    Uses the boolean ``retained`` column to identify rows to keep or filter.
    Copied from fMRIPrep's ``fmriprep.interfaces.confounds.FilterDropped``.
    """

    input_spec = _FilterDroppedInputSpec
    output_spec = _FilterDroppedOutputSpec

    def _run_interface(self, runtime):
        self._results['out_file'] = fname_presuffix(
            self.inputs.in_file,
            suffix='_filtered',
            use_ext=True,
            newpath=runtime.cwd,
        )

        metadata = pd.read_csv(self.inputs.in_file, sep='\t')
        metadata[metadata.retained].to_csv(
            self._results['out_file'],
            sep='\t',
            index=False,
            na_rep='n/a',
        )

        return runtime


class AFNIMotionParams(SimpleInterface):
    """Reconstruct AFNI 3dvolreg motion parameters from affine transforms.

    Copied from fMRIPrep's ``fmriprep.interfaces.confounds.AFNIMotionParams``.

    The parameters are 3dvolreg's, on the RAS+ axes closest to the boldref grid:
    ``trans_*`` (mm) and ``rot_*`` (rad, right-handed) describe the correction
    that maps each volume onto the reference.
    Rotations are composed in 3dvolreg's order, about the center of AFNI's
    de-obliqued grid.

    3dvolreg's axes point left, posterior and superior, so ``trans_x``, ``trans_y``
    and ``trans_z`` are ``-dL``, ``-dP`` and ``dS``, and ``rot_x``, ``rot_y`` and
    ``rot_z`` are ``-pitch``, ``-yaw`` and ``roll``.
    To recover 3dvolreg's ``-1Dfile`` (``roll pitch yaw dS dL dP``, in degrees
    and mm), negate ``trans_x``, ``trans_y``, ``rot_x`` and ``rot_y``, convert
    ``rot_*`` with :func:`numpy.rad2deg`, and take the columns in the order
    ``rot_z rot_x rot_y trans_z trans_x trans_y``.
    """

    input_spec = MotionParamsInputSpec
    output_spec = MotionParamsOutputSpec

    def _run_interface(self, runtime):
        self._results['out_file'] = fname_presuffix(
            self.inputs.boldref_file, suffix='_motion.tsv', newpath=runtime.cwd
        )

        boldref = nb.load(self.inputs.boldref_file)
        hmc = nt.linear.load(self.inputs.xfm_file)
        roll, pitch, yaw, dS, dL, dP = ras_to_volreg(hmc.matrix, boldref, degrees=False).T

        params = pd.DataFrame(
            {
                'trans_x': -dL,
                'trans_y': -dP,
                'trans_z': dS,
                'rot_x': -pitch,
                'rot_y': -yaw,
                'rot_z': roll,
            }
        )
        params.to_csv(self._results['out_file'], sep='\t', index=False, na_rep='n/a')

        return runtime


class _FMRISummaryInputSpec(BaseInterfaceInputSpec):
    in_nifti = File(exists=True, mandatory=True, desc='input BOLD (4D NIfTI file)')
    in_cifti = File(exists=True, desc='input BOLD (CIFTI dense timeseries)')
    in_segm = File(exists=True, desc='volumetric segmentation corresponding to in_nifti')
    confounds_file = File(exists=True, desc="BIDS' _confounds.tsv file")

    str_or_tuple = traits.Either(
        traits.Str,
        traits.Tuple(traits.Str, traits.Either(None, traits.Str)),
        traits.Tuple(traits.Str, traits.Either(None, traits.Str), traits.Either(None, traits.Str)),
    )
    confounds_list = traits.List(
        str_or_tuple, minlen=1, desc='list of headers to extract from the confounds_file'
    )
    tr = traits.Either(None, traits.Float, usedefault=True, desc='the repetition time')
    drop_trs = traits.Int(0, usedefault=True, desc='dummy scans')


class _FMRISummaryOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='written file path')


class FMRISummary(SimpleInterface):
    """Plot the BOLD carpet with confounds above it, as fMRIPrep's summary reportlet.

    Copied from fMRIPrep's ``fmriprep.interfaces.confounds.FMRISummary``.
    """

    input_spec = _FMRISummaryInputSpec
    output_spec = _FMRISummaryOutputSpec

    def _run_interface(self, runtime):
        self._results['out_file'] = fname_presuffix(
            self.inputs.in_nifti, suffix='_fmriplot.svg', use_ext=False, newpath=runtime.cwd
        )

        has_cifti = isdefined(self.inputs.in_cifti)

        # Read input object and create timeseries + segments object
        seg_file = self.inputs.in_segm if isdefined(self.inputs.in_segm) else None
        dataset, segments = _nifti_timeseries(
            nb.load(self.inputs.in_nifti),
            nb.load(seg_file),
            remap_rois=False,
            labels=(
                ('WM+CSF', 'Edge')
                if has_cifti
                else ('Ctx GM', 'dGM', 'sWM+sCSF', 'dWM+dCSF', 'Cb', 'Edge')
            ),
        )

        # Process CIFTI
        if has_cifti:
            cifti_data, cifti_segments = _cifti_timeseries(nb.load(self.inputs.in_cifti))

            if seg_file is not None:
                # Append WM+CSF and Edge masks
                cifti_length = cifti_data.shape[0]
                dataset = np.vstack((cifti_data, dataset))
                segments = {k: np.array(v) + cifti_length for k, v in segments.items()}
                cifti_segments.update(segments)
                segments = cifti_segments
            else:
                dataset, segments = cifti_data, cifti_segments

        dataframe = pd.read_csv(
            self.inputs.confounds_file,
            sep='\t',
            index_col=None,
            dtype='float32',
            na_filter=True,
            na_values='n/a',
        )

        headers = []
        units = {}
        names = {}

        for conf_el in self.inputs.confounds_list:
            if isinstance(conf_el, list | tuple):
                headers.append(conf_el[0])
                if conf_el[1] is not None:
                    units[conf_el[0]] = conf_el[1]

                if len(conf_el) > 2 and conf_el[2] is not None:
                    names[conf_el[0]] = conf_el[2]
            else:
                headers.append(conf_el)

        if not headers:
            data = None
            units = None
        else:
            data = dataframe[headers]

        data = data.rename(columns=names)

        fig = fMRIPlot(
            dataset,
            segments=segments,
            tr=self.inputs.tr,
            confounds=data,
            units=units,
            nskip=self.inputs.drop_trs,
            paired_carpet=has_cifti,
        ).plot()
        fig.savefig(self._results['out_file'], bbox_inches='tight')
        return runtime
