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
"""AFNI interfaces."""

import nibabel as nb
from nipype.interfaces import afni
from nipype.interfaces.base import isdefined


class TShift(afni.TShift):
    """AFNI's ``3dTshift``, refusing series too short after removing dummy scans.

    Copied from fMRIPrep's ``fmriprep.workflows.bold.stc.TShift``, so that slice-timing
    correction does not import fMRIPrep's BOLD workflows and configuration.
    """

    def _pre_run_hook(self, runtime):
        ignore = self.inputs.ignore if isdefined(self.inputs.ignore) else 0
        ntsteps = nb.load(self.inputs.in_file).shape[3]
        if ntsteps - ignore < 5:
            raise RuntimeError(
                f'Insufficient length of BOLD data ({ntsteps} time points) after '
                f"discarding {ignore} nonsteady-state (or 'dummy') time points."
            )
        return runtime
