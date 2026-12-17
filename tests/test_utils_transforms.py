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
"""Tests for fmripost.utils.transforms, adapted from fMRIPrep's."""

import nibabel as nb
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fmripost.utils.transforms import ras_to_volreg, volreg_to_ras


def _grid(oblique=False, shift=(0.0, 0.0, 0.0)):
    """A 48x52x30 LAS image with anisotropic voxels, optionally oblique or shifted."""
    affine = nb.affines.from_matvec(np.diag([-2.5, 2.5, 3.0]), np.add([60.0, -70.0, -40.0], shift))
    if oblique:
        tilt = Rotation.from_rotvec([0.15, -0.1, 0.05]).as_matrix()
        affine = nb.affines.from_matvec(tilt) @ affine

    return nb.Nifti1Image(np.zeros((48, 52, 30), dtype='float32'), affine)


def _random_params(n=20, seed=0):
    """Rows of roll pitch yaw (deg, up to 6) and dS dL dP (mm, up to 4)."""
    rng = np.random.default_rng(seed)
    return np.hstack([rng.uniform(-6, 6, (n, 3)), rng.uniform(-4, 4, (n, 3))])


@pytest.mark.parametrize('oblique', [False, True], ids=['cardinal', 'oblique'])
@pytest.mark.parametrize('shifted_base', [False, True], ids=['same-base', 'shifted-base'])
def test_volreg_roundtrip(oblique, shifted_base):
    reference = _grid(oblique)
    base = _grid(oblique, shift=(4.0, -3.0, 2.0)) if shifted_base else None
    params = _random_params()

    ras = volreg_to_ras(params, reference, base)

    assert ras.shape == (len(params), 4, 4)
    assert np.allclose(ras_to_volreg(ras, reference, base), params, atol=1e-10)


@pytest.mark.parametrize('oblique', [False, True], ids=['cardinal', 'oblique'])
def test_volreg_zero_motion_is_identity(oblique):
    ras = volreg_to_ras(np.zeros((3, 6)), _grid(oblique))
    assert np.allclose(ras, np.eye(4), atol=1e-12)


def test_volreg_single_volume():
    """One row of parameters, or one affine, is accepted without a leading axis."""
    reference = _grid()
    params = _random_params(n=1)

    ras = volreg_to_ras(params[0], reference)

    assert ras.shape == (1, 4, 4)
    assert np.allclose(ras_to_volreg(ras[0], reference), params, atol=1e-10)


def test_volreg_radians():
    reference = _grid(oblique=True)
    params = _random_params()

    radians = ras_to_volreg(volreg_to_ras(params, reference), reference, degrees=False)

    assert np.allclose(np.rad2deg(radians[:, :3]), params[:, :3], atol=1e-10)
    assert np.allclose(radians[:, 3:], params[:, 3:], atol=1e-10)


def test_volreg_storage_orientation():
    """Reversing a voxel axis in storage changes neither the world grid nor the transforms."""
    reference = _grid(oblique=True)
    flipped = reference.as_reoriented([[0, -1], [1, 1], [2, 1]])
    params = _random_params()

    assert np.allclose(
        volreg_to_ras(params, flipped),
        volreg_to_ras(params, reference),
        atol=1e-10,
    )
