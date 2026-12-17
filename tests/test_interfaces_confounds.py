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
"""Tests for fmripost.interfaces.confounds."""

import nibabel as nb
import nitransforms as nt
import numpy as np
import pandas as pd
import pytest
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
from nipype.pipeline import engine as pe
from niworkflows.interfaces.itk import MCFLIRT2ITK
from scipy.spatial.transform import Rotation

from fmripost.interfaces.confounds import AFNIMotionParams, FilterDropped, FMRISummary
from fmripost.utils.transforms import volreg_to_ras


def test_filter_dropped(tmp_path):
    """Only rows whose ``retained`` column is true are kept."""
    in_file = tmp_path / 'metadata.tsv'
    pd.DataFrame(
        {
            'component': ['c00', 'c01', 'c02'],
            'retained': [True, False, True],
            'mask': ['CSF', 'n/a', 'WM'],
        }
    ).to_csv(in_file, sep='\t', index=False)

    result = FilterDropped(in_file=str(in_file)).run(cwd=str(tmp_path))

    out = pd.read_csv(result.outputs.out_file, sep='\t')
    assert result.outputs.out_file.endswith('metadata_filtered.tsv')
    assert out['component'].tolist() == ['c00', 'c02']
    assert out['retained'].all()


@pytest.fixture(scope='module')
def data_dir():
    """fMRIPrep's interface test data: a BOLD reference, and 3dvolreg and MCFLIRT outputs."""
    from fmriprep.interfaces.tests.data import load

    with load.as_path() as path:
        yield path


# The tests below are fMRIPrep's (fmriprep/interfaces/tests/test_confounds.py, fMRIPrep
# 26.0.0rc1), run against fmripost's copy of AFNIMotionParams.


def _as_oblique(img):
    """The image with its affine tilted by 0.2 rad about the RAS x axis, through its center."""
    center = (img.affine @ np.r_[(np.array(img.shape[:3]) - 1) / 2, 1])[:3]
    R = Rotation.from_rotvec([0.2, 0.0, 0.0]).as_matrix()
    tilt = nb.affines.from_matvec(R, center - R @ center)
    return nb.Nifti1Image(np.asanyarray(img.dataobj), tilt @ img.affine, img.header)


def _volreg_columns(motion_tsv):
    """AFNIMotionParams output in 3dvolreg's -1Dfile order, signs and units."""
    derived = pd.read_csv(motion_tsv, sep='\t')
    assert list(derived.columns) == ['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z']
    # 3dvolreg's axes are L, P and S
    derived[['trans_x', 'trans_y', 'rot_x', 'rot_y']] *= -1
    rot = np.rad2deg(derived[['rot_z', 'rot_x', 'rot_y']].to_numpy())
    return np.hstack((rot, derived[['trans_z', 'trans_x', 'trans_y']].to_numpy()))


def _as_ail(img):
    """The image stored as AIL: L/R on the last voxel axis, with a positive determinant."""
    return img.as_reoriented(ornt_transform(io_orientation(img.affine), axcodes2ornt('AIL')))


@pytest.mark.parametrize(
    ('volreg_dir', 'transform'),
    [
        pytest.param('volreg_large_motion', None, id='las'),
        pytest.param('volreg_large_motion_ail', _as_ail, id='ail'),
        pytest.param('volreg_large_motion_oblique', _as_oblique, id='oblique'),
    ],
)
def test_AFNIMotionParams(tmp_path, data_dir, volreg_dir, transform):
    """AFNIMotionParams reproduces 3dvolreg's -1Dfile from 3dvolreg's -1Dmatrix_save.

    The transform comes from 3dvolreg's own matrices through nitransforms, not
    from VolregToITK, so this does not depend on fMRIPrep's conversion code.
    """
    boldref_file = data_dir / 'sub-01_task-mixedgamblestask_run-01_desc-hmc_boldref.nii.gz'
    if transform is not None:
        boldref = transform(nb.load(boldref_file))
        boldref_file = tmp_path / 'boldref.nii.gz'
        boldref.to_filename(boldref_file)

    volreg_out = data_dir / volreg_dir
    xfm_file = tmp_path / 'hmc.txt'
    nt.linear.load(
        volreg_out / 'volreg.aff12.1D', fmt='afni', reference=boldref_file, moving=boldref_file
    ).to_filename(xfm_file, fmt='itk')

    motion = pe.Node(
        AFNIMotionParams(xfm_file=str(xfm_file), boldref_file=str(boldref_file)),
        name='afni_motion',
        base_dir=str(tmp_path),
    )
    derived = _volreg_columns(motion.run().outputs.out_file)

    # 3dvolreg's -1Dfile columns: roll pitch yaw (deg), dS dL dP (mm)
    oned = np.loadtxt(volreg_out / 'volreg.1D')
    # -1Dmatrix_save has 6 significant digits, which leaves about 5e-5 deg and 7e-5 mm
    assert np.allclose(derived[:, :3], oned[:, :3], atol=2e-4)
    assert np.allclose(derived[:, 3:], oned[:, 3:], atol=1e-3)


def test_AFNIMotionParams_mcflirt_transforms(tmp_path, data_dir):
    """With transforms from MCFLIRT, as when --hmc 3dvolreg reuses precomputed ones,
    the parameters still describe the transforms."""
    boldref_file = data_dir / 'sub-01_task-mixedgamblestask_run-01_desc-hmc_boldref.nii.gz'
    mcflirt_out = data_dir / 'mcflirt_large_motion'
    fsl2itk = pe.Node(
        MCFLIRT2ITK(
            in_files=[str(mat) for mat in sorted(mcflirt_out.glob('MAT_*'))],
            in_reference=str(boldref_file),
            in_source=str(boldref_file),
        ),
        name='fsl2itk',
        base_dir=str(tmp_path),
    )
    xfm_file = fsl2itk.run().outputs.out_file

    motion = pe.Node(
        AFNIMotionParams(xfm_file=xfm_file, boldref_file=str(boldref_file)),
        name='afni_motion',
        base_dir=str(tmp_path),
    )
    oned = _volreg_columns(motion.run().outputs.out_file)

    # MCFLIRT's matrices are rigid only to their 6 printed decimals
    assert np.allclose(
        volreg_to_ras(oned, nb.load(boldref_file)), nt.linear.load(xfm_file).matrix, atol=1e-3
    )


@pytest.mark.parametrize('axcodes', ['LAS', 'RAS', 'AIL', 'PLS'])
def test_AFNIMotionParams_ras(tmp_path, data_dir, axcodes):
    """Columns are RAS+ translations and right-handed rotations about RAS+ axes,
    of the correction that maps each volume onto the reference, however the boldref is stored.
    """
    boldref = nb.load(data_dir / 'sub-01_task-mixedgamblestask_run-01_desc-hmc_boldref.nii.gz')
    boldref_file = tmp_path / 'boldref.nii.gz'
    boldref.as_reoriented(
        ornt_transform(io_orientation(boldref.affine), axcodes2ornt(axcodes))
    ).to_filename(boldref_file)

    translation = np.eye(4)
    translation[:3, 3] = [1.0, 2.0, 3.0]
    rotations = [np.eye(4) for _ in range(3)]
    for axis, rotation in enumerate(rotations):
        rotation[:3, :3] = Rotation.from_rotvec(0.05 * np.eye(3)[axis]).as_matrix()
    corrections = np.stack([translation, *rotations])

    # nitransforms' affines map reference coordinates to volume coordinates
    xfm_file = tmp_path / 'hmc.txt'
    nt.linear.LinearTransformsMapping(
        np.linalg.inv(corrections), reference=boldref_file
    ).to_filename(xfm_file, fmt='itk')

    motion = pe.Node(
        AFNIMotionParams(xfm_file=str(xfm_file), boldref_file=str(boldref_file)),
        name='afni_motion',
        base_dir=str(tmp_path),
    )
    derived = pd.read_csv(motion.run().outputs.out_file, sep='\t')
    trans = derived[['trans_x', 'trans_y', 'trans_z']].to_numpy()
    rot = derived[['rot_x', 'rot_y', 'rot_z']].to_numpy()

    assert np.allclose(trans[0], [1.0, 2.0, 3.0])
    assert np.allclose(rot, np.r_[[np.zeros(3)], 0.05 * np.eye(3)])


def _summary_inputs(tmp_path, n_vols=12):
    rng = np.random.default_rng(0)
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    bold = tmp_path / 'bold.nii.gz'
    nb.Nifti1Image(rng.normal(100, 5, (6, 6, 6, n_vols)).astype('float32'), affine).to_filename(
        bold
    )
    segm = np.zeros((6, 6, 6), dtype='uint8')
    for label in range(1, 7):
        segm[label - 1, 1:5, 1:5] = label

    segm_file = tmp_path / 'segm.nii.gz'
    nb.Nifti1Image(segm, affine).to_filename(segm_file)
    confounds = tmp_path / 'confounds.tsv'
    pd.DataFrame(
        {
            'global_signal': rng.normal(size=n_vols),
            'framewise_displacement': [np.nan, *rng.uniform(0, 1, n_vols - 1)],
        },
    ).to_csv(confounds, sep='\t', index=False, na_rep='n/a')
    return bold, segm_file, confounds


def test_FMRISummary(tmp_path):
    bold, segm_file, confounds = _summary_inputs(tmp_path)
    summary = pe.Node(
        FMRISummary(
            in_nifti=str(bold),
            in_segm=str(segm_file),
            confounds_file=str(confounds),
            confounds_list=[
                ('global_signal', None, 'GS'),
                ('framewise_displacement', 'mm', 'FD'),
            ],
            tr=2.0,
            drop_trs=2,
        ),
        name='summary',
        base_dir=str(tmp_path),
    )
    out_file = summary.run().outputs.out_file

    assert out_file.endswith('_fmriplot.svg')
    assert '<svg' in open(out_file).read(2000)


def _dense_series(path, n_vols=12):
    """A small CIFTI-2 dense time series: both cortices and a cerebellar voxel group."""
    from nibabel import cifti2

    rng = np.random.default_rng(1)
    brain_models = (
        cifti2.BrainModelAxis.from_surface(np.arange(20), 30, name='CortexLeft')
        + cifti2.BrainModelAxis.from_surface(np.arange(20), 30, name='CortexRight')
        + cifti2.BrainModelAxis.from_mask(
            np.pad(np.ones((2, 2, 2), dtype=bool), 2),
            affine=np.diag([3.0, 3.0, 3.0, 1.0]),
            name='CerebellumLeft',
        )
    )
    series = cifti2.SeriesAxis(start=0, step=2.0, size=n_vols)
    data = rng.normal(100, 5, (n_vols, len(brain_models))).astype('float32')
    img = cifti2.Cifti2Image(data, header=(series, brain_models))
    img.nifti_header.set_intent('ConnDenseSeries')
    img.to_filename(path)
    return path


def test_FMRISummary_cifti(tmp_path):
    """With a CIFTI series, the volumetric segmentation adds WM+CSF and Edge rows."""
    bold, _, confounds = _summary_inputs(tmp_path)
    segm = np.zeros((6, 6, 6), dtype='uint8')
    segm[0, 1:5, 1:5] = 1
    segm[1, 1:5, 1:5] = 2
    segm_file = tmp_path / 'segm_cifti.nii.gz'
    nb.Nifti1Image(segm, np.diag([3.0, 3.0, 3.0, 1.0])).to_filename(segm_file)

    summary = pe.Node(
        FMRISummary(
            in_nifti=str(bold),
            in_cifti=str(_dense_series(tmp_path / 'bold.dtseries.nii')),
            in_segm=str(segm_file),
            confounds_file=str(confounds),
            # A plain column name, without units or a display name
            confounds_list=['global_signal'],
            tr=2.0,
        ),
        name='summary_cifti',
        base_dir=str(tmp_path),
    )
    assert summary.run().outputs.out_file.endswith('_fmriplot.svg')
