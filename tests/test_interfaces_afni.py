"""Tests for fmripost.interfaces.afni."""

import nibabel as nb
import numpy as np
import pytest

from fmripost.interfaces.afni import TShift


def _series(tmp_path, nvols):
    path = tmp_path / 'bold.nii.gz'
    nb.Nifti1Image(np.zeros((2, 2, 2, nvols), dtype='float32'), np.eye(4)).to_filename(path)
    return str(path)


@pytest.mark.parametrize(('nvols', 'ignore'), [(4, None), (7, 3)])
def test_tshift_too_short(tmp_path, nvols, ignore):
    """Fewer than five volumes after the dummy scans is an error."""
    tshift = TShift(in_file=_series(tmp_path, nvols))
    if ignore is not None:
        tshift.inputs.ignore = ignore

    with pytest.raises(RuntimeError, match='Insufficient length of BOLD data'):
        tshift._pre_run_hook(None)


@pytest.mark.parametrize(('nvols', 'ignore'), [(5, None), (8, 3)])
def test_tshift_long_enough(tmp_path, nvols, ignore):
    tshift = TShift(in_file=_series(tmp_path, nvols))
    if ignore is not None:
        tshift.inputs.ignore = ignore

    assert tshift._pre_run_hook('runtime') == 'runtime'
