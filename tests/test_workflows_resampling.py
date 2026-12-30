"""Tests for fmripost.workflows.resampling (workflow construction)."""

import dataclasses
import re
from pathlib import Path

import pytest
from nipype.interfaces.base import isdefined

from fmripost.utils.collect import RunInputs
from fmripost.utils.planning import SpacePlan, StcDecision
from fmripost.workflows.resampling import (
    TargetGrid,
    get_target_grid,
    init_bold_minimal_wf,
    init_bold_resample_wf,
)

METADATA = {
    'RepetitionTime': 2.0,
    'SliceTiming': [0.0, 1.0, 0.5, 1.5],
    'PhaseEncodingDirection': 'j-',
    'TotalReadoutTime': 0.05,
}
STC = StcDecision(apply=True, tzero=0.75, slice_timing=(0.0, 1.0, 0.5, 1.5), source='sidecars')
NO_STC = StcDecision(apply=False, tzero=None, slice_timing=None, source='sidecars')


@pytest.fixture
def files(tmp_path):
    names = [
        'bold.nii.gz',
        'hmc.txt',
        'run2session.txt',
        'session2anat.txt',
        'anat2mni6.h5',
        'tpl2tpl.h5',
        'mask.nii.gz',
        'run2fmap.txt',
        'coeff.nii.gz',
        'target.nii.gz',
        'boldref.nii.gz',
        't1w.nii.gz',
        't1w_mask.nii.gz',
    ]
    for name in names:
        (tmp_path / name).write_text('')

    return {name.split('.')[0]: str(tmp_path / name) for name in names}


def _run_inputs(files, **kwargs):
    values = {
        'bold_file': files['bold'],
        'entities': {'subject': '01', 'task': 'rest'},
        'hmc': files['hmc'],
        'coreg_chain': (files['run2session'], files['session2anat']),
        'boldrefs': {'run': files['boldref']},
        'bold_mask': files['mask'],
        'anat2std': {'MNI152NLin6Asym': files['anat2mni6']},
        'anat': {'t1w_preproc': files['t1w'], 'mask': files['t1w_mask']},
    }
    values.update(kwargs)
    return RunInputs(**values)


def _plan(files, action='generate', space='MNI152NLin6Asym', spec=None, kind='template'):
    return SpacePlan(
        space=space,
        spec={'res': '2'} if spec is None else spec,
        action=action,
        kind=kind,
        anat2std=files['anat2mni6'] if kind == 'template' else None,
    )


def _build(files, **kwargs):
    arguments = {
        'metadata': METADATA,
        'run_inputs': _run_inputs(files),
        'plan': _plan(files),
        'target': TargetGrid(fixed_image=files['target']),
        'jacobian': False,
        'omp_nthreads': 4,
        'mem_gb': 3.5,
    }
    arguments.update(kwargs)
    return init_bold_resample_wf(**arguments)


def test_minimal_wf_with_stc(files):
    workflow = init_bold_minimal_wf(
        bold_file=files['bold'],
        metadata=METADATA,
        stc=STC,
        stc_skip_vols=2,
    )
    nodes = set(workflow.list_node_names())
    assert {'validate_bold', 'slice_timing_correction', 'copy_xform', 'outputnode'} <= nodes

    stc = workflow.get_node('slice_timing_correction')
    assert stc.inputs.tzero == 0.75
    assert stc.inputs.ignore == 2
    assert stc.inputs.slice_timing == [0.0, 1.0, 0.5, 1.5]
    assert stc.inputs.tr == '2.0s'
    assert stc.inputs.slice_encoding_direction == 'k'
    assert workflow.get_node('validate_bold').inputs.in_file == files['bold']
    assert 'slice-time corrected to 0.75s' in workflow.__desc__


def test_minimal_wf_without_stc(files):
    workflow = init_bold_minimal_wf(
        bold_file=files['bold'],
        metadata=METADATA,
        stc=NO_STC,
        stc_skip_vols=None,
    )
    assert set(workflow.list_node_names()) == {'validate_bold', 'outputnode'}
    assert 'was not slice-time corrected, as *fMRIPrep* had not' in workflow.__desc__


def test_minimal_wf_requires_dummy_scans_for_stc(files):
    with pytest.raises(ValueError, match='requires the number of dummy scans'):
        init_bold_minimal_wf(
            bold_file=files['bold'], metadata=METADATA, stc=STC, stc_skip_vols=None
        )


def test_resample_wf_template(files):
    workflow = _build(files)
    assert 'gen_ref' not in workflow.list_node_names()

    resample = workflow.get_node('resample')
    assert resample.inputs.hmc_xfm == files['hmc']
    assert resample.inputs.coreg_xfms == [files['run2session'], files['session2anat']]
    assert resample.inputs.anat2target_xfms == [files['anat2mni6']]
    assert resample.inputs.anat2target_inverse == [False]
    assert not isdefined(resample.inputs.anat2std_xfm)
    assert resample.inputs.target_ref == files['target']
    assert resample.inputs.nthreads == 4
    assert resample.n_procs == 4
    assert resample.mem_gb == 3.5
    assert not resample.inputs.jacobian

    mask = workflow.get_node('resample_mask')
    assert mask.inputs.transforms == [
        files['run2session'],
        files['session2anat'],
        files['anat2mni6'],
    ]
    assert mask.inputs.inverse == [False, False, False]
    assert mask.inputs.target_ref == files['target']
    assert mask.inputs.order == 0
    assert 'spatial normalization' in workflow.__desc__
    assert 'TemplateFlow' not in workflow.__desc__


def test_resample_wf_chain(files):
    """A chain of transforms, some inverted, is passed on in order with its flags."""
    plan = dataclasses.replace(
        _plan(files),
        anat2std=None,
        anat2target=(files['anat2mni6'], files['tpl2tpl']),
        anat2target_inverse=(False, True),
    )
    workflow = _build(files, plan=plan)

    resample = workflow.get_node('resample')
    assert resample.inputs.anat2target_xfms == [files['anat2mni6'], files['tpl2tpl']]
    assert resample.inputs.anat2target_inverse == [False, True]
    mask = workflow.get_node('resample_mask')
    assert mask.inputs.transforms[-2:] == [files['anat2mni6'], files['tpl2tpl']]
    assert mask.inputs.inverse == [False, False, False, True]
    # The second transform is not fMRIPrep's
    assert "TemplateFlow's template-to-template transforms" in workflow.__desc__


def test_resample_wf_anat(files):
    target = TargetGrid(fixed_image=files['t1w'], fov_mask=files['t1w_mask'], keep_native=True)
    workflow = _build(files, plan=_plan(files, space='T1w', spec={}, kind='anat'), target=target)

    resample = workflow.get_node('resample')
    assert resample.inputs.coreg_xfms == [files['run2session'], files['session2anat']]
    assert not resample.inputs.anat2std_xfm
    mask = workflow.get_node('resample_mask')
    assert mask.inputs.transforms == [files['run2session'], files['session2anat']]

    # As fMRIPrep: the extent of the T1w image at the resolution of the BOLD reference
    gen_ref = workflow.get_node('gen_ref')
    assert gen_ref.inputs.fixed_image == files['t1w']
    assert gen_ref.inputs.moving_image == files['boldref']
    assert gen_ref.inputs.fov_mask == files['t1w_mask']
    assert gen_ref.inputs.keep_native
    assert 'spatial normalization' not in workflow.__desc__


def test_resample_wf_func(files):
    workflow = _build(
        files,
        plan=_plan(files, space='boldref', spec={}, kind='func'),
        target=TargetGrid(fixed_image=files['boldref']),
    )
    resample = workflow.get_node('resample')
    assert resample.inputs.hmc_xfm == files['hmc']
    assert not resample.inputs.coreg_xfms
    assert not resample.inputs.anat2std_xfm
    assert resample.inputs.target_ref == files['boldref']

    mask = workflow.get_node('resample_mask')
    assert not mask.inputs.transforms
    assert mask.inputs.target_ref == files['boldref']
    assert 'combining head-motion correction with' in workflow.__desc__


def test_resample_wf_with_fieldmap(files):
    run_inputs = _run_inputs(
        files,
        fmap_id='auto00000',
        run2fmap=files['run2fmap'],
        fieldmap={'coeffs': [files['coeff']]},
    )
    workflow = _build(files, run_inputs=run_inputs, jacobian=True, fallback_trt=0.04)
    resample = workflow.get_node('resample')
    assert resample.inputs.run2fmap_xfm == files['run2fmap']
    assert resample.inputs.fmap_coeffs == [files['coeff']]
    assert resample.inputs.jacobian
    assert resample.inputs.fallback_trt == 0.04
    assert 'fieldmap auto00000, with Jacobian modulation' in workflow.__desc__


def test_resample_wf_with_dynamic_fieldmap(files):
    run_inputs = _run_inputs(
        files,
        fmap_id='medic',
        dynamic_fmap=True,
        fieldmap={'fieldmap': files['coeff']},
    )
    workflow = _build(files, run_inputs=run_inputs)
    resample = workflow.get_node('resample')
    assert resample.inputs.dynamic_fmap == files['coeff']
    assert not isdefined(resample.inputs.run2fmap_xfm)
    assert not resample.inputs.fmap_coeffs
    assert 'corrected with dynamic fieldmap medic' in workflow.__desc__


def test_resample_wf_rejects_collected_space(files):
    with pytest.raises(ValueError, match='planned to be collected'):
        _build(files, plan=_plan(files, action='collect'))


#: TemplateFlow has spelled resolutions both res-01 and res-1
_RES = re.compile(r'res-0+(?=[1-9])')


def test_get_target_grid_template(files):
    target = get_target_grid(_plan(files), _run_inputs(files))
    assert (
        _RES.sub('res-', Path(target.fixed_image).name) == 'tpl-MNI152NLin6Asym_res-2_T1w.nii.gz'
    )
    assert Path(target.fixed_image).exists()
    assert not target.keep_native
    assert target.fov_mask is None


@pytest.mark.parametrize('spec', [{}, {'res': 'native'}])
def test_get_target_grid_native_template(files, spec):
    target = get_target_grid(_plan(files, spec=spec), _run_inputs(files))
    assert (
        _RES.sub('res-', Path(target.fixed_image).name) == 'tpl-MNI152NLin6Asym_res-1_T1w.nii.gz'
    )
    assert _RES.sub('res-', Path(target.fov_mask).name) == (
        'tpl-MNI152NLin6Asym_res-1_desc-brain_mask.nii.gz'
    )
    assert target.keep_native


@pytest.mark.parametrize(
    ('spec', 'expected'),
    [
        ({'res': '2'}, {'resolution': 2}),
        ({'res': 'native'}, {'resolution': 1}),
        ({'res': '1', 'cohort': '2'}, {'resolution': 1, 'cohort': '2'}),
    ],
)
def test_get_target_grid_selects_templates_as_fmriprep(files, monkeypatch, spec, expected):
    """Templates are selected with smriprep's fetch_template_files, as by fMRIPrep."""
    import smriprep.interfaces.templateflow as smriprep_tf

    calls = []

    def fetch(template, specs):
        calls.append((template, dict(specs)))
        return {'t1w': Path('t1w.nii.gz'), 'mask': Path('mask.nii.gz'), 't2w': None}

    monkeypatch.setattr(smriprep_tf, 'fetch_template_files', fetch)
    target = get_target_grid(_plan(files, space='MNIPediatricAsym', spec=spec), _run_inputs(files))
    assert calls == [('MNIPediatricAsym', expected)]
    assert target.fixed_image == 't1w.nii.gz'

    def fetch_none(template, specs):
        return {'t1w': [], 'mask': Path('mask.nii.gz'), 't2w': None}

    monkeypatch.setattr(smriprep_tf, 'fetch_template_files', fetch_none)
    with pytest.raises(ValueError, match='No single TemplateFlow t1w image'):
        get_target_grid(_plan(files, space='MNIPediatricAsym', spec=spec), _run_inputs(files))


def test_get_target_grid_nonstandard(files):
    run_inputs = _run_inputs(files)
    anat = get_target_grid(_plan(files, space='T1w', spec={}, kind='anat'), run_inputs)
    assert anat == TargetGrid(
        fixed_image=files['t1w'],
        fov_mask=files['t1w_mask'],
        keep_native=True,
    )

    t2w_only = _run_inputs(files, anat={'t2w_preproc': files['t1w'], 'mask': files['t1w_mask']})
    anat = get_target_grid(_plan(files, space='anat', spec={}, kind='anat'), t2w_only)
    assert anat.fixed_image == files['t1w']

    func = get_target_grid(_plan(files, space='func', spec={}, kind='func'), run_inputs)
    assert func == TargetGrid(fixed_image=files['boldref'])


def test_get_target_grid_explicit_image(files):
    """A plan with a target image (a CIFTI atlas) is resampled on its grid."""
    plan = dataclasses.replace(_plan(files), target_image=files['target'])
    assert get_target_grid(plan, _run_inputs(files)) == TargetGrid(fixed_image=files['target'])
