"""Tests for combining the echoes of multi-echo runs (interfaces and workflows)."""

import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest

from fmripost.interfaces.echoes import (
    CombineEchoes,
    check_echo_weights,
    match_echoes,
    read_echo_time,
    weight_echo_times,
)
from fmripost.utils.collect import RunInputs
from fmripost.utils.planning import SpacePlan, StcDecision
from fmripost.workflows import runs
from fmripost.workflows.echoes import (
    init_boldref_combine_wf,
    init_boldref_resample_wf,
    init_echo_combine_wf,
)
from fmripost.workflows.resampling import TargetGrid

ECHO_TIMES = [0.015, 0.035, 0.055]
SHAPE = (4, 5, 3)
NVOLS = 6


def _write(path, data, sidecar=None):
    nb.Nifti1Image(np.asarray(data, dtype='float32'), np.eye(4)).to_filename(path)
    if sidecar is not None:
        Path(str(path).replace('.nii.gz', '.json')).write_text(json.dumps(sidecar))

    return str(path)


def _weights(shape=SHAPE, nechoes=3, seed=0):
    """Weights summing to 1 in every voxel but the first, which has none."""
    rng = np.random.default_rng(seed)
    weights = rng.uniform(0.1, 1, (*shape, nechoes))
    weights /= weights.sum(axis=-1, keepdims=True)
    weights[0, 0, 0] = 0
    return weights


@pytest.fixture
def echo_files(tmp_path):
    """Three echoes and their weights, with sidecars."""
    rng = np.random.default_rng(1)
    echoes = [
        _write(
            tmp_path / f'sub-01_task-rest_echo-{index}_bold.nii.gz',
            rng.uniform(100, 1000, (*SHAPE, NVOLS)),
            {'EchoTime': echo_time},
        )
        for index, echo_time in enumerate(ECHO_TIMES, start=1)
    ]
    weights = _write(
        tmp_path / 'sub-01_task-rest_desc-optcom_weights.nii.gz',
        _weights(),
        {'EchoTime': ECHO_TIMES},
    )
    return {'echoes': echoes, 'weights': weights}


# Echo times and checks


def test_read_echo_time(echo_files, tmp_path):
    assert read_echo_time(echo_files['echoes'][1]) == ECHO_TIMES[1]
    assert weight_echo_times(echo_files['weights']) == ECHO_TIMES

    no_time = _write(tmp_path / 'sub-01_echo-9_bold.nii.gz', np.zeros(SHAPE), {})
    assert read_echo_time(no_time) is None

    no_sidecar = _write(tmp_path / 'sub-01_echo-8_bold.nii.gz', np.zeros(SHAPE))
    assert read_echo_time(no_sidecar) is None


def test_weight_echo_times_errors(tmp_path):
    bare = _write(tmp_path / 'bare_weights.nii.gz', np.zeros((*SHAPE, 2)))
    with pytest.raises(ValueError, match='no sidecar'):
        weight_echo_times(bare)

    no_list = _write(tmp_path / 'scalar_weights.nii.gz', np.zeros((*SHAPE, 2)), {'EchoTime': 1})
    with pytest.raises(ValueError, match='no EchoTime list'):
        weight_echo_times(no_list)


def test_match_echoes():
    assert match_echoes([0.035, 0.015, 0.055], ECHO_TIMES) == [1, 0, 2]
    assert match_echoes([None, 0.035, None], ECHO_TIMES) == [0, 1, 2]

    with pytest.raises(ValueError, match='has 3 volumes, for 2 echoes'):
        match_echoes([0.015, 0.035], ECHO_TIMES)

    with pytest.raises(ValueError, match='matches 0 volumes'):
        match_echoes([0.015, 0.035, 0.07], ECHO_TIMES)

    with pytest.raises(ValueError, match='does not put its volumes in echo order'):
        match_echoes([None, None, None], [0.055, 0.035, 0.015])

    # Known echo times are matched; unknown ones take the remaining volumes in order
    assert match_echoes([None, 0.035, None], [0.035, 0.015, 0.055]) == [1, 0, 2]
    # A known time that contradicts the echo order is refused, not matched by position
    with pytest.raises(ValueError, match='does not put its volumes in echo order'):
        match_echoes([None, 0.055, None], ECHO_TIMES)

    with pytest.raises(ValueError, match='matches 2 volumes'):
        match_echoes([0.015, 0.035, 0.055], [0.015, 0.015000001, 0.055])

    with pytest.raises(ValueError, match='same volume'):
        match_echoes([0.015, 0.015, 0.055], ECHO_TIMES)


def test_check_echo_weights(echo_files, tmp_path):
    echo_times = [read_echo_time(echo) for echo in echo_files['echoes']]
    assert check_echo_weights(echo_files['weights'], echo_times) == [0, 1, 2]

    # Volumes and the echo-time list disagree
    two = _write(tmp_path / 'two_weights.nii.gz', _weights(nechoes=2), {'EchoTime': ECHO_TIMES})
    with pytest.raises(ValueError, match='has 2 volumes, but its sidecar lists 3'):
        check_echo_weights(two, echo_times)

    # Weights that don't sum to 1
    bad = _weights()
    bad[1, 1, 1] *= 2
    off = _write(tmp_path / 'off_weights.nii.gz', bad, {'EchoTime': ECHO_TIMES})
    with pytest.raises(ValueError, match=r'off_weights.nii.gz do not sum to 1 in 1 voxels'):
        check_echo_weights(off, echo_times)

    negative = _weights()
    negative[1, 1, 1] = [-0.5, 1, 0.5]
    neg = _write(tmp_path / 'neg_weights.nii.gz', negative, {'EchoTime': ECHO_TIMES})
    with pytest.raises(ValueError, match='negative weights'):
        check_echo_weights(neg, echo_times)


# CombineEchoes


def test_combine_echoes(echo_files, tmp_path):
    """The echoes are averaged with the weights, renormalized where they don't sum to 1."""
    weights = _weights()
    weights[1, 1, 1] *= 0.5  # e.g., at the edge of the brain after interpolation
    weights_file = _write(tmp_path / 'interpolated_weights.nii.gz', weights)

    # The echoes in reverse order, with the volumes that belong to them
    result = CombineEchoes(
        in_files=echo_files['echoes'][::-1],
        weights=weights_file,
        weight_volumes=[2, 1, 0],
    ).run(cwd=str(tmp_path))
    combined = nb.load(result.outputs.out_file)
    assert combined.shape == (*SHAPE, NVOLS)
    assert combined.get_data_dtype() == np.float32

    echoes = np.stack([nb.load(echo).get_fdata() for echo in echo_files['echoes']], axis=-1)
    expected = (echoes * weights[..., np.newaxis, :]).sum(-1)
    total = weights.sum(-1)
    expected[total > 0] /= total[total > 0, np.newaxis]
    np.testing.assert_allclose(combined.get_fdata(), expected, rtol=1e-5)
    # No weight, no signal
    assert not combined.get_fdata()[0, 0, 0].any()
    # Renormalized: within the range of the echoes
    voxel = echoes[1, 1, 1]
    assert (combined.get_fdata()[1, 1, 1] <= voxel.max(-1) + 1e-3).all()
    assert (combined.get_fdata()[1, 1, 1] >= voxel.min(-1) - 1e-3).all()


def test_combine_echoes_3d(tmp_path):
    echoes = [_write(tmp_path / f'e{index}.nii.gz', np.full(SHAPE, index)) for index in (1, 2)]
    weights = np.zeros((*SHAPE, 2))
    weights[..., 0] = 0.25
    weights[..., 1] = 0.75
    weights_file = _write(tmp_path / 'w.nii.gz', weights)
    result = CombineEchoes(in_files=echoes, weights=weights_file, weight_volumes=[0, 1]).run(
        cwd=str(tmp_path)
    )
    np.testing.assert_allclose(nb.load(result.outputs.out_file).get_fdata(), 1.75)


def test_combine_echoes_errors(echo_files, tmp_path):
    with pytest.raises(ValueError, match='2 weight volumes for 3 echoes'):
        CombineEchoes(
            in_files=echo_files['echoes'],
            weights=echo_files['weights'],
            weight_volumes=[0, 1],
        ).run(cwd=str(tmp_path))

    with pytest.raises(ValueError, match=r'volumes \[0, 1, 5\] needed'):
        CombineEchoes(
            in_files=echo_files['echoes'],
            weights=echo_files['weights'],
            weight_volumes=[0, 1, 5],
        ).run(cwd=str(tmp_path))

    small = _write(tmp_path / 'small_weights.nii.gz', _weights(shape=(2, 2, 2)))
    with pytest.raises(ValueError, match='different grids'):
        CombineEchoes(
            in_files=echo_files['echoes'],
            weights=small,
            weight_volumes=[0, 1, 2],
        ).run(cwd=str(tmp_path))

    short = _write(tmp_path / 'short.nii.gz', np.zeros((*SHAPE, 2)))
    with pytest.raises(ValueError, match='short.nii.gz has shape'):
        CombineEchoes(
            in_files=[*echo_files['echoes'][:2], short],
            weights=echo_files['weights'],
            weight_volumes=[0, 1, 2],
        ).run(cwd=str(tmp_path))


# Workflows


def _run_inputs(echo_files, tmp_path, **kwargs):
    for name in ('hmc.txt', 'run2anat.txt', 'anat2mni6.h5'):
        (tmp_path / name).write_text('')

    boldref = _write(tmp_path / 'boldref.nii.gz', np.zeros(SHAPE))
    mask = _write(tmp_path / 'mask.nii.gz', np.ones(SHAPE))
    values = {
        'bold_file': echo_files['echoes'][0],
        'entities': {'subject': '01', 'task': 'rest'},
        'hmc': str(tmp_path / 'hmc.txt'),
        'coreg_chain': (str(tmp_path / 'run2anat.txt'),),
        'boldrefs': {'run': boldref},
        'bold_mask': mask,
        'anat2std': {'MNI152NLin6Asym': str(tmp_path / 'anat2mni6.h5')},
        'raw_echoes': tuple(echo_files['echoes']),
        'echoes': tuple(echo_files['echoes']),
        'echo_weights': echo_files['weights'],
    }
    values.update(kwargs)
    return RunInputs(**values)


def _mni6(tmp_path, source, **kwargs):
    return SpacePlan(
        'MNI152NLin6Asym',
        {'res': '2'},
        'generate',
        'template',
        anat2std=str(tmp_path / 'anat2mni6.h5'),
        anat2target=(str(tmp_path / 'anat2mni6.h5'),),
        anat2target_inverse=(False,),
        source=source,
        **kwargs,
    )


def test_echo_combine_wf(echo_files, tmp_path):
    run_inputs = _run_inputs(echo_files, tmp_path)
    workflow = init_echo_combine_wf(
        n_echoes=3,
        weights_file=echo_files['weights'],
        weight_volumes=[0, 1, 2],
        run_inputs=run_inputs,
        plan=_mni6(tmp_path, 'echoes'),
        target=TargetGrid(fixed_image=run_inputs.boldrefs['run']),
        mem_gb=2.0,
    )
    weights = workflow.get_node('resample_weights')
    assert weights.inputs.in_file == echo_files['weights']
    assert weights.inputs.order == 1
    assert weights.inputs.output_dtype == 'float32'
    # The weights are in the BOLD reference: no head motion
    assert weights.inputs.transforms == [
        str(tmp_path / 'run2anat.txt'),
        str(tmp_path / 'anat2mni6.h5'),
    ]
    assert weights.inputs.target_ref == run_inputs.boldrefs['run']
    combine = workflow.get_node('combine')
    assert combine.inputs.weight_volumes == [0, 1, 2]
    assert combine.mem_gb == 2.0
    assert 'Each of the 3 echoes' in workflow.__desc__


def test_echo_combine_wf_native_and_func(echo_files, tmp_path):
    run_inputs = _run_inputs(echo_files, tmp_path)
    func = SpacePlan('func', {}, 'generate', 'func', source='echoes')
    workflow = init_echo_combine_wf(
        n_echoes=3,
        weights_file=echo_files['weights'],
        weight_volumes=[0, 1, 2],
        run_inputs=run_inputs,
        plan=func,
        target=TargetGrid(fixed_image=run_inputs.boldrefs['run'], keep_native=True),
        mem_gb=1.0,
    )
    # The weights are in the BOLD reference already, so they are not resampled
    assert 'resample_weights' not in workflow.list_node_names()
    assert workflow.get_node('combine').inputs.weights == echo_files['weights']
    assert 'its BOLD reference' in workflow.__desc__

    native = init_echo_combine_wf(
        n_echoes=3,
        weights_file=echo_files['weights'],
        weight_volumes=[0, 1, 2],
        run_inputs=run_inputs,
        plan=_mni6(tmp_path, 'echoes'),
        target=TargetGrid(fixed_image=run_inputs.boldrefs['run'], keep_native=True),
        mem_gb=1.0,
    )
    assert 'gen_ref' in native.list_node_names()


def test_echo_combine_wf_func_zero_weights(echo_files, tmp_path):
    """In the BOLD reference, voxels without weights are 0, as in fMRIPrep's series.

    The grid is one on which resampling the weights to themselves is not exact.
    """
    affine = nb.affines.from_matvec(
        nb.eulerangles.euler2mat(0.1, 0.2, 0.3) @ np.diag([2.7, 2.7, 2.97]),
        [-107.3, -91.7, -63.1],
    )
    shape = (12, 12, 12)
    rng = np.random.default_rng(3)
    data = rng.uniform(100, 1000, (3, *shape, NVOLS)).astype('float32')
    weights = _weights(shape).astype('float32')
    weights[rng.uniform(size=shape) < 0.3] = 0

    echoes = []
    for index, echo in enumerate(data, start=1):
        echoes.append(str(tmp_path / f'oblique_echo-{index}_bold.nii.gz'))
        nb.Nifti1Image(echo, affine).to_filename(echoes[-1])

    weights_file = str(tmp_path / 'oblique_weights.nii.gz')
    nb.Nifti1Image(weights, affine).to_filename(weights_file)
    boldref = str(tmp_path / 'oblique_boldref.nii.gz')
    nb.Nifti1Image(data[0, ..., 0], affine).to_filename(boldref)

    run_inputs = _run_inputs(echo_files, tmp_path, boldrefs={'run': boldref})
    workflow = init_echo_combine_wf(
        n_echoes=3,
        weights_file=weights_file,
        weight_volumes=[0, 1, 2],
        run_inputs=run_inputs,
        plan=SpacePlan('func', {}, 'generate', 'func', source='echoes'),
        target=TargetGrid(fixed_image=boldref),
        mem_gb=0.1,
    )
    workflow.base_dir = str(tmp_path / 'work')
    workflow.inputs.inputnode.echo_bold = echoes
    workflow.inputs.inputnode.bold_mask = boldref
    result = workflow.run()

    [combine] = [node for node in result.nodes if node.name == 'combine']
    combined = nb.load(combine.result.outputs.out_file).get_fdata()
    assert (combined[weights.sum(axis=3) == 0] == 0).all()
    expected = np.einsum('exyzt,xyze->xyzt', data, weights)
    np.testing.assert_allclose(combined, expected, rtol=1e-5)


def test_boldref_workflows(echo_files, tmp_path):
    run_inputs = _run_inputs(echo_files, tmp_path)
    combine_wf = init_boldref_combine_wf(
        echoes=echo_files['echoes'],
        weights_file=echo_files['weights'],
        weight_volumes=[0, 1, 2],
    )
    assert combine_wf.get_node('combine').inputs.in_files == echo_files['echoes']
    assert '3 preprocessed echoes' in combine_wf.__desc__

    resample_wf = init_boldref_resample_wf(
        run_inputs=run_inputs,
        plan=_mni6(tmp_path, 'boldref'),
        target=TargetGrid(fixed_image=run_inputs.boldrefs['run']),
        omp_nthreads=2,
        mem_gb=1.5,
    )
    resample = resample_wf.get_node('resample')
    assert resample.inputs.order == 3
    assert resample.inputs.output_dtype == 'float32'
    assert resample.inputs.transforms == [
        str(tmp_path / 'run2anat.txt'),
        str(tmp_path / 'anat2mni6.h5'),
    ]
    assert resample.mem_gb == 1.5
    assert resample_wf.get_node('resample_mask').inputs.order == 0
    assert 'interpolated twice' in resample_wf.__desc__

    assert 'raw echoes were not available' in resample_wf.__desc__

    # The raw echoes, combined in the BOLD reference, are resampled in the same way
    from_raw_wf = init_boldref_resample_wf(
        run_inputs=run_inputs,
        plan=_mni6(tmp_path, 'echoes'),
        target=TargetGrid(fixed_image=run_inputs.boldrefs['run']),
    )
    assert from_raw_wf.get_node('resample').inputs.transforms == resample.inputs.transforms
    assert 'as *fMRIPrep* resamples multi-echo series' in from_raw_wf.__desc__
    assert 'interpolated twice' in from_raw_wf.__desc__
    assert 'not available' not in from_raw_wf.__desc__

    with pytest.raises(ValueError, match='not planned to be generated in the BOLD reference'):
        init_boldref_resample_wf(
            run_inputs=run_inputs,
            plan=_mni6(tmp_path, 'single'),
            target=TargetGrid(fixed_image=run_inputs.boldrefs['run']),
        )


GENERATION = runs.Generation(
    stc=StcDecision(apply=False, tzero=None, slice_timing=None, source='sidecars'),
    stc_skip_vols=None,
    jacobian=False,
    fallback_trt=None,
)


def _buffers(echo_files, tmp_path, monkeypatch, plans, *, from_raw=True, **kwargs):
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost.utils.planning import RunPlan

    calls = []

    def resolve(**kwargs):
        calls.append(kwargs)
        return GENERATION

    monkeypatch.setattr(runs, 'resolve_generation', resolve)
    workflow = Workflow(name='run_wf')
    workflow.__desc__ = ''
    run_inputs = _run_inputs(echo_files, tmp_path, **kwargs)
    buffers, generation = runs.init_space_buffers(
        workflow,
        plan=RunPlan(spaces=tuple(plans), processing_key=plans[0].key),
        bold_file=echo_files['echoes'][0],
        metadata={'RepetitionTime': 2.0},
        run_inputs=run_inputs,
        fmriprep_dirs=[],
        omp_nthreads=1,
    )
    # fMRIPrep's processing is replayed only for spaces made from the raw data
    assert len(calls) == int(from_raw)
    assert generation is (GENERATION if from_raw else None)
    return workflow, buffers


def test_space_buffers_from_echoes(echo_files, tmp_path, monkeypatch):
    """Each raw echo is resampled to the BOLD reference, and they are combined there."""
    func = SpacePlan('func', {}, 'generate', 'func', source='echoes')
    workflow, buffers = _buffers(echo_files, tmp_path, monkeypatch, [func])

    names = workflow.list_node_names()
    for index in (1, 2, 3):
        assert f'bold_minimal_echo{index}_wf.validate_bold' in names
        assert f'bold_func_echo{index}_wf.resample' in names

    assert 'echo_combine_func_wf.combine' in names
    assert 'bold_minimal_wf.validate_bold' not in names
    minimal = workflow.get_node('bold_minimal_echo2_wf').get_node('validate_bold')
    assert minimal.inputs.in_file == echo_files['echoes'][1]
    # Each echo, and its processing, is described once
    assert workflow.__desc__.count('not slice-time corrected') == 1
    assert workflow.__desc__.count('resampled to its BOLD reference in a single step') == 1
    assert 'Each of the 3 echoes' in workflow.__desc__
    assert 'interpolated twice' not in workflow.__desc__
    assert not any(name.startswith('boldref_') for name in names)
    assert set(buffers) == {'func'}


def test_space_buffers_from_echoes_other_spaces(echo_files, tmp_path, monkeypatch):
    """The echoes are combined in the BOLD reference once, then resampled to each space."""
    combined = _write(tmp_path / 'anat.nii.gz', np.zeros(SHAPE))
    mni6 = _mni6(tmp_path, 'echoes')
    t1w = SpacePlan('T1w', {}, 'generate', 'anat', source='echoes')
    workflow, buffers = _buffers(
        echo_files,
        tmp_path,
        monkeypatch,
        [mni6, t1w],
        anat={'t1w_preproc': combined, 'mask': combined},
    )

    names = workflow.list_node_names()
    # No echo is resampled to an output space: the BOLD reference is made for them
    for index in (1, 2, 3):
        assert f'bold_func_echo{index}_wf.resample' in names

    assert not any('echo1_wf' in name and 'MNI152NLin6Asym' in name for name in names)
    assert [name for name in names if name.endswith('.combine')] == [
        'echo_combine_func_wf.combine'
    ]
    assert 'boldref_MNI152NLin6Asym_res_2_wf.resample' in names
    assert 'boldref_MNI152NLin6Asym_res_2_wf.resample_mask' in names
    assert 'boldref_T1w_wf.gen_ref' in names
    resample = workflow.get_node('boldref_MNI152NLin6Asym_res_2_wf').get_node('resample')
    assert resample.inputs.transforms == [
        str(tmp_path / 'run2anat.txt'),
        str(tmp_path / 'anat2mni6.h5'),
    ]
    # The weights are applied in the BOLD reference, as they are
    assert 'echo_combine_func_wf.resample_weights' not in names
    combine = workflow.get_node('echo_combine_func_wf').get_node('combine')
    assert combine.inputs.weights == echo_files['weights']
    assert workflow.__desc__.count('resampled to its BOLD reference in a single step') == 1
    assert workflow.__desc__.count('as *fMRIPrep* resamples multi-echo series') == 2
    assert set(buffers) == {'MNI152NLin6Asym:res-2', 'T1w'}


def test_space_buffers_from_echoes_func_and_template(echo_files, tmp_path, monkeypatch):
    """A requested BOLD reference is the series the other spaces are resampled from."""
    func = SpacePlan('func', {}, 'generate', 'func', source='echoes')
    workflow, buffers = _buffers(
        echo_files,
        tmp_path,
        monkeypatch,
        [func, _mni6(tmp_path, 'echoes')],
    )
    names = workflow.list_node_names()
    assert [name for name in names if name.endswith('.combine')] == [
        'echo_combine_func_wf.combine'
    ]
    assert 'boldref_MNI152NLin6Asym_res_2_wf.resample' in names
    assert set(buffers) == {'func', 'MNI152NLin6Asym:res-2'}


def test_space_buffers_from_boldref(echo_files, tmp_path, monkeypatch):
    """Without a combined series in the BOLD reference, the echoes are combined there once."""
    from fmripost.workflows.runs import space_sources

    combined = _write(tmp_path / 'combined_bold.nii.gz', np.zeros((*SHAPE, NVOLS)))
    from_echoes = _mni6(tmp_path, 'boldref')
    from_combined = SpacePlan(
        'T1w',
        {},
        'generate',
        'anat',
        source='boldref',
        boldref_bold=combined,
    )
    workflow, _ = _buffers(
        echo_files,
        tmp_path,
        monkeypatch,
        [from_echoes, from_combined],
        from_raw=False,
        anat={'t1w_preproc': combined, 'mask': combined},
    )
    names = workflow.list_node_names()
    assert 'boldref_combine_wf.combine' in names
    assert 'boldref_MNI152NLin6Asym_res_2_wf.resample' in names
    assert 'boldref_T1w_wf.gen_ref' in names
    assert not any('minimal' in name for name in names)
    t1w = workflow.get_node('boldref_T1w_wf').get_node('inputnode')
    assert t1w.inputs.bold_boldref == combined

    run_inputs = _run_inputs(echo_files, tmp_path)
    assert space_sources(from_echoes, bold_file='raw.nii.gz', run_inputs=run_inputs) == [
        *echo_files['echoes'],
        echo_files['weights'],
        run_inputs.bold_mask,
        str(tmp_path / 'run2anat.txt'),
        str(tmp_path / 'anat2mni6.h5'),
    ]
    assert space_sources(from_combined, bold_file='raw.nii.gz', run_inputs=run_inputs) == [
        combined,
        run_inputs.bold_mask,
        str(tmp_path / 'run2anat.txt'),
    ]
    from_raw = _mni6(tmp_path, 'echoes')
    assert space_sources(from_raw, bold_file='raw.nii.gz', run_inputs=run_inputs) == [
        *echo_files['echoes'],
        echo_files['weights'],
        run_inputs.bold_mask,
        run_inputs.hmc,
        str(tmp_path / 'run2anat.txt'),
        str(tmp_path / 'anat2mni6.h5'),
    ]


def test_space_buffers_single_and_boldref(echo_files, tmp_path, monkeypatch):
    """Spaces from the raw series and from the BOLD reference are built side by side."""
    single = SpacePlan('func', {}, 'generate', 'func')
    combined = _write(tmp_path / 'combined_bold.nii.gz', np.zeros((*SHAPE, NVOLS)))
    from_boldref = _mni6(tmp_path, 'boldref', boldref_bold=combined)
    workflow, _ = _buffers(echo_files, tmp_path, monkeypatch, [single, from_boldref])

    names = workflow.list_node_names()
    assert 'bold_minimal_wf.validate_bold' in names
    assert 'bold_func_wf.resample' in names
    assert 'boldref_MNI152NLin6Asym_res_2_wf.resample' in names
    # fMRIPrep's combined series is used as is
    assert 'boldref_combine_wf.combine' not in names
    assert not any('echo' in name for name in names)


def test_boldref_resample_wf_func(echo_files, tmp_path):
    """The BOLD reference needs no transforms."""
    from nipype.interfaces.base import isdefined

    run_inputs = _run_inputs(echo_files, tmp_path)
    workflow = init_boldref_resample_wf(
        run_inputs=run_inputs,
        plan=SpacePlan('func', {}, 'generate', 'func', source='boldref'),
        target=TargetGrid(fixed_image=run_inputs.boldrefs['run']),
    )
    assert not isdefined(workflow.get_node('resample').inputs.transforms)
    assert 'its BOLD reference' in workflow.__desc__


def test_space_sources_func_with_fieldmap(echo_files, tmp_path):
    """A single-echo series in the BOLD reference comes from the raw series and fieldmap."""
    from fmripost.workflows.runs import space_sources

    run_inputs = _run_inputs(
        echo_files,
        tmp_path,
        fmap_id='auto00000',
        run2fmap='run2fmap.txt',
        fieldmap={'coeffs': 'coeff.nii.gz'},
    )
    single = SpacePlan('func', {}, 'generate', 'func')
    assert space_sources(single, bold_file='raw.nii.gz', run_inputs=run_inputs) == [
        'raw.nii.gz',
        run_inputs.bold_mask,
        run_inputs.hmc,
        'run2fmap.txt',
        'coeff.nii.gz',
    ]
