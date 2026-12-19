"""Tests for fmripost.workflows.maps and fmripost.interfaces.cifti."""

import logging
import shutil
import tempfile
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
from nipype.interfaces.base import isdefined

from fmripost.utils.collect import RunInputs
from fmripost.utils.planning import RunPlan, SpacePlan
from fmripost.workflows.maps import init_map_to_spaces_wf, map_chain, map_output_plans

#: Resampling nodes check that their transforms and targets exist, so they are
#: written here (see the ``_files`` fixture); the paths are needed at collection
ROOT = Path(tempfile.mkdtemp(prefix='fmripost-maps-'))


def _xfm(frm, to, extension='.h5'):
    return str(ROOT / f'sub-01_from-{frm}_to-{to}_mode-image_xfm{extension}')


COREG = str(ROOT / 'sub-01_task-rest_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt')
XFMS = (_xfm('T1w', 'MNI152NLin6Asym'), _xfm('MNI152NLin6Asym', 'T1w'))
BOLDREF = str(ROOT / 'boldref.nii.gz')
DSEG = str(ROOT / 'dseg.nii.gz')


@pytest.fixture(scope='module', autouse=True)
def _files():
    for path in (COREG, *XFMS, BOLDREF, DSEG, ROOT / 'T1w.nii.gz', ROOT / 'T1w_mask.nii.gz'):
        Path(path).write_text('')

    yield
    shutil.rmtree(ROOT, ignore_errors=True)


def _pair(name):
    return {'L': f'/s/hemi-L_{name}', 'R': f'/s/hemi-R_{name}'}


SURFACES = {
    'white': _pair('white.surf.gii'),
    'pial': _pair('pial.surf.gii'),
    'midthickness': _pair('midthickness.surf.gii'),
    'cortex_mask': _pair('desc-cortex_mask.label.gii'),
    'spheres': {'fsLR:desc-msmsulc': _pair('space-fsLR_desc-msmsulc_sphere.surf.gii')},
}


def _run_inputs(**kwargs):
    values = {
        'bold_file': 'sub-01_task-rest_bold.nii.gz',
        'entities': {'subject': '01', 'task': 'rest'},
        'coreg_chain': (COREG,),
        'anat_xfms': XFMS,
        'boldrefs': {'run': BOLDREF},
        'anat': {'t1w_preproc': str(ROOT / 'T1w.nii.gz'), 'mask': str(ROOT / 'T1w_mask.nii.gz')},
        'surfaces': SURFACES,
    }
    values.update(kwargs)
    return RunInputs(**values)


MNI6 = SpacePlan(
    'MNI152NLin6Asym',
    {'res': '2'},
    'generate',
    'template',
    anat2target=(XFMS[0],),
    anat2target_inverse=(False,),
    source='input',
)
T1W = SpacePlan('T1w', {}, 'generate', 'anat', source='input')
FUNC = SpacePlan('func', {}, 'generate', 'func', source='input')


@pytest.mark.parametrize(
    ('source', 'plan', 'expected'),
    [
        ('func', FUNC, ([], [])),
        ('func', MNI6, ([COREG, XFMS[0]], [False, False])),
        ('func', T1W, ([COREG], [False])),
        # A collected plan has no chain: it is searched for
        (
            'func',
            SpacePlan('MNI152NLin6Asym', {'res': '2'}, 'collect', 'template'),
            (
                [COREG, XFMS[0]],
                [False, False],
            ),
        ),
        # Round trips: to the BOLD reference, the coregistration is inverted
        ('MNI152NLin6Asym', FUNC, ([XFMS[1], COREG], [False, True])),
        ('MNI152NLin6Asym', T1W, ([XFMS[1]], [False])),
        ('T1w', MNI6, ([XFMS[0]], [False])),
    ],
)
def test_map_chain(source, plan, expected):
    assert map_chain(_run_inputs(), source, plan) == expected


def test_map_chain_failures():
    no_coreg = _run_inputs(coreg_chain=None)
    with pytest.raises(ValueError, match='No coregistration transforms to bring the func map'):
        map_chain(no_coreg, 'func', MNI6)

    with pytest.raises(ValueError, match='No coregistration transforms to bring the T1w map'):
        map_chain(no_coreg, 'T1w', FUNC)

    surface = SpacePlan('fsnative', {}, 'generate', 'surface')
    with pytest.raises(ValueError, match='No transform chain can reach fsnative'):
        map_chain(_run_inputs(), 'func', surface)


def _surface_plans():
    anat = SpacePlan('anat', {}, 'generate', 'anat', internal=True, source='input')
    fsnative = SpacePlan('fsnative', {}, 'generate', 'surface', depends_on=('anat',))
    fslr = SpacePlan(
        'fsLR',
        {'den': '32k'},
        'generate',
        'surface',
        internal=True,
        depends_on=('anat',),
        template_files={'sphere': _pair('tpl-fsLR_den-32k_sphere.surf.gii')},
        subject_sphere='fsLR:desc-msmsulc',
    )
    cifti = SpacePlan(
        'fsLR',
        {'den': '91k'},
        'generate',
        'cifti',
        depends_on=('fsLR:den-32k', 'MNI152NLin6Asym:res-2'),
        template_files={'dparc': _pair('dparc.label.gii'), 'dseg': DSEG},
    )
    mni6 = SpacePlan(**{**MNI6.__dict__, 'internal': True, 'target_image': DSEG})
    return RunPlan(spaces=(FUNC, T1W, mni6, anat, fsnative, fslr, cifti), processing_key='func')


def _edges(workflow):
    return {(src.name, dst.name) for src, dst in workflow._graph.edges()}


def test_map_to_spaces_continuous():
    run_plan = _surface_plans()
    workflow = init_map_to_spaces_wf(
        run_plan=run_plan,
        run_inputs=_run_inputs(),
        order=1,
        output_dtype='float32',
        data='delay map',
    )
    fields = workflow.get_node('outputnode').inputs.copyable_trait_names()
    assert set(fields) == {'func', 'T1w', 'fsnative', 'fsLR_den_91k', 'fsLR_den_91k_metadata'}
    edges = _edges(workflow)
    # The map is already in func; the CIFTI file needs anat and MNI6, which aren't outputs
    assert ('inputnode', 'outputnode') in edges
    assert ('resample_anat_wf', 'surf_fsnative_wf') in edges
    assert ('resample_anat_wf', 'cifti_fsLR_den_91k_wf') in edges
    assert ('resample_MNI152NLin6Asym_res_2_wf', 'cifti_fsLR_den_91k_wf') in edges
    assert ('resample_T1w_wf', 'outputnode') in edges
    # Maps on surfaces are written as shape GIFTI files
    assert ('surf_fsnative_wf', 'shape_gifti_fsnative') in edges
    assert ('shape_gifti_fsnative', 'outputnode') in edges
    # The internal fsLR surface isn't sampled on its own
    assert 'surf_fsLR_den_32k_wf' not in {
        name.split('.')[0] for name in workflow.list_node_names()
    }

    resample = workflow.get_node('resample_MNI152NLin6Asym_res_2_wf.resample').inputs
    assert (resample.order, resample.output_dtype) == (1, 'float32')
    assert resample.transforms == [COREG, XFMS[0]]
    assert resample.target_ref == DSEG
    assert workflow.get_node(
        'cifti_fsLR_den_91k_wf.bold_grayords_wf.gen_cifti'
    ).interface.__class__.__name__ == ('GenerateCiftiScalar')
    assert 'The delay map was resampled to T1w in one step' in workflow.__desc__
    assert 'The delay map in the anatomical reference was sampled' in workflow.__desc__
    assert 'MNI152NLin6Asym delay map' in workflow.__desc__


def test_map_to_spaces_labels(caplog):
    run_plan = _surface_plans()
    assert [plan.key for plan in map_output_plans(run_plan, labels=True)] == ['func', 'T1w']
    with caplog.at_level(logging.INFO, logger='nipype.workflow'):
        workflow = init_map_to_spaces_wf(
            run_plan=run_plan,
            run_inputs=_run_inputs(),
            order=0,
            output_dtype='uint8',
            data='parcellation',
        )

    assert 'the parcellation is not written in fsnative, fsLR:den-91k' in caplog.text
    fields = workflow.get_node('outputnode').inputs.copyable_trait_names()
    assert set(fields) == {'func', 'T1w'}
    names = {name.split('.')[0] for name in workflow.list_node_names()}
    assert names == {'inputnode', 'outputnode', 'resample_T1w_wf'}
    assert 'nearest-neighbor' in workflow.__desc__


def test_map_to_spaces_from_template():
    """A map made in a template is brought back to the BOLD reference."""
    run_plan = RunPlan(spaces=(FUNC,), processing_key='func')
    workflow = init_map_to_spaces_wf(
        run_plan=run_plan,
        run_inputs=_run_inputs(),
        order=1,
        output_dtype='float32',
        source='MNI152NLin6Asym',
    )
    resample = workflow.get_node('resample_func_wf.resample').inputs
    assert resample.transforms == [XFMS[1], COREG]
    assert resample.inverse == [False, True]
    assert resample.target_ref == BOLDREF


def test_space_buffers_refuse_input_plans():
    from fmripost.workflows.runs import init_space_buffers

    with pytest.raises(ValueError, match='func are made from a series the caller provides'):
        init_space_buffers(
            None,
            plan=RunPlan(spaces=(FUNC,), processing_key='func'),
            bold_file='bold.nii.gz',
            metadata={},
            run_inputs=_run_inputs(),
            fmriprep_dirs=[],
            omp_nthreads=1,
        )


# GenerateCiftiScalar


@pytest.fixture
def dense_series(monkeypatch, tmp_path):
    """Replace niworkflows' CIFTI builder with one that stacks the inputs' data."""
    import niworkflows.interfaces.cifti as nw_cifti

    def prepare(grayordinates):
        return (
            ['/tf/L.label.gii', '/tf/R.label.gii'],
            '/tf/dseg.nii.gz',
            {'Density': grayordinates},
        )

    def create(bold_file, volume_label, bold_surfs, surface_labels, tr, metadata):
        volume = np.asanyarray(nb.load(bold_file).dataobj).reshape(-1, nb.load(bold_file).shape[3])
        surfaces = [
            np.column_stack([d.data for d in nb.load(path).darrays]) for path in bold_surfs
        ]
        data = np.vstack([*surfaces, volume]).T
        brain_models = nb.cifti2.BrainModelAxis.from_mask(
            np.ones(data.shape[1], dtype=bool), 'cortex'
        )
        series = nb.cifti2.SeriesAxis(0, tr, data.shape[0])
        out_file = tmp_path / 'node' / 'series.dtseries.nii'
        nb.Cifti2Image(data, header=(series, brain_models)).to_filename(out_file)
        return out_file

    monkeypatch.setattr(nw_cifti, '_prepare_cifti', prepare)
    monkeypatch.setattr(nw_cifti, '_create_cifti_image', create)
    (tmp_path / 'node').mkdir()
    return tmp_path


def _gifti(path, values):
    image = nb.GiftiImage(
        darrays=[nb.gifti.GiftiDataArray(np.asarray(v, dtype='float32')) for v in values],
    )
    image.to_filename(path)
    return str(path)


@pytest.mark.parametrize('n_maps', [1, 3])
def test_generate_cifti_scalar(dense_series, n_maps):
    from fmripost.interfaces.cifti import GenerateCiftiScalar

    shape = (2, 2, 2) if n_maps == 1 else (2, 2, 2, n_maps)
    volume = dense_series / 'map.nii.gz'
    nb.Nifti1Image(
        np.arange(np.prod(shape), dtype='float32').reshape(shape), np.eye(4)
    ).to_filename(volume)
    surfaces = [
        _gifti(dense_series / f'{hemi}.func.gii', [[hemi_index] * 3] * n_maps)
        for hemi_index, hemi in enumerate('LR')
    ]
    names = [f'delay{index}' for index in range(n_maps)]
    result = GenerateCiftiScalar(
        in_file=str(volume),
        surface_maps=surfaces,
        map_names=names,
    ).run(cwd=str(dense_series / 'node'))
    scalar = nb.load(result.outputs.out_file)
    assert result.outputs.out_file.endswith('.dscalar.nii')
    assert list(scalar.header.get_axis(0).name) == names
    assert scalar.shape == (n_maps, 3 + 3 + 8)
    assert scalar.nifti_header.get_intent()[0] == 'ConnDenseScalar'
    assert not (dense_series / 'node' / 'series.dtseries.nii').exists()
    assert '"Density": "91k"' in open(result.outputs.out_metadata).read()

    # Without names, the maps are numbered
    result = GenerateCiftiScalar(in_file=str(volume), surface_maps=surfaces).run(
        cwd=str(dense_series / 'node')
    )
    assert nb.load(result.outputs.out_file).header.get_axis(0).name[0] == 'map000'


def test_generate_cifti_scalar_errors(dense_series):
    from fmripost.interfaces.cifti import GenerateCiftiScalar

    volume = dense_series / 'map.nii.gz'
    nb.Nifti1Image(np.zeros((2, 2, 2, 2), dtype='float32'), np.eye(4)).to_filename(volume)
    surfaces = [_gifti(dense_series / f'{hemi}.func.gii', [[0, 0]]) for hemi in 'LR']
    with pytest.raises(ValueError, match='1 map names were given for 2 maps'):
        GenerateCiftiScalar(in_file=str(volume), surface_maps=surfaces, map_names=['a']).run(
            cwd=str(dense_series / 'node')
        )

    with pytest.raises(ValueError, match='hemi-L surface map has 1 maps, and the volume 2'):
        GenerateCiftiScalar(in_file=str(volume), surface_maps=surfaces).run(
            cwd=str(dense_series / 'node')
        )


def test_map_to_spaces_without_resampling():
    """A map in func, written in func only, isn't resampled; a T1w map in T1w has no chain."""
    workflow = init_map_to_spaces_wf(
        run_plan=RunPlan(spaces=(FUNC,), processing_key='func'),
        run_inputs=_run_inputs(),
        order=1,
        output_dtype='float32',
    )
    assert set(workflow.list_node_names()) == {'inputnode', 'outputnode'}
    assert workflow.__desc__ == ''

    workflow = init_map_to_spaces_wf(
        run_plan=RunPlan(spaces=(T1W,), processing_key='T1w'),
        run_inputs=_run_inputs(),
        order=1,
        output_dtype='float32',
        source='T1w',
    )
    resample = workflow.get_node('resample_T1w_wf.resample').inputs
    assert not isdefined(resample.transforms)


def test_as_shape_gifti(tmp_path, monkeypatch):
    """A map's functional GIFTI files are copied to shape GIFTI files, in [L, R] order."""
    from fmripost.workflows.maps import _as_shape_gifti

    in_files = []
    for hemi in 'LR':
        in_file = tmp_path / f'{hemi}.func.gii'
        in_file.write_text(hemi)
        in_files.append(str(in_file))

    monkeypatch.chdir(tmp_path)
    out_files = _as_shape_gifti(in_files)
    assert [Path(out_file).name for out_file in out_files] == [
        'map_hemi-L.shape.gii',
        'map_hemi-R.shape.gii',
    ]
    assert [Path(out_file).read_text() for out_file in out_files] == ['L', 'R']
    with pytest.raises(ValueError, match='shorter'):
        _as_shape_gifti(in_files[:1])
