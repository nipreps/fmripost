"""Tests for fmripost.workflows.surfaces (workflow construction)."""

import nibabel as nb
import numpy as np
import pytest
from nipype.interfaces.base import isdefined

from fmripost.utils.collect import RunInputs
from fmripost.utils.planning import RunPlan, SpacePlan
from fmripost.workflows.runs import init_space_buffers, space_sources
from fmripost.workflows.surfaces import (
    check_cifti_grid,
    init_bold_cifti_wf,
    init_bold_surface_wf,
)


def _pair(name):
    return {'L': f'/s/hemi-L_{name}', 'R': f'/s/hemi-R_{name}'}


SURFACES = {
    'white': _pair('white.surf.gii'),
    'pial': _pair('pial.surf.gii'),
    'midthickness': _pair('midthickness.surf.gii'),
    'cortex_mask': _pair('desc-cortex_mask.label.gii'),
    'spheres': {'fsLR:desc-msmsulc': _pair('space-fsLR_desc-msmsulc_sphere.surf.gii')},
}
TEMPLATE_SPHERE = _pair('tpl-fsLR_den-32k_sphere.surf.gii')
CIFTI_FILES = {'dparc': _pair('dparc.label.gii'), 'dseg': '/tf/dseg.nii.gz'}


@pytest.fixture
def bold_file(tmp_path):
    path = tmp_path / 'bold.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4, 5), dtype='float32'), np.eye(4)).to_filename(path)
    return str(path)


def _run_inputs(bold_file):
    return RunInputs(bold_file=bold_file, entities={'subject': '01'}, surfaces=SURFACES)


def _fsnative(**kwargs):
    return SpacePlan('fsnative', {}, 'generate', 'surface', depends_on=('anat',), **kwargs)


def _fslr(**kwargs):
    values = {
        'depends_on': ('anat',),
        'template_files': {'sphere': TEMPLATE_SPHERE},
        'subject_sphere': 'fsLR:desc-msmsulc',
    }
    values.update(kwargs)
    return SpacePlan('fsLR', {'den': '32k'}, 'generate', 'surface', **values)


def _cifti():
    return SpacePlan(
        'fsLR',
        {'den': '91k'},
        'generate',
        'cifti',
        depends_on=('fsLR:den-32k', 'MNI152NLin6Asym:res-2'),
        template_files=CIFTI_FILES,
    )


def _node(workflow, path):
    return workflow.get_node(path)


def test_fsnative_wf(bold_file):
    """fsnative is sampled and dilated, with the good-voxels mask when there is one."""
    workflow = init_bold_surface_wf(
        plan=_fsnative(goodvoxels_mask='/f/goodvoxels.nii.gz'),
        run_inputs=_run_inputs(bold_file),
    )
    assert workflow.name == 'bold_surf_fsnative_wf'
    inputs = _node(workflow, 'wb_vol_surf_wf.inputnode').inputs
    assert inputs.white == ['/s/hemi-L_white.surf.gii', '/s/hemi-R_white.surf.gii']
    assert inputs.volume_roi == '/f/goodvoxels.nii.gz'
    assert 'interpolated twice' in workflow.__desc__
    assert 'good-voxels mask, were excluded' in workflow.__desc__
    assert 'FreeSurfer' in workflow.__desc__

    without = init_bold_surface_wf(plan=_fsnative(), run_inputs=_run_inputs(bold_file))
    assert not isdefined(_node(without, 'wb_vol_surf_wf.inputnode').inputs.volume_roi)
    assert 'No good-voxels mask' in without.__desc__


def test_template_surface_wf(bold_file):
    """A template is resampled with the planned sphere pair and midthickness."""
    resampled = _pair('space-fsLR_den-32k_midthickness.surf.gii')
    workflow = init_bold_surface_wf(
        plan=_fslr(resampled_midthickness=resampled),
        run_inputs=_run_inputs(bold_file),
    )
    surf_surf = 'wb_surf_surf_fsLR_den_32k_wf'
    inputs = _node(workflow, f'{surf_surf}.inputnode').inputs
    assert inputs.current_sphere == list(SURFACES['spheres']['fsLR:desc-msmsulc'].values())
    assert inputs.midthickness_resampled == list(resampled.values())
    select = _node(workflow, f'{surf_surf}.select_surfaces').inputs
    assert select.template_sphere == list(TEMPLATE_SPHERE.values())
    resample = _node(workflow, f'{surf_surf}.resample_to_template').inputs
    assert resample.out_file == 'bold.func.gii'
    assert _node(workflow, f'{surf_surf}.hemisource_{surf_surf}') is not None
    assert 'interpolated three times' in workflow.__desc__
    assert 'fsLR:desc-msmsulc registration sphere' in workflow.__desc__
    assert 'resample_midthickness_fsLR_den_32k_wf' not in workflow.list_node_names()


def test_template_surface_wf_resamples_midthickness(bold_file):
    """Without fMRIPrep's resampled midthickness, it is made with the same spheres."""
    workflow = init_bold_surface_wf(plan=_fslr(), run_inputs=_run_inputs(bold_file))
    midthickness_wf = 'resample_midthickness_fsLR_den_32k_wf'
    inputs = _node(workflow, f'{midthickness_wf}.inputnode').inputs
    assert inputs.current_sphere == list(SURFACES['spheres']['fsLR:desc-msmsulc'].values())
    assert inputs.template_sphere == list(TEMPLATE_SPHERE.values())
    assert _node(workflow, f'{midthickness_wf}.resampler').inputs.method == 'BARYCENTRIC'


def test_surface_wf_rejects_other_plans(bold_file):
    collected = SpacePlan('fsnative', {}, 'collect', 'surface')
    with pytest.raises(ValueError, match='not a generated surface'):
        init_bold_surface_wf(plan=collected, run_inputs=_run_inputs(bold_file))

    with pytest.raises(ValueError, match='not a generated CIFTI'):
        init_bold_cifti_wf(
            plan=_fslr(),
            surface_plan=_fslr(),
            run_inputs=_run_inputs(bold_file),
            repetition_time=2.0,
        )


def test_cifti_wf(bold_file):
    """A CIFTI file samples fsLR itself, with the cortex mask and the HCP ROIs."""
    workflow = init_bold_cifti_wf(
        plan=_cifti(),
        surface_plan=_fslr(goodvoxels_mask='/f/goodvoxels.nii.gz'),
        run_inputs=_run_inputs(bold_file),
        repetition_time=2.0,
    )
    inputs = _node(workflow, 'bold_fsLR_resampling_wf.inputnode').inputs
    assert inputs.cortex_mask == list(SURFACES['cortex_mask'].values())
    assert inputs.sphere_reg_fsLR == list(SURFACES['spheres']['fsLR:desc-msmsulc'].values())
    assert inputs.volume_roi == '/f/goodvoxels.nii.gz'
    select = _node(workflow, 'bold_fsLR_resampling_wf.select_surfaces').inputs
    assert [roi.rsplit('/', 1)[-1] for roi in select.template_roi] == [
        'L.atlasroi.32k_fs_LR.shape.gii',
        'R.atlasroi.32k_fs_LR.shape.gii',
    ]
    assert _node(workflow, 'bold_grayords_wf.check_grid').inputs.atlas == '/tf/dseg.nii.gz'
    gen_cifti = _node(workflow, 'bold_grayords_wf.gen_cifti').inputs
    assert (gen_cifti.TR, gen_cifti.grayordinates) == (2.0, '91k')
    assert 'resample_midthickness_fsLR_wf' in {
        name.split('.')[0] for name in workflow.list_node_names()
    }
    assert 'cortex mask' in workflow.__desc__


def test_cifti_wf_from_collected_surfaces(bold_file):
    collected = SpacePlan('fsLR', {'den': '32k'}, 'collect', 'surface')
    workflow = init_bold_cifti_wf(
        plan=_cifti(),
        surface_plan=collected,
        run_inputs=_run_inputs(bold_file),
        repetition_time=2.0,
    )
    assert not any(name.startswith('bold_fsLR') for name in workflow.list_node_names())
    assert "*fMRIPrep*'s fsLR surface series" in workflow.__desc__


def test_space_buffers_connect_surfaces(bold_file):
    """Surfaces and CIFTI files are made from their sources' buffers."""
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    anat = SpacePlan('anat', {}, 'collect', 'anat', bold='anat.nii.gz', mask='m.nii.gz')
    mni6 = SpacePlan(
        'MNI152NLin6Asym',
        {'res': '2'},
        'collect',
        'template',
        bold='mni.nii.gz',
        mask='m.nii.gz',
    )
    internal = _fslr(internal=True)
    plan = RunPlan(
        spaces=(anat, mni6, _fsnative(), internal, _cifti()),
        processing_key='MNI152NLin6Asym:res-2',
    )
    workflow = Workflow(name='wf')
    workflow.__desc__ = ''
    buffers, generation = init_space_buffers(
        workflow,
        plan=plan,
        bold_file=bold_file,
        metadata={'RepetitionTime': 2.0},
        run_inputs=_run_inputs(bold_file),
        fmriprep_dirs=[],
        omp_nthreads=1,
    )
    assert generation is None
    assert set(buffers['fsnative'].inputs.copyable_trait_names()) == {'bold_gifti'}
    assert {'bold_cifti', 'cifti_metadata'} <= set(
        buffers['fsLR:den-91k'].inputs.copyable_trait_names()
    )
    names = {name.split('.')[0] for name in workflow.list_node_names()}
    assert {'bold_surf_fsnative_wf', 'bold_cifti_91k_wf'} <= names
    # The internal fsLR surface is not built: the CIFTI file samples fsLR itself
    assert 'bold_surf_fsLR_den_32k_wf' not in names
    edges = {(src.name, dst.name) for src, dst in workflow._graph.edges()}
    assert ('buffer_anat', 'bold_surf_fsnative_wf') in edges
    assert ('buffer_anat', 'bold_cifti_91k_wf') in edges
    assert ('buffer_MNI152NLin6Asym_res_2', 'bold_cifti_91k_wf') in edges


def test_space_buffers_cifti_from_collected_surface(bold_file):
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    mni6 = SpacePlan(
        'MNI152NLin6Asym',
        {'res': '2'},
        'collect',
        'template',
        bold='mni.nii.gz',
        mask='m.nii.gz',
    )
    surface = SpacePlan('fsLR', {'den': '32k'}, 'collect', 'surface', bold=_pair('bold.func.gii'))
    plan = RunPlan(spaces=(mni6, surface, _cifti()), processing_key='MNI152NLin6Asym:res-2')
    workflow = Workflow(name='wf')
    workflow.__desc__ = ''
    init_space_buffers(
        workflow,
        plan=plan,
        bold_file=bold_file,
        metadata={'RepetitionTime': 2.0},
        run_inputs=_run_inputs(bold_file),
        fmriprep_dirs=[],
        omp_nthreads=1,
    )
    edges = {(src.name, dst.name) for src, dst in workflow._graph.edges()}
    assert ('buffer_fsLR_den_32k', 'bold_cifti_91k_wf') in edges


def test_surface_sources(bold_file):
    anat = SpacePlan('anat', {}, 'collect', 'anat', bold='anat.nii.gz', mask='m.nii.gz')
    mni6 = SpacePlan(
        'MNI152NLin6Asym',
        {'res': '2'},
        'collect',
        'template',
        bold='mni.nii.gz',
        mask='m.nii.gz',
    )
    fslr = _fslr(internal=True, goodvoxels_mask='/f/goodvoxels.nii.gz')
    plan = RunPlan(spaces=(anat, mni6, fslr, _cifti()), processing_key='anat')
    sources = space_sources(
        _cifti(),
        bold_file=bold_file,
        run_inputs=_run_inputs(bold_file),
        run_plan=plan,
    )
    # The fsLR surface's sources (from anat), then the MNI152NLin6Asym series'
    assert sources[:2] == ['anat.nii.gz', 'm.nii.gz']
    for expected in (
        'mni.nii.gz',
        '/s/hemi-L_white.surf.gii',
        '/s/hemi-R_space-fsLR_desc-msmsulc_sphere.surf.gii',
        '/s/hemi-L_tpl-fsLR_den-32k_sphere.surf.gii',
        '/s/hemi-R_desc-cortex_mask.label.gii',
        '/f/goodvoxels.nii.gz',
        '/tf/dseg.nii.gz',
    ):
        assert expected in sources

    assert len(sources) == len(set(sources))

    fsnative = space_sources(_fsnative(), bold_file=bold_file, run_inputs=_run_inputs(bold_file))
    assert '/s/hemi-L_pial.surf.gii' in fsnative
    assert not any('sphere' in source for source in fsnative)


def test_check_cifti_grid(tmp_path):
    atlas = tmp_path / 'atlas.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4), dtype='int16'), np.eye(4)).to_filename(atlas)
    bold = tmp_path / 'bold.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4, 3), dtype='float32'), np.eye(4)).to_filename(bold)
    assert check_cifti_grid(str(bold), str(atlas)) == str(bold)

    shifted = tmp_path / 'shifted.nii.gz'
    affine = np.eye(4)
    affine[0, 3] = 1.0
    nb.Nifti1Image(np.zeros((4, 4, 4, 3), dtype='float32'), affine).to_filename(shifted)
    with pytest.raises(ValueError, match='is not on the grid of the CIFTI atlas'):
        check_cifti_grid(str(shifted), str(atlas))

    resized = tmp_path / 'resized.nii.gz'
    nb.Nifti1Image(np.zeros((5, 4, 4, 3), dtype='float32'), np.eye(4)).to_filename(resized)
    with pytest.raises(ValueError, match=r'shape \(5, 4, 4\)'):
        check_cifti_grid(str(resized), str(atlas))


def test_cifti_wf_with_resampled_midthickness(bold_file):
    """A collected fsLR midthickness is used, and none is made."""
    resampled = _pair('space-fsLR_den-32k_midthickness.surf.gii')
    workflow = init_bold_cifti_wf(
        plan=_cifti(),
        surface_plan=_fslr(resampled_midthickness=resampled),
        run_inputs=_run_inputs(bold_file),
        repetition_time=2.0,
    )
    inputs = _node(workflow, 'bold_fsLR_resampling_wf.inputnode').inputs
    assert inputs.midthickness_fsLR == list(resampled.values())
    assert not isdefined(inputs.volume_roi)
    names = {name.split('.')[0] for name in workflow.list_node_names()}
    assert 'resample_midthickness_fsLR_wf' not in names


def test_wb_vol_surf_wf_names():
    """The series on the native surfaces has a name whose extension is ``.func.gii``."""
    from fmripost.workflows.surfaces import init_wb_vol_surf_wf

    workflow = init_wb_vol_surf_wf(omp_nthreads=1, mem_gb=1.0)
    for name in ('volume_to_surface', 'metric_dilate'):
        assert workflow.get_node(name).inputs.out_file == 'bold.func.gii'


def test_wb_vol_surf_wf_without_dilation():
    from fmripost.workflows.surfaces import init_wb_vol_surf_wf

    workflow = init_wb_vol_surf_wf(omp_nthreads=1, mem_gb=1.0, dilate=False)
    assert 'metric_dilate' not in workflow.list_node_names()
    edges = {(src.name, dst.name) for src, dst in workflow._graph.edges()}
    assert ('volume_to_surface', 'outputnode') in edges


def test_cifti_sources_from_collected_surfaces(bold_file):
    """A CIFTI file made from fMRIPrep's fsLR series needs none of the surfaces."""
    mni6 = SpacePlan(
        'MNI152NLin6Asym',
        {'res': '2'},
        'collect',
        'template',
        bold='mni.nii.gz',
        mask='m.nii.gz',
    )
    bold = _pair('bold.func.gii')
    surface = SpacePlan('fsLR', {'den': '32k'}, 'collect', 'surface', bold=bold)
    plan = RunPlan(spaces=(mni6, surface, _cifti()), processing_key='MNI152NLin6Asym:res-2')
    sources = space_sources(
        _cifti(),
        bold_file=bold_file,
        run_inputs=_run_inputs(bold_file),
        run_plan=plan,
    )
    assert sources == [
        *bold.values(),
        'mni.nii.gz',
        'm.nii.gz',
        *CIFTI_FILES['dparc'].values(),
        CIFTI_FILES['dseg'],
    ]
