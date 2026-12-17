"""Tests for fmripost.utils.fmriprep_records."""

import json
from types import SimpleNamespace

import nibabel as nb
import numpy as np
import pytest

from fmripost.utils import fmriprep_records as records


def _write_toml(path, groups, execution=None, **workflow):
    import toml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        toml.dumps(
            {
                'execution': {'processing_groups': groups, **(execution or {})},
                'workflow': workflow,
            },
        ),
    )


def test_find_fmriprep_configs(tmp_path):
    fmriprep = tmp_path / 'fmriprep'
    _write_toml(fmriprep / 'sub-01/log/aaa/fmriprep.toml', ['sub-01'], slice_time_ref=0.5)
    _write_toml(
        fmriprep / 'sub-01/ses-multi+ab12/log/bbb/fmriprep.toml',
        ['sub-01_ses-pre,post,long'],
        slice_time_ref=0.0,
    )
    _write_toml(fmriprep / 'sub-01/ses-post/log/ccc/fmriprep.toml', ['sub-01_ses-post'])
    _write_toml(fmriprep / 'sub-02/log/ddd/fmriprep.toml', ['sub-01', 'sub-02'])
    # Not a run configuration
    (fmriprep / 'sub-01/log/aaa/other.toml').write_text('')

    other = tmp_path / 'other'
    _write_toml(other / 'sub-01/ses-pre/log/eee/fmriprep.toml', ['sub-01_ses-pre'])

    configs = records.find_fmriprep_configs(
        [fmriprep, other],
        {'subject': '01', 'session': 'pre', 'task': 'rest'},
    )
    assert sorted(configs) == sorted(
        [
            str(fmriprep / 'sub-01/log/aaa/fmriprep.toml'),
            str(fmriprep / 'sub-01/ses-multi+ab12/log/bbb/fmriprep.toml'),
            str(other / 'sub-01/ses-pre/log/eee/fmriprep.toml'),
        ]
    )
    assert configs[str(fmriprep / 'sub-01/ses-multi+ab12/log/bbb/fmriprep.toml')] == {
        'execution': {'processing_groups': ['sub-01_ses-pre,post,long']},
        'workflow': {'slice_time_ref': 0.0},
    }

    assert records.find_fmriprep_configs([fmriprep], {'subject': '03'}) == {}


def test_find_fmriprep_configs_by_run(tmp_path):
    """Separate fMRIPrep invocations per task only describe their own runs."""
    fmriprep = tmp_path / 'fmriprep'
    _write_toml(
        fmriprep / 'sub-01/log/aaa/fmriprep.toml',
        ['sub-01'],
        execution={'task_id': 'rest'},
        ignore=['slicetiming'],
    )
    _write_toml(
        fmriprep / 'sub-01/log/bbb/fmriprep.toml',
        ['sub-01'],
        execution={'bids_filters': {'bold': {'task': 'nback', 'run': [1, 2]}}},
        ignore=[],
    )

    rest = records.find_fmriprep_configs([fmriprep], {'subject': '01', 'task': 'rest'})
    assert list(rest) == [str(fmriprep / 'sub-01/log/aaa/fmriprep.toml')]

    nback = records.find_fmriprep_configs([fmriprep], {'subject': '01', 'task': 'nback', 'run': 2})
    assert list(nback) == [str(fmriprep / 'sub-01/log/bbb/fmriprep.toml')]

    other = records.find_fmriprep_configs([fmriprep], {'subject': '01', 'task': 'nback', 'run': 3})
    assert other == {}


@pytest.mark.parametrize(
    ('section', 'key'),
    [('workflow', 'anat_only'), ('execution', 'boilerplate_only')],
)
def test_find_fmriprep_configs_skips_runs_without_bold(tmp_path, section, key):
    """An --anat-only (or --boilerplate-only) run did not process the BOLD series."""
    import toml

    from fmripost.utils.planning import resolve_dummy_scans

    fmriprep = tmp_path / 'fmriprep'
    _write_toml(
        fmriprep / 'sub-01/log/20260101-000000_aaa/fmriprep.toml',
        ['sub-01'],
        anat_only=False,
        dummy_scans=3,
    )
    # fMRIPrep's default dummy_scans (None) is not written to its configuration
    skipped = {'execution': {'processing_groups': ['sub-01']}, 'workflow': {'anat_only': False}}
    skipped[section][key] = True
    path = fmriprep / 'sub-01/log/20251201-000000_bbb/fmriprep.toml'
    path.parent.mkdir(parents=True)
    path.write_text(toml.dumps(skipped))

    configs = records.find_fmriprep_configs([fmriprep], {'subject': '01', 'task': 'rest'})
    assert list(configs) == [str(fmriprep / 'sub-01/log/20260101-000000_aaa/fmriprep.toml')]
    assert resolve_dummy_scans(fmriprep_configs=configs).count == 3


def test_find_fmriprep_configs_prefers_newest_rerun(tmp_path):
    """A re-run with different settings overwrote the outputs; its record wins."""
    from fmripost.utils.planning import resolve_dummy_scans

    fmriprep = tmp_path / 'fmriprep'
    newest = fmriprep / 'sub-01/log/20260101-000000_bbb/fmriprep.toml'
    older = fmriprep / 'sub-01/log/20250101-000000_aaa/fmriprep.toml'
    _write_toml(older, ['sub-01'], dummy_scans=2)
    _write_toml(newest, ['sub-01'], dummy_scans=3)

    with pytest.warns(UserWarning, match='20250101-000000_aaa'):
        configs = records.find_fmriprep_configs([fmriprep], {'subject': '01', 'task': 'rest'})

    assert list(configs) == [str(newest)]
    assert resolve_dummy_scans(fmriprep_configs=configs).count == 3


def test_find_fmriprep_configs_rerun_same_settings(tmp_path, recwarn):
    """Re-runs with the same settings need no warning."""
    fmriprep = tmp_path / 'fmriprep'
    newest = fmriprep / 'sub-01/log/20260101-000000_bbb/fmriprep.toml'
    older = fmriprep / 'sub-01/log/20250101-000000_aaa/fmriprep.toml'
    _write_toml(older, ['sub-01'], dummy_scans=3)
    _write_toml(newest, ['sub-01'], dummy_scans=3)

    configs = records.find_fmriprep_configs([fmriprep], {'subject': '01', 'task': 'rest'})
    assert list(configs) == [str(newest)]
    assert not [warning for warning in recwarn if 'more than once' in str(warning.message)]


def test_load_sidecars(tmp_path):
    sidecar = tmp_path / 'bold.json'
    sidecar.write_text(json.dumps({'SliceTimingCorrected': True, 'StartTime': 0.75}))
    assert records.load_sidecars([sidecar]) == {
        str(sidecar): {'SliceTimingCorrected': True, 'StartTime': 0.75},
    }
    assert records.load_sidecars([]) == {}


def test_read_confounds_columns(tmp_path):
    confounds = tmp_path / 'confounds.tsv'
    confounds.write_text('trans_x\tnon_steady_state_outlier00\r\n0.1\t1\n')
    assert records.read_confounds_columns(confounds) == ['trans_x', 'non_steady_state_outlier00']
    assert records.read_confounds_columns(None) is None


def test_detect_dummy_scans(tmp_path):
    from niworkflows.interfaces.bold import NonsteadyStatesDetector

    rng = np.random.default_rng(0)
    data = 100 + rng.standard_normal((8, 8, 8, 40))
    data[..., :3] += [[[[60, 40, 20]]]]
    bold = tmp_path / 'bold.nii.gz'
    nb.Nifti1Image(data.astype('f4'), np.eye(4)).to_filename(bold)

    detected = records.detect_dummy_scans(bold)
    assert detected == NonsteadyStatesDetector(in_file=str(bold)).run().outputs.n_dummy
    assert detected > 0


def test_detect_dummy_scans_is_cached_per_file(tmp_path, monkeypatch):
    """Detection reads the whole series once per file, and never mixes files up."""
    from niworkflows.interfaces import bold as nw_bold

    calls = []

    class _Detector:
        def __init__(self, in_file):
            self.in_file = in_file

        def run(self):
            calls.append(self.in_file)
            n_dummy = 1 if self.in_file.endswith('a.nii.gz') else 3
            return SimpleNamespace(outputs=SimpleNamespace(n_dummy=n_dummy))

    monkeypatch.setattr(nw_bold, 'NonsteadyStatesDetector', _Detector)
    records._detect_dummy_scans.cache_clear()
    monkeypatch.chdir(tmp_path)
    try:
        assert records.detect_dummy_scans('a.nii.gz') == 1
        assert records.detect_dummy_scans(tmp_path / 'a.nii.gz') == 1
        assert records.detect_dummy_scans('b.nii.gz') == 3
        assert calls == [str(tmp_path / 'a.nii.gz'), str(tmp_path / 'b.nii.gz')]
    finally:
        records._detect_dummy_scans.cache_clear()


def test_find_fmriprep_configs_skips_unreadable(tmp_path):
    """A configuration without content (e.g., a DataLad annex link) is skipped."""
    fmriprep = tmp_path / 'fmriprep'
    _write_toml(fmriprep / 'sub-01/log/aaa/fmriprep.toml', ['sub-01'])
    missing = fmriprep / 'sub-01/log/bbb/fmriprep.toml'
    missing.parent.mkdir(parents=True)
    missing.symlink_to(tmp_path / 'annex' / 'missing')

    configs = records.find_fmriprep_configs([fmriprep], {'subject': '01', 'task': 'rest'})
    assert list(configs) == [str(fmriprep / 'sub-01/log/aaa/fmriprep.toml')]
