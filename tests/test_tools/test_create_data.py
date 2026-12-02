# Copyright (c) OpenMMLab. All rights reserved.
import runpy
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _install_third_party_stubs(monkeypatch, recorded_versions):
    """Install minimal third-party module stubs for running create_data.py."""
    stub_pkgs = (
        'mmcv',
        'mmengine',
        'mmdet',
        'mmdet3d',
        'nuscenes',
        'lyft_dataset_sdk',
        'pyquaternion',
        'pycocotools',
        'skimage',
    )

    class _StubModule(ModuleType):

        def __getattr__(self, name):
            if name.startswith('__') and name.endswith('__'):
                raise AttributeError(name)
            full = f'{self.__name__}.{name}'
            mod = _StubModule(full)
            mod.__path__ = []
            monkeypatch.setitem(sys.modules, full, mod)
            return mod

        def __call__(self, *args, **kwargs):
            return _StubModule(self.__name__)

    for pkg in stub_pkgs:
        mod = _StubModule(pkg)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, pkg, mod)

    for mod_name in (
            'mmengine',
            'mmengine.registry',
            'mmcv.ops',
            'mmdet.evaluation',
            'mmdet3d.datasets.convert_utils',
            'mmdet3d.datasets.utils',
            'mmdet3d.registry',
            'mmdet3d.structures',
            'mmdet3d.structures.ops',
            'lyft_dataset_sdk.lyftdataset',
            'nuscenes.nuscenes',
            'nuscenes.utils.geometry_utils',
            'pycocotools.coco',
            'pycocotools.mask',
    ):
        mod = _StubModule(mod_name)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, mod_name, mod)

    # Let real tools.dataset_converters modules load, then patch their entry
    # points so no dataset files on disk are required.
    import tools.dataset_converters.create_gt_database as gt_db_mod
    import tools.dataset_converters.nuscenes_converter as nus_conv
    import tools.dataset_converters.update_infos_to_v2 as upd_mod

    monkeypatch.setattr(
        nus_conv,
        'create_nuscenes_infos',
        lambda root_path, info_prefix, version='v1.0-trainval',
        max_sweeps=10: recorded_versions.append(version),
    )
    monkeypatch.setattr(upd_mod, 'update_pkl_infos', lambda *a, **kw: None)
    monkeypatch.setattr(
        gt_db_mod, 'create_groundtruth_database', lambda *a, **kw: None)


@pytest.mark.parametrize(
    'version,expected_versions',
    [
        ('v1.0', ['v1.0-trainval', 'v1.0-test']),
        ('v1.0-trainval', ['v1.0-trainval']),
        ('v1.0-test', ['v1.0-test']),
        ('v1.0-mini', ['v1.0-mini']),
    ],
)
def test_nuscenes_version_resolution(monkeypatch, tmp_path, version,
                                     expected_versions):
    """Explicit split versions must not get -trainval/-test appended again."""
    recorded_versions = []
    _install_third_party_stubs(monkeypatch, recorded_versions)
    monkeypatch.setattr(sys, 'argv', [
        'tools/create_data.py',
        'nuscenes',
        '--root-path',
        str(tmp_path),
        '--out-dir',
        str(tmp_path),
        '--extra-tag',
        'nuscenes',
        '--version',
        version,
    ])
    runpy.run_path(
        str(REPO_ROOT / 'tools' / 'create_data.py'), run_name='__main__')
    assert recorded_versions == expected_versions


def test_nuscenes_mini_dir_with_default_version_raises_helpful_error(
        monkeypatch, tmp_path):
    """Default v1.0 with only v1.0-mini on disk should suggest --version."""
    recorded_versions = []
    _install_third_party_stubs(monkeypatch, recorded_versions)
    (tmp_path / 'v1.0-mini').mkdir()
    monkeypatch.setattr(sys, 'argv', [
        'tools/create_data.py',
        'nuscenes',
        '--root-path',
        str(tmp_path),
        '--out-dir',
        str(tmp_path),
    ])
    with pytest.raises(FileNotFoundError, match='--version v1.0-mini'):
        runpy.run_path(
            str(REPO_ROOT / 'tools' / 'create_data.py'), run_name='__main__')
    assert recorded_versions == []


def test_nuscenes_invalid_version_raises_value_error(monkeypatch, tmp_path):
    """Unsupported nuScenes version should raise a clear ValueError."""
    recorded_versions = []
    _install_third_party_stubs(monkeypatch, recorded_versions)
    monkeypatch.setattr(sys, 'argv', [
        'tools/create_data.py',
        'nuscenes',
        '--root-path',
        str(tmp_path),
        '--out-dir',
        str(tmp_path),
        '--version',
        'v2.0',
    ])
    with pytest.raises(ValueError, match='Unsupported nuScenes version'):
        runpy.run_path(
            str(REPO_ROOT / 'tools' / 'create_data.py'), run_name='__main__')
