# Copyright (c) OpenMMLab. All rights reserved.
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_third_party_stubs(stub_dir: Path) -> None:
    """Write minimal stub packages for third-party dependencies."""
    sitecustomize = stub_dir / 'sitecustomize.py'
    sitecustomize.write_text(
        'import importlib.abc\n'
        'import importlib.util\n'
        'import sys\n'
        'from types import ModuleType\n\n'
        '_STUB_PKGS = {\n'
        '    "mmcv",\n'
        '    "mmengine",\n'
        '    "mmdet",\n'
        '    "mmdet3d",\n'
        '    "nuscenes",\n'
        '    "lyft_dataset_sdk",\n'
        '    "pyquaternion",\n'
        '    "pycocotools",\n'
        '    "skimage",\n'
        '}\n\n'
        'class _StubModule(ModuleType):\n'
        '    def __getattr__(self, name):\n'
        '        if name.startswith("__") and name.endswith("__"):\n'
        '            raise AttributeError(name)\n'
        '        full = f"{self.__name__}.{name}"\n'
        '        mod = _StubModule(full)\n'
        '        mod.__path__ = []\n'
        '        sys.modules[full] = mod\n'
        '        return mod\n\n'
        '    def __call__(self, *args, **kwargs):\n'
        '        return _StubModule(self.__name__)\n\n'
        'class _StubLoader(importlib.abc.Loader):\n'
        '    def create_module(self, spec):\n'
        '        mod = _StubModule(spec.name)\n'
        '        mod.__path__ = []\n'
        '        return mod\n\n'
        '    def exec_module(self, module):\n'
        '        pass\n\n'
        'class _StubFinder(importlib.abc.MetaPathFinder):\n'
        '    def find_spec(self, fullname, path, target=None):\n'
        '        if fullname.split(".", 1)[0] in _STUB_PKGS:\n'
        '            return importlib.util.spec_from_loader(\n'
        '                fullname, _StubLoader(), is_package=True\n'
        '            )\n'
        '        return None\n\n'
        'sys.meta_path.insert(0, _StubFinder())\n',
        encoding='utf-8',
    )


@pytest.mark.parametrize(
    'mode', ['no_repo_root', 'shadow_tools', 'shadow_before_repo_root'])
def test_create_data_runs_without_repo_root_in_pythonpath(tmp_path, mode):
    """Running `python tools/create_data.py` must find `tools.*` imports."""
    stub_dir = tmp_path / 'stubs'
    stub_dir.mkdir()
    _write_third_party_stubs(stub_dir)

    if mode in ('shadow_tools', 'shadow_before_repo_root'):
        # Place an unrelated `tools` package ahead on PYTHONPATH to verify
        # the repository root takes precedence over third-party packages.
        dummy_tools = stub_dir / 'tools'
        dummy_tools.mkdir()
        (dummy_tools / '__init__.py').write_text('', encoding='utf-8')

    inherited_paths = [
        p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)
        if p and Path(p).resolve() not in (REPO_ROOT, REPO_ROOT / 'src')
    ]
    pythonpath_entries = [str(stub_dir), *inherited_paths]
    if mode == 'shadow_before_repo_root':
        pythonpath_entries.append(str(REPO_ROOT))

    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(pythonpath_entries)

    proc = subprocess.run(
        [sys.executable, 'tools/create_data.py', '--help'],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert 'Data converter arg parser' in proc.stdout
