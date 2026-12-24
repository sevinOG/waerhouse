# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Waerhouse installer: one windowless exe with the app payload inside.

The same exe, copied into the install folder as "Uninstall Waerhouse.exe", uninstalls
when started with --uninstall.
"""

from pathlib import Path

HERE = Path(SPECPATH).resolve()
ROOT = HERE.parent

datas = [(str(HERE / 'build' / 'waerhouse_payload.zip'), '.'),
         (str(HERE / 'launch_waerhouse.pyw'), '.')]
if (HERE / 'assets').is_dir():
    datas.append((str(HERE / 'assets'), 'assets'))
for notices in ('LICENSE', 'LICENSE.md', 'THIRD_PARTY_NOTICES.md'):
    if (ROOT / notices).is_file():
        datas.append((str(ROOT / notices), '.'))

icon = HERE / 'assets' / 'waerhouse.ico'

a = Analysis(
    ['run_installer.py'],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=['PySide6.QtCore', 'PySide6.QtGui', 'PySide6.QtWidgets'],
    hookspath=[],
    runtime_hooks=[],
    excludes=['PyQt6', 'PyQt5', 'PySide2', 'torch', 'numpy', 'pytest', 'tkinter'],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='Waerhouse-Installer',
    debug=False,
    strip=False,
    upx=False,  # UPX triggers antivirus false positives
    console=False,
    icon=str(icon) if icon.is_file() else None,
)
