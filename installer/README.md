# Waerhouse Installer

End-user Windows installer for Waerhouse. It follows the standalone Eche installer
(`sevinOG/eche`, `eche_installer_source`): a PySide6 wizard frozen with PyInstaller into
one windowless `Waerhouse-Installer.exe`. The same exe, copied into the install folder as
`Uninstall Waerhouse.exe`, uninstalls when started with `--uninstall`.

## What it does

| Step | Result |
|------|--------|
| Folder | Per user: `%LOCALAPPDATA%\Programs\Waerhouse`. No administrator rights. |
| Files | The app source is packed inside the exe (`waerhouse/`, `mobile_web/`, README, notices). No models or model files are included; users bring their own. |
| Python | If Python 3.11+ is on the PC (`py -3`, `python`), a private `.venv` is created, the same layout RUN.bat uses. Otherwise the official embeddable CPython 3.12 is downloaded from python.org into `python\` and pip is set up with get-pip.py. |
| Packages | `requirements-runtime.txt`: what RUN.bat installs, minus pytest. |
| Public build | Writes `waerhouse_public.json` with `"public_build": true` (default, checkbox on). |
| Shortcuts | Desktop and Start menu `Waerhouse.lnk` start `.venv\Scripts\pythonw.exe "<install>\launch_waerhouse.pyw"`, so no console window opens. Start menu also gets `Uninstall Waerhouse.lnk`. |
| Uninstall | Adds an Apps & features entry under `HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\Waerhouse`. Uninstall removes the program, shortcuts and entry. Your data in `%LOCALAPPDATA%\Waerhouse` is kept unless you tick "Also delete my Waerhouse data". |

## Public build switch

`launch_waerhouse.pyw` reads `waerhouse_public.json` next to it and sets
`WAERHOUSE_PUBLIC_BUILD` for the app process before the app loads:

- file missing, unreadable, or `"public_build": true` -> `WAERHOUSE_PUBLIC_BUILD=1`
- `"public_build": false` -> `WAERHOUSE_PUBLIC_BUILD=0`
- a `WAERHOUSE_PUBLIC_BUILD` already set in the environment is left alone

The stream that adds the public-build switch to the app (release-trim) should read
`WAERHOUSE_PUBLIC_BUILD`. Silent installs can use `--no-public-build`.

## Command line

```
Waerhouse-Installer.exe                                  install with the wizard
Waerhouse-Installer.exe --silent [--install-dir DIR] [--log FILE]
                        [--no-desktop-shortcut] [--no-start-menu-shortcut]
                        [--no-public-build] [--launch]
"Uninstall Waerhouse.exe" --uninstall [--silent] [--remove-user-data]
```

## Build

```powershell
python -m pip install -r installer/requirements-build.txt
python installer/build_installer.py
```

Output: `dist\Waerhouse-Installer.exe`. PyInstaller builds a Windows exe only on Windows.
The GitHub Actions workflow `.github/workflows/installer.yml` builds it on
`windows-latest`, runs a silent install, a hidden start of the installed app and a silent
uninstall, then uploads the exe as the `Waerhouse-Installer` artifact. It never publishes
a release.

The exe is not code-signed, so SmartScreen may say "Windows protected your PC".
Choose **More info**, then **Run anyway**.

## Files

- `run_installer.py`: entry point from a checkout
- `src/main.py`: command line and GUI start
- `src/core/`: payload, Python setup, shortcuts, registry, install, uninstall (standard library only)
- `src/ui/`: wizard pages and theme (Waerhouse colours)
- `launch_waerhouse.pyw`: hidden launcher installed with the app
- `installer.spec`, `build_installer.py`: build
- `../tests/test_installer.py`: tests
