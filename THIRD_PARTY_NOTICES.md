# Third-party notices

Waerhouse's own source code is released under the MIT License (see `LICENSE`).
It uses the third-party software listed below. Their licenses are separate from
Waerhouse's and are not changed by it.

Nothing below is bundled in this repository unless it says so. The Python
packages are installed from PyPI by `pip install -r requirements.txt`.

## Runtime dependencies (`requirements.txt`, `pyproject.toml`)

| Package | Version | License | MIT-compatible |
| --- | --- | --- | --- |
| PySide6-Essentials (Qt for Python) | 6.12.1 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | Yes, under the LGPL-3.0 option (see below) |
| PySide6-Addons (QtMultimedia, in-chat video playback) | 6.12.1 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | Yes, under the LGPL-3.0 option (see below) |
| shiboken6 (pulled in by PySide6) | 6.12.1 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | Yes, under the LGPL-3.0 option |
| requests | 2.34.2 | Apache-2.0 | Yes |
| keyring | 25.7.0 | MIT | Yes |
| Pillow | 13.0.0 | MIT-CMU (HPND) | Yes |
| imageio-ffmpeg | 0.8.1 | BSD-2-Clause (the package); the ffmpeg program it carries is GPL-3.0-or-later | Package yes; bundled ffmpeg see below |
| numpy | >=1.26 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | Yes |
| aiohttp (phone server) | 3.13.2 | Apache-2.0 AND MIT | Yes |
| segno (pairing QR codes) | 1.6.6 | BSD-3-Clause | Yes |

Development and test only: pytest (MIT), pytest-qt (MIT).

### Packages these pull in

| Package | License | Pulled in by |
| --- | --- | --- |
| urllib3 | MIT | requests |
| certifi | MPL-2.0 | requests |
| charset-normalizer | MIT | requests |
| idna | BSD-3-Clause | requests, aiohttp, yarl |
| jaraco.classes, jaraco.context, jaraco.functools, more-itertools, jeepney | MIT | keyring |
| SecretStorage | BSD-3-Clause | keyring (Linux) |
| pywin32-ctypes | BSD-3-Clause | keyring (Windows) |
| cryptography | Apache-2.0 OR BSD-3-Clause | SecretStorage |
| cffi | MIT-0 | cryptography |
| pycparser | BSD-3-Clause | cffi |
| aiohappyeyeballs | PSF-2.0 | aiohttp |
| aiosignal, frozenlist, multidict, propcache, yarl | Apache-2.0 | aiohttp |
| attrs | MIT | aiohttp |

certifi is MPL-2.0, a file-level copyleft license. It is compatible with MIT as
long as certifi itself stays under MPL-2.0 and its source stays available, which
installing it unmodified from PyPI does.

## Qt for Python (PySide6) and Qt

- Used for: the Waerhouse window, tray icon and in-chat video playback.
- PySide6 is licensed under the **GNU Lesser General Public License v3.0**
  (LGPL-3.0) or a commercial Qt license. Qt itself is available under
  LGPL-3.0 / GPL-3.0 or a commercial license. Waerhouse uses the LGPL option.
- Project: https://doc.qt.io/qtforpython-6/
  License text: https://www.gnu.org/licenses/lgpl-3.0.html
  Qt licensing: https://www.qt.io/licensing/

### What the LGPL asks of you

- **Running from source** (`RUN.bat`, `pip install -r requirements.txt`):
  PySide6 is installed from PyPI as a separate package. Nothing more is needed.
- **Redistributing a built executable** that contains PySide6 and Qt libraries:
  under the LGPL you must keep this notice and the LGPL-3.0 text with the
  download, not stop users from replacing those libraries with their own
  modified builds (keep them as separate files, not inside one locked
  executable), and point to where the PySide6 / Qt source can be obtained.
- This is a summary, not legal advice. Read the LGPL-3.0 before you
  redistribute binaries.

## ffmpeg (through imageio-ffmpeg)

Waerhouse calls ffmpeg as a separate program to read and write video and audio
frames. It does not link ffmpeg into its own code. The imageio-ffmpeg wheel
ships an ffmpeg build configured with `--enable-gpl` (it includes GPL parts such
as x264 and x265), so that ffmpeg program is GPL-3.0-or-later. Because it runs as
a separate process, Waerhouse's own MIT license is not affected, but anyone who
redistributes the ffmpeg binary must pass on its GPL license and offer its
source. If a build without GPL parts is preferred, point Waerhouse at an LGPL
ffmpeg on PATH; it uses a system ffmpeg when imageio-ffmpeg is missing.

## Optional: local media generation and the Lab

These are not required to run Waerhouse. They are installed only when the user
chooses to install local media support (`INSTALL_LOCAL_MEDIA.bat`) or Lab
dependencies, and they are never bundled.

| Package | License |
| --- | --- |
| torch | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib |
| diffusers, transformers, accelerate, safetensors, sentencepiece, ftfy, huggingface_hub, peft, datasets | Apache-2.0 |
| einops, PyYAML, onnxruntime | MIT |
| protobuf | BSD-3-Clause |
| mergekit (Lab model merge) | LGPL-3.0-only |

Model weights are not part of this repository. Some optional models that you may
bring and use with Waerhouse carry non-commercial or research-only terms, for
example the InsightFace face models used by lip sync (non-commercial research).
Check each model's licence before using it commercially.

## Vendored code (bundled in this repository)

| Code | Location | License |
| --- | --- | --- |
| MMAudio | `waerhouse/localgen/v2a/` | MIT, Copyright (c) 2024 Sony Research Inc. (`LICENSE-MMAudio.txt`) |
| BigVGAN v2 | `waerhouse/localgen/v2a/ext/bigvgan_v2/` | MIT, Copyright (c) 2024 NVIDIA CORPORATION, with included MIT, Apache-2.0 and BSD-3-Clause notices (`incl_licenses/`) |
| Synchformer | `waerhouse/localgen/v2a/ext/synchformer/` | MIT, Copyright (c) 2024 Vladimir Iashin |
| Magnitude-preserving layers for the MMAudio autoencoder | `waerhouse/localgen/v2a/ext/autoencoder/mp_layers.py` | MIT (written for Waerhouse; follows the design published in Karras et al., EDM2, 2024) |
| ACE-Step | `waerhouse/localgen/acestep/` | MIT (`LICENSE-ACE-Step.txt`); `configuration.py` is from Qwen / Hugging Face, Apache-2.0; `modeling.py` carries an Apache-2.0 header |
| LatentSync 1.6 | `waerhouse/localgen/lipsync/` | Apache-2.0 (`LICENSE-LatentSync.txt`); the Whisper audio encoder part is MIT (OpenAI) |

`waerhouse/localgen/lipsync/mask.png` is LatentSync's mouth mask (Apache-2.0) and
`mel_filters.npz` is Whisper's mel filter bank (MIT).

## Android app and phone client

| Component | License |
| --- | --- |
| AndroidX core-ktx, activity-ktx, appcompat, webkit | Apache-2.0 |
| Material Components for Android | Apache-2.0 |
| Gradle wrapper (`android/gradle/wrapper/gradle-wrapper.jar`) | Apache-2.0 |
| Playwright (development checks for the phone client only) | Apache-2.0 |

The phone web client (`mobile_web/`) has no third-party dependencies.

The Resources tab gauge rings and Queue usage bars follow the Interface
window look from [sevinOG/interface](https://github.com/sevinOG/interface)
(MIT, Copyright (c) 2026 sevinOG). No Interface source files are vendored.

## Icons

The desktop icon `waerhouse/assets/icon.png` and the phone icons in
`mobile_web/icons/` are rendered from `waerhouse/assets/logo.svg`. They are part
of Waerhouse and covered by its MIT license.
