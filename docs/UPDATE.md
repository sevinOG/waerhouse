# In-app updates

## Channel (public first)

The default update channel is **public**. The app asks GitHub for
`sevinOG/waerhouse` with **no authentication**.

The private dev-repo channel is optional and secondary. Set
`WAERHOUSE_UPDATE_CHANNEL=dev` to use it. A private install
(`WAERHOUSE_PUBLIC_BUILD=0`) still checks the public repo unless that
override is set, so the updater keeps working if the dev repo is retired.

On the dev channel only, an optional token may come from
`WAERHOUSE_GITHUB_TOKEN`, `GITHUB_TOKEN`, or the OS keyring
(`waerhouse` / `github_update`). Tokens are never logged, printed, shown
in the UI, or written to the update cache. Errors redact them.

## Version comparison

1. Prefer a GitHub **Release** whose tag is an app version (`v1.2.3` or
   `1.2.3`). Tags named `mobile-v*` or `desktop-v*` are APK / launcher
   artifacts and are ignored.
2. If no such release exists, use the same kind of **tag**.
3. If neither exists, compare the local commit to the remote **main**
   HEAD. The banner shows the short SHA.

The local app version is `waerhouse.__version__`. The local commit comes
from `COMMIT` (written by the updater) or `git rev-parse HEAD`.

Checks run at most every 6 hours and are cached under the app data
folder (`app_update/check.json`). Offline, rate-limited, and
unauthenticated failures show **no banner**.

## What the updater changes

The updater downloads the GitHub source zip for the resolved commit,
checks the zip comment or root folder SHA and the download size, stages
the tree, snapshots the current app files, then copies the new app files
into the install folder. `current.txt` and `previous.txt` live under
`app_update/` in the data folder.

It never runs `RUN.bat`, `UPDATE.bat`, or `BUILD.bat`. Restart uses
`Waerhouse.exe --restart` on Windows.

It never writes user data, settings, logs, `.venv`, `models/`, model
weight files (`.gguf`, `.safetensors`, and similar), or
`ai_picker_settings.json`. The updater does not download models.

If a job is running, Update is refused with a clear message.

If the new version fails to start, the previous snapshot is restored.
**Roll back** does the same by hand.
