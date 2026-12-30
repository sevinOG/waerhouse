# Draggable side-menu tabs and standalone pop-out

The left side menu (the main navigation) supports two drag gestures.

## Reorder

Drag any menu item up or down and drop it. A blue line shows where it will land.
The order is saved to `<WAERHOUSE_HOME>/ui_tab_order.json` and restored on the next start.
Tabs that appear later (for example Media when it is switched on, or a new extension) are
added just above Settings, in their default order. Tabs that are missing for a while keep
their remembered place. A drag never switches the current page.

## Drag a standalone tab out of the window

Drag a tab that has a standalone app (Eche, Trade, or any extension that declares one) and
release it outside the Waerhouse window:

- **Installed:** the standalone app starts with no console window (pythonw / `CREATE_NO_WINDOW`).
  The tab stays in the menu, and its page shows "<App> is running in its own window" with a
  **Bring back** button. The tab's page comes back by itself when the app closes.
- **Not installed:** a prompt offers **Open download page**. For Eche it also offers
  **Install Eche**, which runs Waerhouse's own Eche installer (the same one as on the Eche tab).
- **No standalone app:** the tab just snaps back.

## Manifest field

An extension declares its standalone app with a `standalone` object in `extension.json`,
or by setting `Extension.standalone = {...}` in its Python entry point:

```json
{
  "id": "trade",
  "label": "Trade",
  "base_url": "http://127.0.0.1:18421",
  "standalone": {
    "launch": ["{pythonw}", "{dir}/launch_trade.pyw"],
    "cwd": "{dir}",
    "detect": ["{dir}/launch_trade.pyw"],
    "repo": "sevinOG/trade",
    "private": true,
    "install_url": ""
  }
}
```

| Field | Meaning |
|---|---|
| `launch` | Argument list to start the app. Never run through a shell. `.bat`, `.cmd`, `.ps1` and `.vbs` are refused, and `python.exe` is swapped for `pythonw.exe`. |
| `cwd` | Working folder. Defaults to the app folder. |
| `detect` | Paths that must all exist for the app to count as installed. Defaults to the launched script/program. |
| `dir` | App folder for `{dir}`. Relative paths are relative to the manifest folder. Defaults to the manifest folder. |
| `install_url` | Download page opened by **Open download page**. Only plain http(s) URLs without credentials are used. |
| `repo` | `owner/name` on GitHub, used as the download page when `install_url` is empty. |
| `private` | Shows the note that the download needs an account with access. |
| `installer` | `"eche"` to offer Waerhouse's own Eche installer. |

Placeholders: `{pythonw}`, `{dir}`, `{home}` (the Waerhouse data folder). Environment variables are expanded.

Until Trade declares `standalone` itself, Waerhouse uses a built-in Trade fallback:
`pythonw <Trade folder>/launch_trade.pyw`. The folder is found from `TRADE_APP_DIR`, the
extension's own folder, the installed `trade` package, or `~/Trade`.

## Eche

Dragging the Eche tab out opens **Eche's own window** from Waerhouse's managed install
(`<WAERHOUSE_HOME>/eche`). The old standalone folder `%LOCALAPPDATA%\Eche` is never read or written.

### Where the GUI comes from

The managed installer used to skip Eche's `gui/` folder. It now unpacks `gui/` from the same
commit archive, **after** the pinned backend files have been checked against `pin.json`, into
`backend-<sha>/gui`. The pin and its file list are unchanged, and a failure to unpack the GUI
never fails the install. An install made before this change gets `gui/` added the first time
the window is opened: Waerhouse downloads the archive for the commit in `current.txt`, checks
that it is that commit, and unpacks `gui/`. `.bat` files are skipped.

### How it starts

`<managed venv>/Scripts/pythonw.exe <backend>/eche_app.py`, with `hidden_kwargs()`
(CREATE_NO_WINDOW). `eche_app.py` opens the GUI unless `--bot` is given. The environment sets
`ECHE_USER_ROOT=<WAERHOUSE_HOME>/eche/data`, `ECHE_POINTER_FILE=<WAERHOUSE_HOME>/eche/data_root.txt`
and `ECHE_RUNNING=GUI`, and drops inherited `ECHE_*` and token/key/secret variables. Eche's GUI
resolves its data folder from `ECHE_USER_ROOT` first, and passes that folder on to the bot it
starts, so the window uses the same data, settings and secrets as the Eche tab.

### One bot at a time

Eche's GUI does not know about Waerhouse's data-folder lock (`.waerhouse.lock`), and its Run
button starts its own bot process (`core.eche`). Without care, the Waerhouse-hosted Eche and a
bot started from the window could both log in with the same token. The design:

1. If the hosted Eche is running when the tab is dragged out, Waerhouse stops it first and
   remembers that it was running.
2. Waerhouse then takes the data-folder lock itself and keeps holding it while the window is
   open. The hosted Eche takes that same lock when it starts, so it cannot start meanwhile.
3. Waerhouse records the window's pid in `<WAERHOUSE_HOME>/eche/gui_window.json`. The host's
   `start_eche` refuses while that pid is alive, which also covers a Waerhouse restart while the
   window is still open (the lock is released when Waerhouse exits, the pid record is not).
4. When the window closes, Waerhouse releases the lock, clears the record, and starts the hosted
   Eche again only if it was running before. Closing the window also stops any bot the window
   itself started (Eche's `closeEvent` stops its bot).
5. **Bring back** puts the tab back but leaves the window open, so the lock stays held until the
   window closes.

The GUI does not attach to the hosted bot: it talks to its bot only through the stdin/stdout
pipes of the process it starts itself, so replacing (stop, then hand over) is the clean option.

Not changed: Eche itself (VERSION stays 2.2.0). Known limitation: the window's Settings →
Updates can update Eche's program files. Updates of the managed install should be done from
Waerhouse.

## One-click GitHub installer, adoption, and migration

Public GitHub standalone apps (such as `sevinOG/trade` and `sevinOG/media`) can be installed
directly inside Waerhouse without opening a browser or running `.bat` files:

- **One-click install:** clicking **Install <App>** in the drag-out dialog, the extension's offline
  page, or the migration banner resolves the latest commit on the public repo, verifies the commit
  zip archive, extracts it into `<WAERHOUSE_HOME>/apps/<id>/app`, creates an isolated venv at
  `<WAERHOUSE_HOME>/apps/<id>/.venv`, installs the package with hidden-console spawns, and writes
  `<WAERHOUSE_HOME>/extensions/<id>/extension.json`.
- **Private repos:** when `private: true`, one-click install is disabled and Waerhouse falls back
  to **Open download page**.
- **Existing-install adoption:** before downloading, Waerhouse checks `<ID>_APP_DIR` (e.g.
  `TRADE_APP_DIR`), existing extension manifests, installed `waerhouse.extensions` entry points,
  and common local folders (`~/Trade`, `~/Media`). If found, it adopts the existing install in
  place instead of reinstalling.
- **First-run migration:** existing installs that previously had Media enabled/data or used Trade
  see a one-time dismissible banner on desktop and mobile offering to install or connect the
  standalone app. Existing user media data is never deleted or moved.
