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
    "repo": "owner/private-app",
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

Waerhouse's managed Eche install (`<WAERHOUSE_HOME>/eche`) leaves out Eche's own GUI folder,
and the old standalone Eche folder is off limits to Waerhouse. So dragging the Eche tab out
starts the managed Eche through the host, the same hidden start the Eche tab uses, and the
Eche tab shows the placeholder until Eche stops or **Bring back** is pressed.
