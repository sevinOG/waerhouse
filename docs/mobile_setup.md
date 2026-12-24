# Using Waerhouse from a phone

The phone app talks to Waerhouse on this PC over Tailscale. It is off until you turn it on. Turning it on does not restart Waerhouse.

## Turn it on

1. Install and sign in to Tailscale on this PC and on the phone. They have to be on the same tailnet. MagicDNS can be on; the pairing QR prefers that name.
2. Open Waerhouse → Settings → Mobile.
3. Leave the port at `7488` unless something else is already using it.
4. Turn on **Let a paired phone open Waerhouse**.

The status line says **Running** and lists the address it bound. That address is a Tailscale address (`100.x` or `fd7a:115c:a1e0::`). It is never every address on the machine. If Tailscale is not connected, the switch stays on but the status line says there is no Tailscale address and nothing is listening. Connect Tailscale and toggle the switch off and on.

The pairing code is six digits. It lasts five minutes and works once. The QR code is the address plus that code. On the phone, open that address (or scan the QR) and enter the code if the page asks. After that the phone keeps its own token. You can pair another phone with the next code.

**Paired phones** lists each device. Select one and press Revoke to sign that phone out. The next request from it is refused.

## HTTPS, so the phone can install the page

The page works over plain HTTP on the tailnet. Installing it to the home screen, and its service worker, need a secure context (HTTPS). Two ways:

**Certificate on Waerhouse.** On this PC:

```bash
tailscale cert my-pc.your-tailnet.ts.net
```

Use your own tailnet name if it is different. That writes a certificate and a private key. In Settings → Mobile, set **TLS certificate** and **TLS key** to those two files. Toggle the switch off and on (or edit the path and leave the field). The status line should say Running, and the address in the QR starts with `https://`. Both files are required. If one is missing, the server stays stopped and the status line says why.

**Or let Tailscale terminate HTTPS.** Leave the certificate fields empty so Waerhouse keeps speaking plain HTTP on port 7488, and put Tailscale Serve in front of it:

```bash
tailscale serve --bg 7488
```

The phone then opens `https://<your-magicdns>/` (Serve's port, usually 443). The pairing code is unchanged. `tailscale serve off` removes it.

Plain HTTP on the tailnet keeps working when you do neither of these.

## Testing on this PC only

**Also listen on 127.0.0.1** binds loopback in addition to Tailscale, or instead of Tailscale when this PC has no Tailscale address. It is for trying the page on the same computer. It does not listen on `::1`, and it does not open the server to the LAN. Leave it off for normal use.

## What the phone can do

It can list agents, open chats and rooms, read messages, send a message, and watch the reply arrive in pieces. A message from the phone is sent through the same path as typing it in the desktop composer, including Waerhouse's safety checks. It shows up in the desktop window, and a message typed on the desktop shows up on the phone.

## If it will not start

- Status says there is no Tailscale address: Tailscale is not up, or this PC has no `100.x` / `fd7a:` address. The server will not listen on `0.0.0.0`.
- Status says it could not listen: the port is taken, or the Tailscale address went away. Change the port or reconnect Tailscale.
- Status mentions the certificate: both the cert and the key have to be files Waerhouse can read.
- Pairing says the code is not valid: it expired, it was already used, or it was mistyped. The screen shows a new one. Five failures from the same phone wait a minute.
- The page loads but will not install: use HTTPS, either the certificate fields or `tailscale serve`.

The server stops when you turn the switch off, and when you quit Waerhouse. Closing the window to the tray leaves it running.

## For someone packaging the app

The phone server needs two libraries, both already in `requirements.txt` and `pyproject.toml`:

- `aiohttp` (Apache-2.0), the HTTP and WebSocket server
- `segno` (BSD-3-Clause), the pairing QR code

This repository does not ship a PyInstaller spec. If one is added later, include `aiohttp` and `segno`.
