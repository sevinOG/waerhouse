# Waerhouse for Android

A small Android shell for the Waerhouse desktop app. The phone loads the web app that Waerhouse serves on your tailnet (port 7488). The screen you chat in lives on the PC, so there is one UI to keep.

The shell is Kotlin and the platform WebView. It does not use Play Services or any paid SDK. AndroidX and Kotlin are Apache-2.0.

Version 0.4.4 reads the phone screen on the main thread and retries after an app launch, so a screen check is not left empty. Version 0.4.3 removes the header Settings button so the queue status stays visible. Settings stays on the More tab, and the APK adds Phone settings there for the chat head and phone control. Version 0.4.2 puts Phone control on the agent as a tool checkbox, off by default, and moves the old phone-control screen into Settings. The chat head is a separate setting: one logo bubble that expands to the agents you chatted with most recently. CTRL 0.1.6 is copied into `android/ctrl` under the MIT license (`android/ctrl/LICENSE`, `android/ctrl/NOTICE`). The default model provider is the same Waerhouse PC the shell already opened. Cloud providers stay selectable.

On-device inference is a fallback when that PC does not answer `GET /api/v1/health` within about 3 seconds. The shell shows a **Local** chip and can open an on-device chat. Phone control uses the same local model. Fallback mode is Auto, Always local, or Never. The runtime is llama.cpp for arm64-v8a, built with KleidiAI and `-march=armv8.7-a+dotprod+i8mm`, plus a Vulkan backend when that build succeeds. The default backend is CPU. Vulkan stays selectable. CPU stays available if Vulkan cannot load a model. Models are not bundled. **Local model** downloads a recommended GGUF from Hugging Face with DownloadManager, checks SHA-256, and stores it in app-private storage. Import GGUF is there for a custom file. Rebuild the native libraries with `android/tools/build_llama.sh`.

Package id: `dev.sevin.waerhouse`.

## Install on a Galaxy S26

The repository is private. The release only shows up when the phone is signed in to GitHub.

1. Install Tailscale on the phone and sign in to the same tailnet as the PC. Leave Tailscale connected.
2. On the PC, open Waerhouse, go to **Settings → Mobile**, and turn **Mobile** on. A 6-digit pairing code appears. It lasts 5 minutes and works once.
3. On the phone, open Chrome and sign in to GitHub.
4. Open the repository's Releases page: <https://github.com/sevinOG/waerhouse/releases>
5. Open the pre-release **Waerhouse Mobile 0.1.0 (test build)**.
6. Download `waerhouse-mobile-0.1.0.apk`.
7. Open the APK. If Android blocks it, tap Settings on that dialog (or go to **Settings → Security and privacy → More security settings → Install unknown apps**), allow the app that opened the file (Chrome or Files), then open the APK again and install.
8. Open **Waerhouse** and type your PC's Tailscale address in the server field, for example `http://my-pc.your-tailnet.ts.net:7488` or its `100.x.y.z` Tailscale IP.
9. Tap **Test connection**. It calls `GET /api/v1/health` and should say the server is reachable.
10. Tap **Save and open**.
11. When the page asks to pair, enter the code from the PC.

If the address needs to change later, **Change server** on the connection error screen opens it again. The system Back button walks the page history, then leaves the app.

**Phone control** is on the first-run screen, the connection error screen, and a chip on the loaded page. The first visit walks overlay, notifications, restricted settings, and Accessibility. After the web app is paired, the shell copies the pairing token so phone control can call `GET /api/v1/phone-control/models` and `POST /api/v1/phone-control/chat` on that same PC. Keys stay on the PC.

If Android says the package conflicts with an already installed copy, uninstall that copy and install again. This is a test build. CI signs it with a new throwaway keystore on each run, and that signature is not stable.

If the shell says the server is reachable but the web app isn't installed yet, Mobile is on and the phone can see the PC, but `mobile_web/` is not being served at `/` yet.

If it says it can't reach Waerhouse, check Tailscale on the phone and that Mobile is turned on in Waerhouse settings on the PC.

## What it will open

Cleartext HTTP is limited to the tailnet:

- `*.ts.net`, for example `my-pc.your-tailnet.ts.net`
- IPv4 addresses in Tailscale's range, `100.64.0.0/10` (your PC's Tailscale IP is in that range)

Android's network security config can name a hostname or a single IP, not a CIDR block. `android/app/src/main/res/xml/network_security_config.xml` turns cleartext off for ordinary public DNS names, leaves it on for `*.ts.net` and for IP literals, and `ServerUrlPolicy` refuses every IP outside `100.64.0.0/10` before a request is made. The WebView also drops cleartext to any other host. HTTPS subresources are still allowed so a page can load them.

The WebView keeps the page across rotation and when you switch apps. JavaScript, DOM storage, and WebSockets are on. File uploads use the system picker. Downloads go to the Downloads folder.

## Build

From `android/`, with JDK 17 and an Android SDK:

```bash
./gradlew :ctrl:testDebugUnitTest :app:testDebugUnitTest assembleDebug assembleRelease
```

A local release APK is signed with the debug keystore. The GitHub Actions workflow (`.github/workflows/android.yml`) generates a throwaway keystore in CI, signs `waerhouse-mobile-<version>.apk` with it, and, for a `mobile-v*` tag only, attaches that APK to a prerelease named **Waerhouse Mobile &lt;version&gt; (test build)**. The notes on that release say it is a test build. No keystore or signing password is committed.

The same workflow runs an emulator against `android/tools/stub_server.py` (`GET /api/v1/health` and `GET /`) and uploads screenshots of the first-run screen, the local-model screen, the offline screen, the loaded page, and the phone-control setup screen.
