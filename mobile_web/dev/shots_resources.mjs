// Screenshots of the phone Resources tab for moderate/high load, queue, empty, unreachable, landscape.
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../..");
const outDir = process.env.ARTIFACT_DIR || "/opt/cursor/artifacts";
const port = Number(process.env.MOCK_PORT || 18795);
const base = `http://127.0.0.1:${port}`;
const mock = spawn("python3", ["mobile_web/dev/mock_server.py", "--port", String(port)], {
  cwd: root,
  stdio: ["ignore", "pipe", "pipe"],
});

async function pair(page, query) {
  await page.goto(base + "/" + query, { waitUntil: "domcontentloaded" });
  await page.getByText("Server reachable").waitFor();
  await page.locator("#pair-code").fill("123456");
  await page.getByRole("button", { name: "Pair this phone" }).click();
  await page.getByRole("link", { name: "Resources" }).waitFor();
}

async function shot(page, name) {
  const file = path.join(outDir, name);
  await page.screenshot({ path: file });
  console.log("screenshot", file);
}

try {
  await mkdir(outDir, { recursive: true });
  await new Promise((resolve, reject) => {
    let log = "";
    const t = setTimeout(() => reject(new Error("mock not ready " + log)), 10000);
    mock.stdout.on("data", (c) => {
      log += c;
      if (log.includes("Waerhouse mock")) {
        clearTimeout(t);
        resolve();
      }
    });
    mock.on("exit", (code) => reject(new Error("mock exit " + code)));
  });
  const launch = { headless: true };
  if (process.env.CHROME_PATH) launch.executablePath = process.env.CHROME_PATH;
  else if (existsSync("/usr/bin/google-chrome") && !existsSync(chromium.executablePath())) {
    launch.executablePath = "/usr/bin/google-chrome";
  }
  const browser = await chromium.launch(launch);

  const phone = { width: 412, height: 915, isMobile: true, hasTouch: true, deviceScaleFactor: 2.625 };
  const page = await browser.newPage({ viewport: { width: phone.width, height: phone.height }, isMobile: true, hasTouch: true, deviceScaleFactor: phone.deviceScaleFactor });

  await pair(page, "?mock=resources");
  await page.getByRole("link", { name: "Resources" }).click();
  await page.waitForFunction(() => document.querySelector(".res-gauge[data-gauge='gpu'] .res-gauge-pct")?.textContent === "42%");
  await shot(page, "resources_gauges_moderate.png");
  await page.locator(".res-queue-title").evaluate((node) => node.scrollIntoView({ block: "start" }));
  await shot(page, "resources_queue_entries.png");

  await page.goto(base + "/?mock=resources&load=high#/resources");
  await page.waitForFunction(() => document.querySelector(".res-gauge[data-gauge='gpu'] .res-gauge-pct")?.textContent === "96%");
  await shot(page, "resources_gauges_high.png");

  await page.goto(base + "/?mock=resources&queue=empty#/resources");
  await page.getByText("Nothing queued.").waitFor();
  await page.locator(".res-queue-pane").scrollIntoViewIfNeeded();
  await shot(page, "resources_queue_empty.png");

  await page.goto(base + "/?mock=resources&gpu=null#/resources");
  await page.waitForFunction(() => document.querySelector(".res-gauge[data-gauge='gpu'] .res-gauge-pct")?.textContent === "--");
  await shot(page, "resources_gpu_util_null.png");

  await page.goto(base + "/#/resources");
  await page.locator(".res-note.down").waitFor();
  await shot(page, "resources_unreachable.png");

  await page.close();
  const land = await browser.newPage({
    viewport: { width: 960, height: 576 },
    isMobile: true,
    hasTouch: true,
    deviceScaleFactor: 2,
  });
  await pair(land, "?mock=resources");
  await land.getByRole("link", { name: "Resources" }).click();
  await land.waitForFunction(() => document.querySelector(".res-gauge[data-gauge='gpu'] .res-gauge-pct")?.textContent === "42%");
  await shot(land, "resources_landscape.png");

  await browser.close();
} finally {
  mock.kill("SIGTERM");
}
