// Phone Resources tab: mock gauges, queue pane, empty queue, missing endpoints, and poll stop.
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../..");
const port = Number(process.env.MOCK_PORT || 18794);
const base = `http://127.0.0.1:${port}`;
const mock = spawn("python3", ["mobile_web/dev/mock_server.py", "--port", String(port)], {
  cwd: root,
  stdio: ["ignore", "pipe", "pipe"],
});
const failures = [];
const check = (ok, what) => {
  if (!ok) failures.push(what);
  console.log((ok ? "ok   " : "FAIL ") + what);
};

async function pair(page, query = "") {
  await page.goto(base + "/" + query, { waitUntil: "domcontentloaded" });
  await page.getByText("Server reachable").waitFor();
  await page.locator("#pair-code").fill("123456");
  await page.getByRole("button", { name: "Pair this phone" }).click();
  await page.getByRole("link", { name: "Resources" }).waitFor();
}

try {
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
  const page = await browser.newPage({ viewport: { width: 412, height: 915 }, isMobile: true, hasTouch: true });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));

  await pair(page, "?mock=resources");
  await page.getByRole("link", { name: "Resources" }).click();
  await page.getByRole("heading", { name: "Resources" }).waitFor();
  await page.locator(".res-gauge[data-gauge='gpu'] .res-gauge-pct").waitFor();
  let gpu = await page.locator(".res-gauge[data-gauge='gpu'] .res-gauge-pct").innerText();
  check(gpu === "42%", "moderate GPU gauge shows 42%");
  check((await page.locator(".res-gpu-name").innerText()).includes("RTX 4090"), "GPU name is shown");
  check((await page.locator(".res-gauge[data-gauge='vram'] .res-gauge-bytes").innerText()).includes("GB"), "VRAM shows human-readable bytes");
  check((await page.locator(".res-job").count()) === 3, "queue lists three mock jobs");
  check(await page.getByText("qwen2.5-27b").count() > 0, "queue shows the running model");
  check(await page.getByText("Nothing queued.").count() === 0, "busy queue is not the empty state");
  check((await page.locator(".res-queue-usage .res-usage-caption").innerText()).startsWith("Queue usage "), "queue pane uses the Interface Queue usage caption");
  check(await page.locator(".res-gauge[data-gauge='gpu'] .res-usage-bar").count() === 1, "each gauge has an Interface-style usage bar");

  await page.goto(base + "/?mock=resources&load=high#/resources");
  await page.getByRole("heading", { name: "Resources" }).waitFor();
  await page.waitForFunction(() => document.querySelector(".res-gauge[data-gauge='gpu'] .res-gauge-pct")?.textContent === "96%");
  check(await page.locator(".res-gauge[data-gauge='gpu']").evaluate((n) => n.classList.contains("high")), "high GPU gauge uses the high tone");

  await page.goto(base + "/?mock=resources&queue=empty#/resources");
  await page.getByText("Nothing queued.").waitFor();
  check((await page.locator(".res-job").count()) === 0, "empty queue has no job rows");

  await page.goto(base + "/?mock=resources&gpu=null#/resources");
  await page.waitForFunction(() => document.querySelector(".res-gauge[data-gauge='gpu'] .res-gauge-pct")?.textContent === "--");
  check(await page.locator(".res-gauge[data-gauge='gpu']").evaluate((n) => n.classList.contains("null")), "null GPU util uses a neutral empty gauge");
  check((await page.locator(".res-gauge[data-gauge='cpu'] .res-gauge-pct").innerText()) === "28%", "null GPU util does not break the other gauges");
  check((await page.locator(".res-gauge[data-gauge='vram'] .res-gauge-bytes").innerText()).includes("GB"), "VRAM still renders when GPU util is null");

  let resourceHits = 0;
  page.on("request", (req) => {
    if (req.url().includes("/api/v1/resources") || req.url().includes("/api/v1/queue")) resourceHits += 1;
  });
  await page.goto(base + "/#/resources");
  await page.locator(".res-note.down").waitFor();
  const down = await page.locator(".res-note.down").innerText();
  check(/not report resources|not available|Can't reach/i.test(down), "missing endpoints show a message");
  check(await page.locator(".res-gauge.off").count() === 4, "missing endpoints grey all four gauges");
  check(errors.length === 0, "no page errors: " + errors.join(" | "));

  await page.getByRole("link", { name: "Chats" }).click();
  await page.getByRole("heading", { name: "Chats" }).waitFor();
  check((await page.locator(".screen.resources").count()) === 0, "leaving the tab unmounts Resources");
  const hitsAfterLeave = resourceHits;
  await page.waitForTimeout(2500);
  check(resourceHits === hitsAfterLeave, "polling stops after leaving the Resources tab");

  await browser.close();
} catch (error) {
  failures.push(String(error));
  console.error(error);
} finally {
  mock.kill("SIGTERM");
}

if (failures.length) {
  console.error(failures.join("\n"));
  process.exit(1);
}
console.log("resources tab ok");
