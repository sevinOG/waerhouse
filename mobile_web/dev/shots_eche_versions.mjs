// Phone screenshots of the Eche versions sheet picker (viewport-sized, phone scale).
import { spawn } from "node:child_process";
import path from "node:path";
import fs, { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../..");
const outDir = process.argv[2] || path.join(root, "shots");
fs.mkdirSync(outDir, { recursive: true });
const port = Number(process.env.MOCK_PORT || 8791);
const base = `http://127.0.0.1:${port}`;
const mock = spawn("python3", ["mobile_web/dev/mock_server.py", "--port", String(port)], { cwd: root, stdio: ["ignore", "pipe", "pipe"] });
const log = [];
const errors = [];
try {
  await new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new Error("mock not ready " + log.join(""))), 10000);
    mock.stdout.on("data", (c) => { log.push(String(c)); if (log.join("").includes("Waerhouse mock")) { clearTimeout(t); resolve(); } });
    mock.stderr.on("data", (c) => log.push(String(c)));
    mock.on("exit", (code) => reject(new Error("mock exit " + code + log.join(""))));
  });
  const launch = { headless: true };
  if (process.env.CHROME_PATH) launch.executablePath = process.env.CHROME_PATH;
  else if (existsSync("/usr/bin/google-chrome") && !existsSync(chromium.executablePath())) launch.executablePath = "/usr/bin/google-chrome";
  const browser = await chromium.launch(launch);
  const page = await browser.newPage({
    viewport: { width: 412, height: 915 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true, colorScheme: "dark",
    userAgent: "Mozilla/5.0 (Linux; Android 16; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(base, { waitUntil: "domcontentloaded" });
  await page.getByText("Server reachable").waitFor();
  await page.locator("#pair-code").fill("123456");
  await page.locator("#device-name").fill("Pixel");
  await page.getByRole("button", { name: "Pair this phone" }).click();
  await page.getByRole("link", { name: "New chat" }).waitFor();
  await page.goto(base + "/#/eche");
  const pickBtn = page.locator("#eche-ver-select .menu-select-btn");
  await pickBtn.waitFor();
  await page.waitForFunction(() => (document.querySelector("#eche-ver-select")?.options || []).length > 1);
  const info = async (tag) => {
    const r = await page.evaluate(() => {
      const s = document.querySelector("#eche-ver-select");
      const b = document.querySelector(".eche-ver-switch");
      const sheet = document.querySelector(".menu-layer .menu-sheet");
      return { value: s.value, disabled: s.disabled, selected: document.querySelector("#eche-ver-select-value").textContent,
        options: s.options.map((o) => o.text + (o.disabled ? " [disabled]" : "")), sheetOpen: !!sheet,
        switchText: b.textContent, switchDisabled: b.disabled, note: document.querySelector(".eche-ver-note").textContent,
        current: document.querySelector(".eche-ver-current").textContent, prev: document.querySelector(".eche-ver-prev").textContent,
        width: s.getBoundingClientRect().width, scrollW: document.documentElement.scrollWidth };
    });
    console.log(tag, JSON.stringify(r, null, 1));
    return r;
  };
  const shot = async (name) => page.screenshot({ path: path.join(outDir, name) });
  const scrollToVersions = () => page.locator(".eche-versions").scrollIntoViewIfNeeded();
  await scrollToVersions();
  await info("initial");
  await shot("phone_eche_version_dropdown_closed.png");
  // open the sheet (drawn in the page, so headless Chrome shows it as the phone does)
  await pickBtn.tap();
  await page.locator(".menu-layer .menu-sheet").waitFor();
  await page.waitForTimeout(300);
  await info("sheet open");
  await shot("phone_eche_version_dropdown_open.png");
  // pick the latest version (first row)
  await page.locator(".menu-layer .menu-option").nth(0).tap();
  await page.locator(".menu-layer").waitFor({ state: "detached" });
  await info("picked latest");
  await scrollToVersions();
  await shot("phone_eche_version_dropdown_selected.png");
  // narrow phone, sheet open
  await page.setViewportSize({ width: 360, height: 800 });
  await pickBtn.tap();
  await page.locator(".menu-layer .menu-sheet").waitFor();
  await page.waitForTimeout(300);
  await info("narrow 360 sheet open");
  await shot("phone_eche_version_dropdown_360.png");
  await page.locator(".menu-layer .menu-sheet > .btn").tap();
  await page.locator(".menu-layer").waitFor({ state: "detached" });
  await page.setViewportSize({ width: 412, height: 915 });
  // confirm flow: first tap arms, second tap switches
  const sw = page.locator(".eche-ver-switch");
  await sw.tap();
  await info("armed");
  await scrollToVersions();
  await shot("phone_eche_version_dropdown_armed.png");
  await sw.tap();
  await page.waitForFunction(() => document.querySelector(".eche-ver-note").textContent.includes("Switched"), null, { timeout: 8000 });
  await page.waitForTimeout(1800);
  await info("after switch");
  await scrollToVersions();
  await shot("phone_eche_version_dropdown_after_switch.png");
  // previous rollback button still there
  const prevBtn = page.locator(".eche-ver-prev");
  await prevBtn.tap();
  await prevBtn.tap();
  await page.waitForTimeout(2500);
  await info("after previous");
  await browser.close();
} catch (e) {
  errors.push(String(e && e.stack || e));
} finally {
  mock.kill();
}
console.log("errors", JSON.stringify(errors));
console.log("mocklog", log.join("").slice(-800));
