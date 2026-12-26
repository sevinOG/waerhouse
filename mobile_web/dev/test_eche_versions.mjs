// Phone Eche version dropdown: checks the sheet picker (same button-and-sheet pattern as the room and
// agent forms), the single Switch button with its confirm tap, blocked versions, and the
// previous-version rollback against the dev mock server.
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../..");
const port = Number(process.env.MOCK_PORT || 18793);
const base = `http://127.0.0.1:${port}`;
const mock = spawn("python3", ["mobile_web/dev/mock_server.py", "--port", String(port)], { cwd: root, stdio: ["ignore", "pipe", "pipe"] });
const failures = [];
const check = (ok, what) => { if (!ok) failures.push(what); console.log((ok ? "ok   " : "FAIL ") + what); };
try {
  await new Promise((resolve, reject) => {
    let log = "";
    const t = setTimeout(() => reject(new Error("mock not ready " + log)), 10000);
    mock.stdout.on("data", (c) => { log += c; if (log.includes("Waerhouse mock")) { clearTimeout(t); resolve(); } });
    mock.on("exit", (code) => reject(new Error("mock exit " + code)));
  });
  const launch = { headless: true };
  if (process.env.CHROME_PATH) launch.executablePath = process.env.CHROME_PATH;
  else if (existsSync("/usr/bin/google-chrome") && !existsSync(chromium.executablePath())) launch.executablePath = "/usr/bin/google-chrome";
  const browser = await chromium.launch(launch);
  const page = await browser.newPage({ viewport: { width: 412, height: 915 }, isMobile: true, hasTouch: true });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(base);
  await page.getByText("Server reachable").waitFor();
  await page.locator("#pair-code").fill("123456");
  await page.getByRole("button", { name: "Pair this phone" }).click();
  await page.getByRole("link", { name: "New chat" }).waitFor();
  await page.goto(base + "/#/eche");
  // Versions sit in a collapsed "Version & rollback" card since the phone redesign; open it first.
  await page.locator(".eche-ver-summary").click();
  const picker = page.locator("#eche-ver-select");
  const pickBtn = page.locator("#eche-ver-select .menu-select-btn");
  await picker.waitFor();
  await page.waitForFunction(() => (document.querySelector("#eche-ver-select")?.options || []).length > 1);
  const state = () => page.evaluate(() => {
    const s = document.querySelector("#eche-ver-select");
    const b = document.querySelector(".eche-ver-switch");
    const sheet = document.querySelector(".menu-layer .menu-sheet");
    const opts = sheet ? [...sheet.querySelectorAll(".menu-option")] : [];
    return { tag: s.tagName, menu: s.classList.contains("menu-select"), nativeSelects: document.querySelectorAll(".eche-versions select").length,
      count: s.options.length, selected: document.querySelector("#eche-ver-select-value").textContent,
      sheetOpen: !!sheet, sheetTitle: sheet ? sheet.querySelector("h2").textContent : "",
      sheetOptions: opts.map((o) => o.textContent), sheetDisabled: opts.map((o) => o.disabled),
      sheetSelected: opts.filter((o) => o.getAttribute("aria-selected") === "true").map((o) => o.textContent),
      expanded: s.querySelector("button").getAttribute("aria-expanded"),
      rows: document.querySelectorAll(".eche-ver-row").length, switches: document.querySelectorAll(".eche-ver-switch").length,
      switchDisabled: b.disabled, switchText: b.textContent, note: document.querySelector(".eche-ver-note").textContent,
      current: document.querySelector(".eche-ver-current").textContent };
  });
  let st = await state();
  check(st.tag === "DIV" && st.menu && st.nativeSelects === 0, "version picker is the sheet dropdown, not a native <select>");
  check(st.count === 5, "picker lists every version");
  check(st.selected.includes("(current"), "current version is preselected");
  check(st.switchDisabled, "Switch is disabled while the current version is selected");
  check(!st.sheetOpen, "the sheet is closed at first");

  await pickBtn.tap();
  await page.locator(".menu-layer .menu-sheet").waitFor();
  st = await state();
  check(st.sheetOpen && st.expanded === "true", "a tap on the picker opens the sheet");
  check(st.sheetTitle === "Choose a version", "the sheet is titled by the picker label");
  check(st.sheetOptions.length === 5, "the sheet lists every version");
  check(st.sheetOptions.every((t) => /^[0-9a-f]{7} · \w{3} \d+, \d{4} · .+/.test(t)), "each row shows short commit, date and title");
  check(st.sheetOptions.some((t) => t.includes("(latest)")) && st.sheetOptions.some((t) => t.includes("v2.2.0")) && st.sheetOptions.some((t) => t.includes("previous")),
    "rows show tags such as latest, previous and release tags");
  const blockedIdx = st.sheetOptions.map((t, i) => (t.includes("blocked") ? i : -1)).filter((i) => i >= 0);
  check(blockedIdx.length === 1 && blockedIdx.every((i) => st.sheetDisabled[i]) && st.sheetDisabled.filter(Boolean).length === 1,
    "blocked versions are disabled in the sheet");
  check(st.sheetSelected.length === 1 && st.sheetSelected[0].includes("(current"), "the current version is marked selected in the sheet");

  // tapping a blocked version does nothing
  await page.locator(".menu-layer .menu-option").nth(blockedIdx[0]).tap({ force: true });
  st = await state();
  check(st.sheetOpen && st.selected.includes("(current"), "tapping a blocked version does not pick it");

  // Cancel closes without changing the pick
  await page.locator(".menu-layer .menu-sheet > .btn").tap();
  st = await state();
  check(!st.sheetOpen && st.expanded === "false" && st.selected.includes("(current"), "Cancel closes the sheet and keeps the pick");

  const values = await picker.evaluate((s) => s.options.map((o) => o.value));
  await pickBtn.tap();
  await page.locator(".menu-layer .menu-sheet").waitFor();
  await page.locator(".menu-layer .menu-option").nth(0).tap();
  st = await state();
  check(!st.sheetOpen, "picking a version closes the sheet");
  check(st.selected.startsWith("9c2e41a"), "the picker shows the picked version");
  check(!st.switchDisabled && st.switchText === "Switch", "Switch turns on after picking another version");
  check(st.rows === 0, "old per-version rows are gone");
  check(st.switches === 1, "there is one Switch button");

  const sent = [];
  page.on("request", (r) => { if (r.method() === "POST" && r.url().includes("/eche/versions/")) sent.push([r.url().split("/api/v1")[1], r.postData()]); });
  const sw = page.locator(".eche-ver-switch");
  await sw.tap();
  st = await state();
  check(st.switchText === "Tap again to switch" && sent.length === 0, "first tap only arms the confirm");
  await sw.tap();
  await page.waitForFunction(() => document.querySelector(".eche-ver-note").textContent.includes("Switched"), null, { timeout: 8000 });
  await page.waitForTimeout(1800);
  check(sent.length === 1 && sent[0][0] === "/eche/versions/switch" && JSON.parse(sent[0][1]).commit === values[0] && JSON.parse(sent[0][1]).confirm === true,
    "second tap posts the selected commit with confirm");
  st = await state();
  check(st.current.includes("9c2e41a") && st.selected.includes("(current") && st.switchDisabled, "after the switch the picker shows the new current version");

  const prev = page.locator(".eche-ver-prev");
  check(await prev.isVisible(), "previous-version button is still shown");
  await prev.tap();
  await prev.tap();
  await page.waitForTimeout(2500);
  st = await state();
  check(sent.some((s) => s[0] === "/eche/versions/previous") && st.current.includes("4e1d580"), "previous-version rollback still works");

  // leaving the Eche tab closes an open sheet
  await pickBtn.tap();
  await page.locator(".menu-layer .menu-sheet").waitFor();
  await page.evaluate(() => { location.hash = "#/settings"; });
  await page.waitForTimeout(800);
  check((await page.locator(".menu-layer").count()) === 0, "leaving the Eche tab closes the sheet");
  check(errors.length === 0, "no page errors " + errors.join("; "));
  await browser.close();
} catch (e) {
  failures.push(String(e));
  console.log("FAIL " + e);
} finally {
  mock.kill();
}
console.log(failures.length ? `${failures.length} failure(s)` : "all checks passed");
process.exit(failures.length ? 1 : 0);
