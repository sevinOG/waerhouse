/** Browser pass against the real Waerhouse mobile server. The server is already running. */

import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { chromium } from "playwright";

const base = process.env.LIVE_BASE;
const code = process.env.LIVE_CODE;
const outDir = process.env.ARTIFACT_DIR;
const phaseFile = process.env.PHASE_FILE;

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

async function shot(page, name) {
  const file = path.join(outDir, name);
  await page.screenshot({ path: file });
  console.log("screenshot", file);
}

async function phase(name) {
  await writeFile(phaseFile, name);
  console.log("phase", name);
}

async function main() {
  assert(base && code && outDir && phaseFile, "LIVE_BASE, LIVE_CODE, ARTIFACT_DIR, PHASE_FILE are required");
  assert(/^\d{6}$/.test(code), "pairing code must be 6 digits");
  await mkdir(outDir, { recursive: true });
  const pageErrors = [];
  const browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({
    viewport: { width: 412, height: 915 },
    deviceScaleFactor: 3.5,
    isMobile: true,
    hasTouch: true,
    colorScheme: "dark",
    userAgent: "Mozilla/5.0 (Linux; Android 16; SM-S942B) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
    recordVideo: { dir: outDir, size: { width: 412, height: 915 } },
  });
  const page = await context.newPage();
  page.setDefaultTimeout(20000);
  page.on("pageerror", (error) => pageErrors.push(String(error)));
  try {
    await page.goto(`${base}/?code=${code}`, { waitUntil: "domcontentloaded" });
    await page.getByText("Server reachable").waitFor();
    const filled = await page.locator("#pair-code").inputValue();
    assert(filled === code, "the QR code was not filled in from ?code=");
    await page.locator("#device-name").fill("Galaxy S26");
    await shot(page, "mobile_e2e_pairing.png");
    await page.getByRole("button", { name: "Pair this phone" }).click();
    await page.getByRole("heading", { name: "Chats" }).waitFor();
    await page.getByRole("button", { name: /^Ada Voss/ }).waitFor();
    await page.getByRole("button", { name: /^Night shift/ }).waitFor();
    await page.waitForFunction(() => !document.querySelector(".banner")?.classList.contains("show"));
    await shot(page, "mobile_e2e_chats.png");

    // Agents lives under More in the 5-slot bottom bar.
    await page.getByRole("link", { name: "More" }).click();
    await page.getByRole("link", { name: "Agents" }).click();
    await page.getByRole("heading", { name: "Agents" }).waitFor();
    await page.getByText("Idle", { exact: true }).waitFor();
    await page.getByText("Offline", { exact: true }).waitFor();
    await shot(page, "mobile_e2e_agents.png");

    await page.getByRole("link", { name: "Chats" }).click();
    await page.getByRole("button", { name: /^Ada Voss/ }).click();
    await page.getByLabel("Message").waitFor();
    await page.getByRole("heading", { name: "Ada Voss" }).waitFor();
    const early = await page.locator(".transcript").innerText();
    assert(!early.includes("Note 1."), "the older page was already on screen");
    await page.locator(".transcript").evaluate((node) => {
      node.scrollTop = 0;
    });
    await page.getByText("Note 1.").waitFor();
    await page.locator(".transcript").evaluate((node) => {
      node.scrollTop = node.scrollHeight;
    });
    await page.waitForFunction(() => {
      const img = document.querySelector("img.attach-img");
      return Boolean(img && img.complete && img.naturalWidth > 0);
    });
    await shot(page, "mobile_e2e_chat.png");

    const sent = "Ship the night crop";
    await page.getByLabel("Message").fill(sent);
    await page.getByRole("button", { name: "Send" }).click();
    await page.waitForFunction((text) => {
      const rows = [...document.querySelectorAll(".msg")];
      const stream = rows.findIndex((row) => row.classList.contains("streaming"));
      const user = rows.findIndex((row) => row.classList.contains("user") && row.textContent.includes(text));
      const body = document.querySelector(".msg.streaming .bubble-body");
      return stream > user && user >= 0 && body && body.textContent.includes("Got it.");
    }, sent);
    await page.getByRole("button", { name: "Stop reply" }).waitFor();
    await shot(page, "mobile_e2e_streaming.png");
    await phase("streaming");
    await page.getByRole("button", { name: "Stop reply" }).click();
    await page.waitForFunction(() => !document.querySelector(".msg.streaming"));
    const afterStop = await page.locator(".transcript").innerText();
    assert(afterStop.includes("Got it."), "Stop dropped the text that had already streamed");
    assert(!afterStop.includes("cancelled"), "Stop was reported as an error instead of a finished partial");
    const copies = await page.locator(".msg.user").filter({ hasText: sent }).count();
    assert(copies === 1, `expected one outgoing bubble, saw ${copies}`);
    await shot(page, "mobile_e2e_stopped.png");
    await phase("stopped");

    await page.getByText("From the desktop").waitFor();
    await shot(page, "mobile_e2e_desktop_message.png");
    await phase("desktop_seen");

    await page.getByRole("button", { name: "Pair this phone" }).waitFor();
    await page.getByText("signed out").waitFor();
    await shot(page, "mobile_e2e_revoked.png");

    assert(pageErrors.length === 0, `page errors: ${pageErrors.join("\n")}`);
    const video = page.video();
    await context.close();
    if (video) await video.saveAs(path.join(outDir, "mobile_e2e_pair_stream_stop.webm"));
    await browser.close();
    console.log("live e2e ok");
  } catch (error) {
    await shot(page, "mobile_e2e_failure.png").catch(() => {});
    await context.close().catch(() => {});
    await browser.close().catch(() => {});
    throw error;
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
