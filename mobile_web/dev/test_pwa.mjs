import { spawn } from "node:child_process";
import { mkdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { renderMarkdown } from "../js/markdown.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../..");
const outDir = process.env.ARTIFACT_DIR || path.join(here, "screenshots");
const port = Number(process.env.MOCK_PORT || 8765);
const base = `http://127.0.0.1:${port}`;

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

function checkMarkdown() {
  const raw = renderMarkdown('<img src=x onerror="alert(1)">');
  assert(!raw.includes("<img"), "raw html image was not stripped");
  assert(raw.includes("&lt;img"), "raw html was not escaped");
  const jsUrl = renderMarkdown("[click](javascript:alert(1))");
  assert(!/href="javascript:/i.test(jsUrl), "javascript URL became a link");
  const broken = renderMarkdown('[x](https://example.com/" onclick="alert(1))');
  assert(!broken.includes("<script"), "markup injection");
  const href = /href="([^"]*)"/.exec(broken);
  if (href) assert(!href[1].includes('"'), "href broke out of its quotes");
  const formatted = renderMarkdown("**bold** and `code`\n\n- one\n- two\n\n```\n<script>\n```\n\n[docs](https://example.com/a)");
  assert(formatted.includes("<strong>bold</strong>"), "bold");
  assert(formatted.includes("<code>code</code>"), "inline code");
  assert(formatted.includes("<li>one</li>"), "list");
  assert(formatted.includes('href="https://example.com/a"'), "https link");
  assert(!formatted.includes("<script>"), "fenced html was not escaped");
  assert(formatted.includes("&lt;script&gt;"), "fenced html missing");
  const partial = renderMarkdown("Got it.\n\n**Ada");
  assert(partial.includes("<strong>Ada</strong>"), "unclosed bold was left raw");
  assert(!partial.includes("**"), "emphasis marker leaked");
  const table = renderMarkdown("| Arg | Example |\n| --- | --- |\n| `path` | <script> |\n");
  assert(table.includes('<div class="table-scroll"><table>'), "table was not wrapped");
  assert(table.includes("<th>Arg</th>"), "table header");
  assert(table.includes("<code>path</code>"), "table cell markdown");
  assert(table.includes("&lt;script&gt;"), "table cell was not escaped");
  assert(!table.includes("<script>"), "table cell ran html");
}

function startMock() {
  const proc = spawn(
    "python3",
    ["mobile_web/dev/mock_server.py", "--port", String(port), "--chunk-ms", "400"],
    { cwd: root, stdio: ["ignore", "pipe", "pipe"] },
  );
  let log = "";
  proc.stdout.on("data", (chunk) => {
    log += chunk.toString();
    process.stdout.write(chunk);
  });
  proc.stderr.on("data", (chunk) => {
    log += chunk.toString();
    process.stderr.write(chunk);
  });
  const ready = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`mock did not start\n${log}`)), 10000);
    proc.stdout.on("data", () => {
      if (log.includes("Waerhouse mock")) {
        clearTimeout(timer);
        resolve();
      }
    });
    proc.on("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`mock exited ${code}\n${log}`));
    });
  });
  return { proc, ready };
}

async function shot(page, name) {
  const file = path.join(outDir, name);
  await page.screenshot({ path: file });
  console.log("screenshot", file);
}

async function main() {
  checkMarkdown();
  await mkdir(outDir, { recursive: true });
  const mock = startMock();
  let browser;
  const pageErrors = [];
  try {
    await mock.ready;
    browser = await chromium.launch({ headless: true });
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
    page.setDefaultTimeout(15000);
    page.on("pageerror", (error) => pageErrors.push(String(error)));

    await page.goto(base, { waitUntil: "domcontentloaded" });
    await page.getByText("Server reachable").waitFor();
    await page.locator("#pair-code").fill("123456");
    await page.locator("#device-name").fill("Galaxy S26");
    await page.waitForFunction(() => document.querySelector(".cell")?.textContent === "1");
    await shot(page, "screenshot_pairing.png");
    await page.getByRole("button", { name: "Pair this phone" }).click();
    await page.getByRole("button", { name: /Night shift/ }).waitFor();
    await page.waitForFunction(() => !document.querySelector(".banner")?.classList.contains("show"));
    await shot(page, "screenshot_chats.png");

    await page.getByRole("link", { name: "Agents" }).click();
    await page.getByRole("heading", { name: "Agents" }).waitFor();
    await page.getByText("Offline", { exact: true }).waitFor();
    await page.getByText("Thinking", { exact: true }).waitFor();
    await shot(page, "screenshot_agents.png");

    await page.getByRole("link", { name: "Settings" }).click();
    await page.getByRole("heading", { name: "Settings" }).waitFor();
    await page.getByRole("button", { name: "Unpair this phone" }).waitFor();
    await page.getByText("Galaxy S26").waitFor();
    await page.getByText("mock-1").waitFor();
    await shot(page, "screenshot_settings.png");

    await page.getByRole("link", { name: "Chats" }).click();
    await page.getByRole("heading", { name: "Chats" }).waitFor();
    await page.getByRole("button", { name: /^Ada Voss DM/ }).click();
    await page.getByLabel("Message").waitFor();
    await page.waitForFunction(() => {
      const img = document.querySelector("img.attach-img");
      return Boolean(img && img.complete && img.naturalWidth > 0);
    });
    await page.getByText("Holding the slate and the violet.").waitFor();
    await shot(page, "screenshot_chat.png");

    const early = await page.locator("body").innerText();
    assert(!early.includes("Note 1. The pass is flat."), "older page was present before scrolling");
    await page.locator(".transcript").evaluate((node) => {
      node.scrollTop = 0;
    });
    await page.getByText("Note 1. The pass is flat.").waitFor();
    await page.locator(".transcript").evaluate((node) => {
      node.scrollTop = node.scrollHeight;
    });

    const sent = "Ship the night crop";
    await page.getByLabel("Message").fill(sent);
    await page.getByRole("button", { name: "Send" }).click();
    await page.waitForFunction((text) => {
      const rows = [...document.querySelectorAll(".msg")];
      const stream = rows.findIndex((row) => row.classList.contains("streaming"));
      const user = rows.findIndex((row) => row.classList.contains("user") && row.textContent.includes(text));
      const body = document.querySelector(".msg.streaming .bubble-body");
      return stream > user && user >= 0 && body && body.textContent.trim().length > 8 && !body.textContent.includes("**");
    }, sent);
    const partial = await page.locator(".msg.streaming .bubble-body").innerText();
    assert(!partial.includes("Logged on the phone."), "reply finished before the mid-stream screenshot");
    await page.getByRole("button", { name: "Stop reply" }).waitFor();
    await shot(page, "screenshot_mid_stream.png");
    await page.getByText("Logged on the phone.").waitFor({ timeout: 20000 });
    await page.waitForFunction(() => !document.querySelector(".msg.streaming"));
    const copies = await page.locator(".msg.user").filter({ hasText: sent }).count();
    assert(copies === 1, `expected one outgoing bubble, saw ${copies}`);
    await shot(page, "screenshot_reply_done.png");

    await page.waitForFunction(async () => {
      const registration = await navigator.serviceWorker.getRegistration();
      return Boolean(registration && registration.active);
    });
    const cached = await page.evaluate(async () => {
      const names = await caches.keys();
      const paths = [];
      for (const name of names) {
        const cache = await caches.open(name);
        for (const request of await cache.keys()) paths.push(new URL(request.url).pathname);
      }
      return paths;
    });
    assert(!cached.some((item) => item.startsWith("/api/")), `API response was cached: ${cached.join(" ")}`);
    assert(cached.includes("/css/app.css"), `app shell was not cached: ${cached.join(" ")}`);
    assert(pageErrors.length === 0, `page errors: ${pageErrors.join("\n")}`);

    const video = page.video();
    await context.close();
    if (video) await video.saveAs(path.join(outDir, "waerhouse_pwa_pair_chat_stream.webm"));
    await browser.close();
    browser = null;
    console.log("pwa test ok");
  } finally {
    if (browser) await browser.close();
    mock.proc.kill("SIGTERM");
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
