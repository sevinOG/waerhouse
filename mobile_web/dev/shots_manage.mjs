import { spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../..");
const outDir = process.env.ARTIFACT_DIR || "/opt/cursor/artifacts";
const port = Number(process.env.MOCK_PORT || 8766);
const base = `http://127.0.0.1:${port}`;

function startMock() {
  const proc = spawn(
    "python3",
    ["mobile_web/dev/mock_server.py", "--port", String(port), "--chunk-ms", "400"],
    { cwd: root, stdio: ["ignore", "pipe", "pipe"] },
  );
  let log = "";
  proc.stdout.on("data", (chunk) => {
    log += chunk.toString();
  });
  proc.stderr.on("data", (chunk) => {
    log += chunk.toString();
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

async function main() {
  const mock = startMock();
  let browser;
  const pageErrors = [];
  try {
    await mock.ready;
    browser = await chromium.launch({ headless: true });
    const page = await browser.newPage({
      viewport: { width: 412, height: 915 },
      deviceScaleFactor: 2,
      isMobile: true,
      hasTouch: true,
      colorScheme: "dark",
      userAgent: "Mozilla/5.0 (Linux; Android 16; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
    });
    page.setDefaultTimeout(15000);
    page.on("pageerror", (error) => pageErrors.push(String(error)));

    await page.goto(base, { waitUntil: "domcontentloaded" });
    await page.getByText("Server reachable").waitFor();
    await page.locator("#pair-code").fill("123456");
    await page.locator("#device-name").fill("Pixel");
    await page.getByRole("button", { name: "Pair this phone" }).click();
    await page.getByRole("link", { name: "New chat" }).waitFor();

    await page.getByRole("link", { name: "New chat" }).click();
    await page.getByRole("heading", { name: "New chat" }).waitFor();
    await page.getByRole("radio", { name: /Ada Voss/ }).waitFor();
    await page.screenshot({ path: path.join(outDir, "new-chat.png") });

    await page.getByRole("tab", { name: "Room" }).click();
    await page.getByRole("button", { name: /Who replies/ }).click();
    await page.getByRole("option", { name: "All agents reply" }).click();
    await page.getByRole("button", { name: /All agents reply/ }).waitFor();
    await page.getByLabel("Room name").fill("Night desk");
    await page.getByRole("button", { name: "Open room" }).click();
    await page.getByLabel("Message").waitFor();
    const opened = new URL(page.url()).hash;
    if (!opened.startsWith("#/chat/")) throw new Error(`room did not open: ${opened}`);

    await page.goto(`${base}/#/chat/room-night`);
    await page.getByRole("button", { name: "Delete chat" }).waitFor();
    await page.getByRole("button", { name: "Delete chat" }).click();
    await page.getByRole("alertdialog").waitFor();
    await page.getByText("Delete chat Night shift and its messages?").waitFor();
    await page.screenshot({ path: path.join(outDir, "delete-confirm.png") });
    await page.getByRole("button", { name: "Cancel" }).click();
    await page.getByRole("alertdialog").waitFor({ state: "hidden" });

    await page.getByRole("button", { name: "Room", exact: true }).click();
    await page.getByRole("heading", { name: "Room" }).waitFor();
    await page.getByLabel("Room name").fill("Late shift");
    await page.getByRole("button", { name: "Rename" }).click();
    await page.waitForFunction(() => {
      const input = document.querySelector("#room-title");
      return input && input.value === "Late shift";
    });
    await page.getByRole("button", { name: /Add an agent/ }).click();
    await page.getByRole("option", { name: "Nia Cole" }).click();
    await page.getByRole("button", { name: "Add to room" }).click();
    await page.getByRole("button", { name: "Remove Nia Cole" }).waitFor();
    await page.getByRole("button", { name: "Remove Beck Ito" }).click();
    await page.getByText("Messages already here stay.").waitFor();
    await page.getByRole("button", { name: "Remove", exact: true }).click();
    await page.getByRole("button", { name: "Remove Beck Ito" }).waitFor({ state: "hidden" });
    await page.getByRole("button", { name: "Back" }).click();
    await page.getByText("The grade is too warm. I'm pulling it down.").waitFor();
    await page.getByRole("button", { name: "Back" }).click();
    await page.getByRole("button", { name: /Late shift/ }).waitFor();

    await page.goto(`${base}/#/agents/ada`);
    await page.getByRole("heading", { name: "Edit agent" }).waitFor();
    await page.locator("#agent-name").waitFor();
    await page.waitForFunction(() => document.querySelector("#agent-name")?.value === "Ada Voss");
    await page.locator("#agent-personality").waitFor();
    await page.getByText("Web search").waitFor();
    await page.screenshot({ path: path.join(outDir, "agent-edit.png"), fullPage: true });

    await page.getByRole("button", { name: /Provider/ }).click();
    await page.getByRole("listbox").waitFor();
    await page.getByRole("option", { name: "None" }).click();
    await page.getByRole("button", { name: /Provider\s+None/ }).waitFor();
    await page.getByRole("button", { name: /Provider/ }).click();
    await page.getByRole("option", { name: "xAI" }).click();
    await page.getByRole("button", { name: /Reply/ }).click();
    await page.getByRole("option", { name: "When @mentioned" }).click();
    await page.getByRole("button", { name: "Save agent" }).click();
    await page.getByText("Saved", { exact: true }).waitFor();
    await page.reload({ waitUntil: "domcontentloaded" });
    await page.getByRole("heading", { name: "Edit agent" }).waitFor();
    await page.waitForFunction(() => document.querySelector("#agent-name")?.value === "Ada Voss");
    await page.getByRole("button", { name: /When @mentioned/ }).waitFor();
    await page.getByRole("button", { name: /Provider\s+xAI/ }).waitFor();

    if (pageErrors.length) throw new Error(pageErrors.join("\n"));
    console.log("manage screens ok");
  } finally {
    if (browser) await browser.close();
    mock.proc.kill("SIGTERM");
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
