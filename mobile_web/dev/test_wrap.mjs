import { mkdir } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import { chromium } from "playwright";

const here = path.dirname(fileURLToPath(import.meta.url));
const fixture = pathToFileURL(path.join(here, "wrap_fixture.html")).href;
const outDir = process.env.ARTIFACT_DIR || path.join(here, "screenshots");
const phase = process.env.WRAP_PHASE || "after";
const expectFit = phase !== "before";

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

async function measure(page) {
  return page.evaluate(() => {
    const right = (node) => node.getBoundingClientRect().right;
    const bubble = document.querySelector(".msg.agent .bubble");
    const body = document.querySelector(".bubble-body");
    const pre = document.querySelector(".bubble pre");
    const code = document.querySelector(".bubble p code");
    const table = document.querySelector(".table-scroll");
    const img = document.querySelector(".bubble img");
    const past = (node) => right(node) - window.innerWidth;
    return {
      inner: window.innerWidth,
      doc: document.documentElement.scrollWidth,
      bubblePast: past(bubble),
      bodyOverflow: body.scrollWidth - body.clientWidth,
      prePast: past(pre),
      preOverflow: pre.scrollWidth - pre.clientWidth,
      codePast: past(code),
      tablePast: past(table),
      tableOverflow: table.scrollWidth - table.clientWidth,
      imgPast: past(img),
      imgWiderThanBubble: img.getBoundingClientRect().width - bubble.getBoundingClientRect().width,
    };
  });
}

const browser = await chromium.launch();
try {
  await mkdir(outDir, { recursive: true });
  for (const width of [360, 412]) {
    const context = await browser.newContext({
      viewport: { width, height: 915 },
      deviceScaleFactor: 2,
      isMobile: true,
      hasTouch: true,
      colorScheme: "dark",
    });
    const page = await context.newPage();
    await page.goto(fixture);
    await page.locator(".bubble pre").waitFor();
    const metrics = await measure(page);
    console.log(phase, width, JSON.stringify(metrics));
    await page.screenshot({ path: path.join(outDir, `wrap_${phase}_${width}.png`) });
    await page.locator(".bubble pre").scrollIntoViewIfNeeded();
    await page.screenshot({ path: path.join(outDir, `wrap_${phase}_${width}_code.png`) });
    if (expectFit) {
      assert(metrics.bubblePast <= 1, `${width}: bubble extends past the viewport (${metrics.bubblePast})`);
      assert(metrics.bodyOverflow <= 1, `${width}: bubble text does not wrap (${metrics.bodyOverflow})`);
      assert(metrics.prePast <= 1, `${width}: code block extends past the viewport`);
      assert(metrics.preOverflow > 8, `${width}: long code line should scroll inside the block`);
      assert(metrics.codePast <= 1, `${width}: inline code extends past the viewport`);
      assert(metrics.tablePast <= 1, `${width}: table extends past the viewport`);
      assert(metrics.tableOverflow > 8, `${width}: wide table should scroll inside the bubble`);
      assert(metrics.imgPast <= 1 && metrics.imgWiderThanBubble <= 1, `${width}: image is wider than the bubble`);
    } else {
      assert(
        metrics.bubblePast > 8 || metrics.bodyOverflow > 8 || metrics.codePast > 8,
        `${width}: expected the unfixed layout to overflow, saw ${JSON.stringify(metrics)}`,
      );
    }
    await context.close();
  }
  console.log(`wrap ${phase} ok`);
} finally {
  await browser.close();
}
