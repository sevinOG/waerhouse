import { SchedulerClient, run_when_started } from "../waerhouse/schedule_client/js/schedule_client.mjs";

const url = process.argv[2];
const token = process.argv[3];
const client = new SchedulerClient(url, token, { clientId: "trade" });
await client.start();
const job = await client.schedule("chat", { discord_channel_id: "1" }, 0);
const result = await run_when_started(job, async () => "ok");
if (result !== "ok") {
  console.error("unexpected result", result);
  process.exit(1);
}
await client.close();
console.log("js client ok");
process.exit(0);
