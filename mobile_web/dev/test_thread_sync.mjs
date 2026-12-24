/** The open thread picks up a stored reply at the same time the list preview does. */

import {
  state,
  bucket,
  upsertChat,
  upsertMessage,
  applyPreviewToThread,
  threadNeedsPreview,
} from "../js/state.js";

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

function reset() {
  state.chats = [];
  state.buckets = new Map();
  state.activeChatId = null;
}

function preview(text = "Hey! I'm doing great") {
  upsertChat({
    id: "room",
    title: "Main",
    kind: "room",
    last_message: {
      id: "reply",
      author: { kind: "agent", id: "gemma", name: "Gemma Flash" },
      text,
      ts: "2026-12-16T11:13:00Z",
    },
    updated_at: "2026-12-16T11:13:00Z",
  });
}

reset();
const box = bucket("room");
box.loaded = true;
box.items.push({
  id: "user",
  chat_id: "room",
  text: "Hey hows it going",
  ts: "2026-12-16T11:12:00Z",
  status: "done",
  author: { kind: "user", id: "user", name: "You" },
  seq: 1,
});
preview();
const missing = threadNeedsPreview("room");
assert(missing && missing.id === "reply", "preview reply was not offered to the thread");
assert(missing.chat_id === "room" && missing.status === "done", "preview reply was not a finished message");
assert(missing.text === "Hey! I'm doing great", "preview text was not the stored reply");
assert(applyPreviewToThread("room") === true, "thread did not take the stored reply");
assert(box.items.some((item) => item.id === "reply" && item.text.startsWith("Hey!")), "reply missing from the thread");
assert(threadNeedsPreview("room") === null, "thread still lagged the preview");
assert(applyPreviewToThread("room") === false, "the same reply was applied twice");

reset();
bucket("room").loaded = true;
upsertMessage({
  id: "reply",
  chat_id: "room",
  text: "Hey",
  ts: "2026-12-16T11:13:00Z",
  status: "streaming",
  author: { kind: "agent", id: "gemma", name: "Gemma Flash" },
});
preview("Hey! I'm doing great");
const caughtUp = threadNeedsPreview("room");
assert(caughtUp && caughtUp.status === "done", "a streaming bubble was not replaced by the stored reply");
assert(caughtUp.text === "Hey! I'm doing great", "the stored reply did not replace the partial stream");

console.log("thread sync ok");
