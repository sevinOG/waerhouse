import { keyboardFrame } from "../js/keyboard.js";

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

// Browser resized the layout viewport with the keyboard. No extra composer pad.
const resized = keyboardFrame(500, 500, 0);
assert(resized.appHeight === 500, "resized app height");
assert(resized.kb === 0, "resized keyboard pad");
assert(resized.offset === 0, "resized offset");

// Keyboard overlays. The app box shrinks to the visual viewport and does not pad again.
const overlay = keyboardFrame(800, 500, 0);
assert(overlay.appHeight === 500, "overlay app height");
assert(overlay.kb === 0, "overlay does not double-pad");

// Visual viewport is shifted (iOS). The app follows it.
const shifted = keyboardFrame(800, 480, 40);
assert(shifted.appHeight === 480, "shifted height");
assert(shifted.offset === 40, "shifted offset");
assert(shifted.kb === 0, "shifted pad");

// No visual viewport: fall back to the layout height.
const plain = keyboardFrame(700, 0, 0);
assert(plain.appHeight === 700, "fallback height");
assert(plain.kb === 0, "fallback pad");

console.log("keyboard frame ok");
