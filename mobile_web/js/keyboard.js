/** Size the app to the visual viewport so the composer sits on the keyboard.

`interactive-widget=resizes-content` and `dvh` do this when the browser honors them.
A WebView in immersive mode often does not, and reports the overlap on visualViewport
instead. Pinning the app to that height keeps the composer visible without also
padding by the same overlap (that would leave a gap).
*/

function positive(value) {
  const number = Math.round(Number(value) || 0);
  return number > 0 ? number : 0;
}

export function keyboardFrame(innerHeight, viewportHeight, offsetTop) {
  const inner = positive(innerHeight);
  const visible = positive(viewportHeight);
  const offset = positive(offsetTop);
  const appHeight = visible > 0 ? Math.min(visible, inner || visible) : inner;
  const uncovered = visible > 0 ? Math.max(0, inner - visible - offset) : 0;
  const shrunk = appHeight > 0 && appHeight + offset < inner - 1;
  return {
    appHeight,
    offset,
    kb: shrunk ? 0 : uncovered,
  };
}
