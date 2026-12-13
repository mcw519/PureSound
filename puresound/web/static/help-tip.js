/* Help tips: a small "?" beside a label that explains it in plain words.
 *
 * Hover or keyboard focus shows the explanation; a click or tap keeps it open
 * until Escape, a press elsewhere or another tip.  The text also sits in a
 * hidden element that the button names as its description, so a screen
 * reader reads it with the button and the floating bubble is visual only.  A
 * score's tip can carry a scale: its range, where this value sits and which
 * end is better. */
(function (root) {
  "use strict";

  const t = (key, vars) => root.PureSoundI18n.t(key, vars);
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
  const SHOW_DELAY_MS = 120;
  const HIDE_DELAY_MS = 160;
  const MARGIN = 8;
  const GAP = 8;

  let count = 0;
  let bubble = null;
  let current = null;  // the button the open bubble explains
  let pinned = false;  // opened by a click or tap: stays until dismissed
  let showTimer = 0;
  let hideTimer = 0;
  let frame = 0;
  let placed = "";     // where the bubble was last placed, to skip unchanged frames

  /* Markup for a tip.  `name` is the label it explains: the bubble's title and
   * the button's name.  `key` finds the same tip again after a re-render.
   * `scale` is {min, max, value, ticks, better, unit, digits, signed}; a tick
   * is a number or [number, note]. */
  function tip(text, { name, key = "", scale = null }) {
    const id = `help-tip-${++count}`;
    const data = (key ? ` data-tip-key="${esc(key)}"` : "") + (scale ? ` data-tip-scale="${esc(JSON.stringify(scale))}"` : "");
    return `<button type="button" class="help-tip" aria-label="${esc(t("About {name}", { name }))}" aria-describedby="${id}" data-tip-title="${esc(name)}"${data}><span aria-hidden="true">?</span></button>`
      + `<span class="help-tip-text" id="${id}" hidden>${esc(text)}</span>`;
  }

  /* A label in running text followed by its tip.  The tip stays on the line
   * of the label's last word, which also keeps a word such as SI-SDR whole. */
  function labelled(label, text, options) {
    const at = label.lastIndexOf(" ") + 1;
    return `${esc(label.slice(0, at))}<span class="help-tip-glue">${esc(label.slice(at))}${tip(text, options)}</span>`;
  }

  function make(tag, className = "", text = "") {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text) element.textContent = text;
    return element;
  }

  function scaleNode({ min, max, value, ticks = [], better = "", unit = "", digits = 1, signed = false }) {
    const share = (v) => Math.min(Math.max((v - min) / (max - min), 0), 1);
    const node = make("div", "help-scale");
    const track = make("div", "help-scale-track");
    const labels = make("div", "help-scale-ticks");
    for (const entry of ticks) {
      const [at, note] = Array.isArray(entry) ? entry : [entry, ""];
      const left = `${share(at) * 100}%`;
      const mark = make("i");
      mark.style.left = left;
      track.append(mark);
      const label = make("span", share(at) === 0 ? "is-start" : share(at) === 1 ? "is-end" : "", String(at));
      label.style.left = left;
      if (note) {
        label.append(make("small", "", note));
        labels.classList.add("has-notes");
      }
      labels.append(label);
    }
    const foot = make("p", "help-scale-foot");
    if (Number.isFinite(value)) {
      const mark = make("b", value < min || value > max ? "help-scale-mark is-beyond" : "help-scale-mark");
      mark.style.left = `${share(value) * 100}%`;
      track.append(mark);
      const reading = make("span", "", `${t("This render")} `);
      reading.append(make("strong", "", `${signed && value > 0 ? "+" : ""}${value.toFixed(digits)}${unit ? ` ${unit}` : ""}`));
      foot.append(reading);
    }
    if (better) foot.append(make("span", "help-scale-better", better === "higher" ? t("Higher is better") : t("Lower is better")));
    node.append(track, labels, foot);
    return node;
  }

  function ensureBubble() {
    if (bubble) return bubble;
    bubble = make("div", "help-bubble");
    bubble.setAttribute("aria-hidden", "true");
    // The top layer keeps the bubble above an open dialog.
    if (typeof bubble.showPopover === "function") bubble.setAttribute("popover", "manual");
    else bubble.hidden = true;
    bubble.addEventListener("pointerenter", () => clearTimeout(hideTimer));
    bubble.addEventListener("pointerleave", (event) => {
      if (event.pointerType !== "touch" && !pinned) scheduleHide();
    });
    document.body.append(bubble);
    return bubble;
  }

  function fill(button) {
    const text = document.getElementById(button.getAttribute("aria-describedby"))?.textContent || "";
    const nodes = [];
    if (button.dataset.tipTitle) nodes.push(make("strong", "help-bubble-title", button.dataset.tipTitle));
    for (const paragraph of text.split("\n")) if (paragraph.trim()) nodes.push(make("p", "", paragraph.trim()));
    let scale = null;
    try { scale = button.dataset.tipScale ? JSON.parse(button.dataset.tipScale) : null; } catch { scale = null; }
    if (scale) nodes.push(scaleNode(scale));
    bubble.classList.toggle("has-scale", Boolean(scale));
    bubble.replaceChildren(...nodes);
    placed = "";
  }

  function show(button, pin = false) {
    clearTimeout(showTimer);
    clearTimeout(hideTimer);
    ensureBubble();
    pinned = pin || (pinned && current === button);
    const opening = !current;
    if (current !== button) {
      current?.classList.remove("is-open");
      current = button;
      fill(button);
    }
    button.classList.add("is-open");
    if (opening) {
      if (bubble.hasAttribute("popover")) {
        try { bubble.showPopover(); } catch { /* already open */ }
      } else {
        bubble.hidden = false;
      }
      frame = requestAnimationFrame(track);
    }
    place();
  }

  function hide() {
    clearTimeout(showTimer);
    clearTimeout(hideTimer);
    if (!current) return;
    current.classList.remove("is-open");
    current = null;
    pinned = false;
    cancelAnimationFrame(frame);
    if (bubble.hasAttribute("popover")) {
      try { bubble.hidePopover(); } catch { /* already closed */ }
    } else {
      bubble.hidden = true;
    }
  }

  function scheduleHide() {
    clearTimeout(hideTimer);
    hideTimer = setTimeout(hide, HIDE_DELAY_MS);
  }

  /* While open, the bubble stays with its button through scrolling, layout
   * changes and re-renders (which replace the button: move to its successor),
   * and closes once the button is gone or hidden, as when a drawer closes. */
  function track() {
    if (!current) return;
    if (!current.isConnected) {
      const key = current.dataset.tipKey;
      const next = key ? document.querySelector(`.help-tip[data-tip-key="${CSS.escape(key)}"]`) : null;
      if (!next) {
        hide();
        return;
      }
      current = next;
      next.classList.add("is-open");
      fill(next);
    }
    place();
    if (current) frame = requestAnimationFrame(track);
  }

  /* Above the button when it fits, which leaves the control under the label
   * uncovered; else below; never past the viewport's sides. */
  function place() {
    const rect = current.getBoundingClientRect();
    const view = document.documentElement;
    if (!rect.width || rect.bottom < 0 || rect.top > view.clientHeight || rect.right < 0 || rect.left > view.clientWidth
      || current.checkVisibility?.({ visibilityProperty: true }) === false) {
      hide();
      return;
    }
    const at = `${rect.left} ${rect.top} ${view.clientWidth} ${view.clientHeight}`;
    if (at === placed) return;
    placed = at;
    bubble.style.left = "0px";
    bubble.style.top = "0px";
    const width = bubble.offsetWidth;
    const height = bubble.offsetHeight;
    const middle = rect.left + rect.width / 2;
    const left = Math.max(MARGIN, Math.min(middle - 18, view.clientWidth - width - MARGIN));
    const below = rect.bottom + GAP;
    const above = rect.top - GAP - height;
    const top = above >= MARGIN ? above : below;
    bubble.dataset.side = top === below ? "below" : "above";
    bubble.style.left = `${Math.round(left)}px`;
    bubble.style.top = `${Math.round(top)}px`;
    bubble.style.setProperty("--caret", `${Math.round(Math.max(12, Math.min(middle - left, width - 12)))}px`);
  }

  const tipOf = (target) => (target instanceof Element ? target.closest(".help-tip") : null);

  document.addEventListener("pointerover", (event) => {
    if (event.pointerType === "touch") return;
    const button = tipOf(event.target);
    if (!button) return;
    clearTimeout(hideTimer);
    if (button === current) return;
    clearTimeout(showTimer);
    showTimer = setTimeout(() => show(button), current ? 0 : SHOW_DELAY_MS);
  });
  document.addEventListener("pointerout", (event) => {
    if (event.pointerType === "touch") return;
    const button = tipOf(event.target);
    if (!button || button.contains(event.relatedTarget)) return;
    clearTimeout(showTimer);
    if (button === current && !pinned) scheduleHide();
  });
  document.addEventListener("focusin", (event) => {
    const button = tipOf(event.target);
    if (button?.matches(":focus-visible")) show(button);
  });
  document.addEventListener("focusout", (event) => {
    if (tipOf(event.target) === current && !pinned) hide();
  });
  document.addEventListener("click", (event) => {
    const button = tipOf(event.target);
    if (!button) return;
    event.preventDefault();
    if (button === current && pinned) hide();
    else show(button, true);
  });
  root.addEventListener("pointerdown", (event) => {
    if (current && tipOf(event.target) !== current && !bubble.contains(event.target)) hide();
  }, true);
  // Escape closes the tip before anything around it, such as a drawer or a
  // dialog: the window's capture phase runs ahead of the page's own handlers.
  root.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !current) return;
    event.preventDefault();
    event.stopPropagation();
    hide();
  }, true);
  root.addEventListener("puresound:lang", hide);

  root.PureSoundHelpTip = { tip, labelled, hide };
})(window);
