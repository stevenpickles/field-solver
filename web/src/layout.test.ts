/**
 * Tests for the control-column drawer.
 *
 * The drawer's failure modes are all silent. A closed drawer left in the tab order
 * sends focus off the side of the screen with nothing visible to explain it; a
 * breakpoint crossing that forgets to clear the scroll lock leaves the whole page
 * frozen with no drawer on screen to close. Neither shows up in a screenshot, so
 * neither can be caught by looking at it -- which is the argument for testing this
 * and not the drawing it uncovers.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { beforeEach, describe, expect, it } from "vitest";
import {
  WIDE_BREAKPOINT_PX,
  installControlsDrawer,
  type DrawerElements,
  type MediaQueryLike,
} from "./layout";

/**
 * Stands in for `window.matchMedia`, with `set` to drive a breakpoint crossing.
 * Resizing a simulated browser would not fire a real media query anyway.
 */
class FakeMediaQuery implements MediaQueryLike {
  private readonly listeners = new Set<() => void>();

  constructor(public matches: boolean) {}

  addEventListener(_type: "change", listener: () => void): void {
    this.listeners.add(listener);
  }

  removeEventListener(_type: "change", listener: () => void): void {
    this.listeners.delete(listener);
  }

  /** Crosses the breakpoint and notifies, exactly as the browser would. */
  set(matches: boolean): void {
    this.matches = matches;
    for (const listener of this.listeners) listener();
  }

  get listenerCount(): number {
    return this.listeners.size;
  }
}

function buildDom(): DrawerElements & { field: HTMLInputElement } {
  document.body.innerHTML = `
    <button id="toggle"></button>
    <div id="backdrop"></div>
    <aside id="drawer"><button id="dismiss"></button><input id="field" /></aside>
  `;
  const pick = <T extends HTMLElement>(id: string): T =>
    document.querySelector<T>(`#${id}`)!;
  return {
    toggle: pick("toggle"),
    drawer: pick("drawer"),
    backdrop: pick("backdrop"),
    dismiss: pick("dismiss"),
    field: pick<HTMLInputElement>("field"),
  };
}

function pressEscape(): void {
  document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
}

describe("controls drawer, below the breakpoint", () => {
  let dom: ReturnType<typeof buildDom>;
  let media: FakeMediaQuery;

  beforeEach(() => {
    dom = buildDom();
    media = new FakeMediaQuery(false);
  });

  it("starts closed, so the drawing is what you see first", () => {
    const drawer = installControlsDrawer(dom, media);

    expect(drawer.isOpen).toBe(false);
    expect(dom.drawer.classList.contains("open")).toBe(false);
    expect(dom.backdrop.classList.contains("open")).toBe(false);
    expect(dom.toggle.getAttribute("aria-expanded")).toBe("false");
  });

  it("keeps a closed drawer out of the tab order", () => {
    installControlsDrawer(dom, media);

    // Without this the fields are still focusable while translated off-screen, so
    // tabbing walks focus into a panel the user cannot see.
    expect(dom.drawer.hasAttribute("inert")).toBe(true);
    expect(dom.drawer.getAttribute("aria-hidden")).toBe("true");
  });

  it("shows the drawer chrome, which is meaningless on a permanent sidebar", () => {
    installControlsDrawer(dom, media);

    expect(dom.toggle.hidden).toBe(false);
    expect(dom.dismiss.hidden).toBe(false);
  });

  it("opens on the toggle and locks the page behind it", () => {
    const drawer = installControlsDrawer(dom, media);
    dom.toggle.click();

    expect(drawer.isOpen).toBe(true);
    expect(dom.drawer.classList.contains("open")).toBe(true);
    expect(dom.backdrop.classList.contains("open")).toBe(true);
    expect(dom.toggle.getAttribute("aria-expanded")).toBe("true");
    expect(document.body.classList.contains("drawer-open")).toBe(true);
    expect(dom.drawer.hasAttribute("inert")).toBe(false);
  });

  it("moves focus into the drawer on open and back to the toggle on close", () => {
    installControlsDrawer(dom, media);

    dom.toggle.click();
    expect(document.activeElement).toBe(dom.dismiss);

    dom.dismiss.click();
    expect(document.activeElement).toBe(dom.toggle);
  });

  it.each([
    ["the backdrop", (dom: ReturnType<typeof buildDom>) => dom.backdrop.click()],
    ["the dismiss button", (dom: ReturnType<typeof buildDom>) => dom.dismiss.click()],
    ["Escape", () => pressEscape()],
    ["the toggle again", (dom: ReturnType<typeof buildDom>) => dom.toggle.click()],
  ])("closes on %s", (_label, close) => {
    const drawer = installControlsDrawer(dom, media);
    dom.toggle.click();
    expect(drawer.isOpen).toBe(true);

    close(dom);

    expect(drawer.isOpen).toBe(false);
    expect(dom.drawer.classList.contains("open")).toBe(false);
    expect(document.body.classList.contains("drawer-open")).toBe(false);
    expect(dom.drawer.hasAttribute("inert")).toBe(true);
  });
});

describe("controls drawer, above the breakpoint", () => {
  let dom: ReturnType<typeof buildDom>;
  let media: FakeMediaQuery;

  beforeEach(() => {
    dom = buildDom();
    media = new FakeMediaQuery(true);
  });

  it("hides the drawer chrome and leaves the sidebar reachable", () => {
    const drawer = installControlsDrawer(dom, media);

    expect(dom.toggle.hidden).toBe(true);
    expect(dom.dismiss.hidden).toBe(true);
    expect(dom.backdrop.classList.contains("open")).toBe(false);
    expect(drawer.isOpen).toBe(false);
    // The sidebar is genuinely on screen here, so marking it inert would make a
    // visible panel unusable.
    expect(dom.drawer.hasAttribute("inert")).toBe(false);
    expect(dom.drawer.getAttribute("aria-hidden")).toBe("false");
  });

  it("does not lock page scrolling when open() is called anyway", () => {
    const drawer = installControlsDrawer(dom, media);
    drawer.open();

    expect(drawer.isOpen).toBe(false);
    expect(document.body.classList.contains("drawer-open")).toBe(false);
  });

  it("ignores Escape, which belongs to whatever else is on screen", () => {
    installControlsDrawer(dom, media);
    pressEscape();

    expect(document.body.classList.contains("drawer-open")).toBe(false);
  });
});

describe("crossing the breakpoint", () => {
  it("releases the scroll lock when a narrow drawer becomes a wide sidebar", () => {
    const dom = buildDom();
    const media = new FakeMediaQuery(false);
    const drawer = installControlsDrawer(dom, media);

    dom.toggle.click();
    expect(document.body.classList.contains("drawer-open")).toBe(true);

    media.set(true);

    // The specific bug this guards: the drawer stops existing as an overlay, so
    // nothing is left on screen to close it, and the page stays frozen.
    expect(document.body.classList.contains("drawer-open")).toBe(false);
    expect(drawer.isOpen).toBe(false);
    expect(dom.toggle.hidden).toBe(true);
    expect(dom.drawer.hasAttribute("inert")).toBe(false);
  });

  it("comes back closed when a wide sidebar becomes a narrow drawer", () => {
    const dom = buildDom();
    const media = new FakeMediaQuery(true);
    const drawer = installControlsDrawer(dom, media);

    media.set(false);

    expect(drawer.isOpen).toBe(false);
    expect(dom.toggle.hidden).toBe(false);
    expect(dom.drawer.hasAttribute("inert")).toBe(true);
  });
});

describe("teardown", () => {
  it("detaches every listener", () => {
    const dom = buildDom();
    const media = new FakeMediaQuery(false);
    const drawer = installControlsDrawer(dom, media);

    drawer.destroy();
    dom.toggle.click();

    expect(media.listenerCount).toBe(0);
    expect(dom.drawer.classList.contains("open")).toBe(false);
  });
});

describe("the breakpoint", () => {
  it("is the same number in layout.ts and style.css", () => {
    // These have to agree. If the stylesheet switches to the drawer at a width the
    // script still calls wide, the drawer animates while the sidebar is also
    // visible, and the toggle stays hidden so it cannot be closed.
    // Read from disk rather than imported: vitest stubs CSS imports to an empty
    // string, which would make this assertion pass by finding nothing. vitest roots
    // at `web/`, and a wrong path throws here rather than quietly matching zero
    // breakpoints -- the `not.toHaveLength(0)` below is the second guard on that.
    const css = readFileSync(resolve(process.cwd(), "src/style.css"), "utf8");
    const breakpoints = [...css.matchAll(/max-width:\s*(\d+)px/g)].map((m) => Number(m[1]));

    expect(breakpoints).not.toHaveLength(0);
    for (const breakpoint of breakpoints) {
      expect(breakpoint).toBe(WIDE_BREAKPOINT_PX);
    }
  });
});
