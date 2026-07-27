/**
 * Responsive shell for the control column.
 *
 * Above the breakpoint the controls are a permanent sidebar and this module does
 * almost nothing. Below it they become an overlay drawer, because the previous
 * behaviour -- collapsing the grid to one column while the controls kept
 * `position: sticky` and `max-height: 100vh` -- put a full-viewport-height wall of
 * form fields between the user and the drawing. The picture is the entire point of
 * this tool, so the picture gets the viewport and the controls come in over it.
 *
 * The logic lives here rather than in `main.ts` because it has real state (open,
 * closed, and which of those survives a breakpoint crossing) and is easy to get
 * subtly wrong in ways that are invisible until someone tabs into a hidden drawer.
 * The media query is injected rather than read from `window`, so the tests can drive
 * a breakpoint crossing directly instead of trying to resize a simulated browser.
 */

/**
 * The part of `MediaQueryList` this module uses.
 *
 * Narrower than the DOM type on purpose: it is the whole contract a caller has to
 * satisfy, and a test double implementing it is a few lines.
 */
export interface MediaQueryLike {
  matches: boolean;
  addEventListener(type: "change", listener: () => void): void;
  removeEventListener(type: "change", listener: () => void): void;
}

export interface DrawerElements {
  /** Opens the drawer. Only meaningful below the breakpoint. */
  toggle: HTMLElement;
  /** The control column itself. */
  drawer: HTMLElement;
  /** Click-catching scrim behind the open drawer. */
  backdrop: HTMLElement;
  /** Close button inside the drawer. */
  dismiss: HTMLElement;
  /** Gets `drawer-open` while the drawer is open, to lock background scrolling. */
  body?: HTMLElement;
}

export interface DrawerHandle {
  open(): void;
  close(): void;
  toggle(): void;
  readonly isOpen: boolean;
  /** Detaches every listener. Exists so tests can assert they are removed. */
  destroy(): void;
}

/** Marks the open state on the drawer, backdrop and toggle. */
const OPEN_CLASS = "open";

/** Set on `<body>` while the drawer is open, so the page behind cannot scroll. */
const BODY_OPEN_CLASS = "drawer-open";

export function installControlsDrawer(
  elements: DrawerElements,
  wide: MediaQueryLike,
): DrawerHandle {
  const { toggle, drawer, backdrop, dismiss } = elements;
  const body = elements.body ?? document.body;

  let open = false;

  /**
   * Push the current state onto the DOM.
   *
   * Written as one function over the whole state rather than as separate open and
   * close paths, so a breakpoint crossing and a click cannot disagree about what
   * the DOM should look like.
   */
  function apply(): void {
    // Above the breakpoint the controls are an ordinary sidebar: always present,
    // never inert, and the drawer chrome is meaningless.
    const isWide = wide.matches;
    const showing = open && !isWide;

    drawer.classList.toggle(OPEN_CLASS, showing);
    backdrop.classList.toggle(OPEN_CLASS, showing);
    toggle.classList.toggle(OPEN_CLASS, showing);
    body.classList.toggle(BODY_OPEN_CLASS, showing);

    toggle.setAttribute("aria-expanded", String(showing));
    toggle.hidden = isWide;
    dismiss.hidden = isWide;
    // The backdrop is driven by the `open` class alone. The stylesheet fades it and
    // makes it click-through when closed, so toggling `hidden` here as well would
    // only cancel the transition by routing it through `display: none`.

    // A closed drawer is off-screen but still in the document, so without this its
    // fields stay in the tab order and focus vanishes off the side of the screen.
    // Never applied above the breakpoint, where the sidebar is genuinely visible.
    drawer.toggleAttribute("inert", !isWide && !open);
    drawer.setAttribute("aria-hidden", String(!isWide && !open));
  }

  function setOpen(next: boolean): void {
    if (open === next) return;
    open = next;
    apply();

    if (open) {
      // Focus the first field so the drawer is immediately usable from the
      // keyboard; fall back to the drawer itself if it somehow has no controls.
      const target =
        drawer.querySelector<HTMLElement>(
          'input, select, button:not([hidden]), textarea, [tabindex]:not([tabindex="-1"])',
        ) ?? drawer;
      target.focus?.();
    } else if (!wide.matches) {
      // Returning focus to the toggle keeps keyboard users where they were. Only
      // when narrow -- above the breakpoint the toggle is hidden, and focusing a
      // hidden element strands focus.
      toggle.focus?.();
    }
  }

  const onToggle = (): void => setOpen(!open);
  const onDismiss = (): void => setOpen(false);
  const onBackdrop = (): void => setOpen(false);

  const onKeydown = (event: KeyboardEvent): void => {
    if (event.key === "Escape" && open && !wide.matches) {
      event.preventDefault();
      setOpen(false);
    }
  };

  /**
   * Crossing to a wide viewport with the drawer open would otherwise leave the
   * `drawer-open` scroll lock on the body and the state out of step with a sidebar
   * that is now permanently visible.
   */
  const onBreakpointChange = (): void => {
    if (wide.matches) open = false;
    apply();
  };

  toggle.addEventListener("click", onToggle);
  dismiss.addEventListener("click", onDismiss);
  backdrop.addEventListener("click", onBackdrop);
  document.addEventListener("keydown", onKeydown);
  wide.addEventListener("change", onBreakpointChange);

  apply();

  return {
    open: () => setOpen(true),
    close: () => setOpen(false),
    toggle: onToggle,
    get isOpen() {
      return open && !wide.matches;
    },
    destroy() {
      toggle.removeEventListener("click", onToggle);
      dismiss.removeEventListener("click", onDismiss);
      backdrop.removeEventListener("click", onBackdrop);
      document.removeEventListener("keydown", onKeydown);
      wide.removeEventListener("change", onBreakpointChange);
    },
  };
}

/**
 * The one place the breakpoint is written down as a number.
 *
 * The stylesheet has to know it too; `layout.test.ts` reads it back out of
 * `style.css` and fails if the two drift, since a mismatch produces a drawer that
 * animates while the sidebar is also visible.
 */
export const WIDE_BREAKPOINT_PX = 900;

/** `matchMedia` for the sidebar breakpoint. Separated so tests can substitute it. */
export function wideViewportQuery(): MediaQueryLike {
  return window.matchMedia(`(min-width: ${WIDE_BREAKPOINT_PX + 1}px)`);
}
