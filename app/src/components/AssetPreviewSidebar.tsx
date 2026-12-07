import { useLayoutEffect, useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent, ReactNode } from "react";

const WIDTH_KEY = "ludium_asset_preview_width";
const DEFAULT_WIDTH = 380;
const MIN_PREVIEW_WIDTH = 320;
const MIN_GALLERY_WIDTH = 340;
const KEYBOARD_STEP = 24;

function readWidth() {
  try {
    const saved = Number(localStorage.getItem(WIDTH_KEY));
    if (Number.isFinite(saved) && saved > 0) return saved;
  } catch {
    // The width can still be changed for the current page.
  }
  return DEFAULT_WIDTH;
}

export function AssetPreviewSidebar({ children }: { children: ReactNode }) {
  const sidebarRef = useRef<HTMLDivElement>(null);
  const drag = useRef<{ pointerId: number; startX: number; startWidth: number; width: number } | null>(null);
  const [preferredWidth, setPreferredWidth] = useState(readWidth);
  const [dragWidth, setDragWidth] = useState<number | null>(null);
  const [workspaceWidth, setWorkspaceWidth] = useState(DEFAULT_WIDTH + MIN_GALLERY_WIDTH);

  useLayoutEffect(() => {
    const workspace = sidebarRef.current?.parentElement;
    if (!workspace) return;

    const measure = () => setWorkspaceWidth(workspace.clientWidth);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(workspace);
    return () => observer.disconnect();
  }, []);

  const availableWidth = Math.max(0, workspaceWidth);
  const minWidth = Math.min(MIN_PREVIEW_WIDTH, Math.floor(availableWidth / 2));
  const maxWidth = Math.max(minWidth, availableWidth - MIN_GALLERY_WIDTH);
  const clampWidth = (width: number) => Math.round(Math.max(minWidth, Math.min(maxWidth, width)));
  const width = clampWidth(dragWidth ?? preferredWidth);

  const saveWidth = (nextWidth: number) => {
    const clamped = clampWidth(nextWidth);
    setPreferredWidth(clamped);
    try {
      localStorage.setItem(WIDTH_KEY, String(clamped));
    } catch {
      // The current width still applies when storage is unavailable.
    }
  };

  const startResize = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || drag.current || minWidth === maxWidth) return;
    event.preventDefault();
    event.currentTarget.focus({ preventScroll: true });
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { pointerId: event.pointerId, startX: event.clientX, startWidth: width, width };
    setDragWidth(width);
  };

  const resize = (event: PointerEvent<HTMLDivElement>) => {
    const currentDrag = drag.current;
    if (!currentDrag || currentDrag.pointerId !== event.pointerId) return;
    currentDrag.width = clampWidth(currentDrag.startWidth + currentDrag.startX - event.clientX);
    setDragWidth(currentDrag.width);
  };

  const finishResize = (event: PointerEvent<HTMLDivElement>) => {
    const currentDrag = drag.current;
    if (!currentDrag || currentDrag.pointerId !== event.pointerId) return;
    drag.current = null;
    if (currentDrag.width !== currentDrag.startWidth) saveWidth(currentDrag.width);
    setDragWidth(null);
  };

  const resizeWithKeyboard = (event: KeyboardEvent<HTMLDivElement>) => {
    if (drag.current) return;
    const widths: Record<string, number> = {
      ArrowLeft: width + KEYBOARD_STEP,
      ArrowRight: width - KEYBOARD_STEP,
      Home: minWidth,
      End: maxWidth,
    };
    if (!Object.hasOwn(widths, event.key)) return;
    event.preventDefault();
    const nextWidth = clampWidth(widths[event.key]);
    if (nextWidth !== width) saveWidth(nextWidth);
  };

  return (
    <div ref={sidebarRef} className="relative flex h-full shrink-0" style={{ width }}>
      <div
        role="separator"
        tabIndex={0}
        aria-label="Resize asset preview"
        aria-controls="asset-preview-panel"
        aria-orientation="vertical"
        aria-valuemin={minWidth}
        aria-valuemax={maxWidth}
        aria-valuenow={width}
        title="Drag to resize"
        onPointerDown={startResize}
        onPointerMove={resize}
        onPointerUp={finishResize}
        onPointerCancel={finishResize}
        onLostPointerCapture={finishResize}
        onKeyDown={resizeWithKeyboard}
        className="group absolute inset-y-0 -left-1.5 z-10 flex w-3 cursor-col-resize touch-none items-center justify-center focus-visible:outline-none"
        data-resizing={dragWidth !== null ? "true" : undefined}
      >
        <span className="h-full w-px bg-transparent transition-colors group-hover:bg-gold/60 group-focus-visible:bg-gold group-data-[resizing=true]:bg-gold" />
      </div>
      <aside
        id="asset-preview-panel"
        className="flex min-w-0 flex-1 flex-col overflow-y-auto border-l border-white/[0.07] bg-obsidian-light"
      >
        {children}
      </aside>
    </div>
  );
}
