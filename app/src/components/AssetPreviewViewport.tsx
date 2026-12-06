import { useLayoutEffect, useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent, ReactNode } from "react";

const HEIGHT_KEY = "ludium_asset_preview_height";
const DEFAULT_HEIGHT = 360;
const MIN_HEIGHT = 240;

function readHeight() {
  try {
    const saved = Number(localStorage.getItem(HEIGHT_KEY));
    if (Number.isFinite(saved) && saved > 0) return saved;
  } catch {
    // Preview sizing still works if browser storage is unavailable.
  }
  return DEFAULT_HEIGHT;
}

export function AssetPreviewViewport({ children }: { children: ReactNode }) {
  const viewportRef = useRef<HTMLDivElement>(null);
  const drag = useRef<{ pointerId: number; startY: number; startHeight: number; height: number } | null>(null);
  const [preferredHeight, setPreferredHeight] = useState(readHeight);
  const [dragHeight, setDragHeight] = useState<number | null>(null);
  const [maxHeight, setMaxHeight] = useState(DEFAULT_HEIGHT);

  useLayoutEffect(() => {
    const sidebar = viewportRef.current?.parentElement;
    if (!sidebar) return;
    const measure = () => setMaxHeight(Math.max(MIN_HEIGHT, sidebar.clientHeight - 112));
    const observer = new ResizeObserver(measure);
    observer.observe(sidebar);
    measure();
    return () => observer.disconnect();
  }, []);

  const clamp = (height: number) => Math.round(Math.max(MIN_HEIGHT, Math.min(maxHeight, height)));
  const height = clamp(dragHeight ?? preferredHeight);

  const save = (next: number) => {
    setPreferredHeight(next);
    try { localStorage.setItem(HEIGHT_KEY, String(next)); } catch { /* per-session height still applies */ }
  };

  const start = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || drag.current || maxHeight === MIN_HEIGHT) return;
    event.preventDefault();
    event.currentTarget.focus({ preventScroll: true });
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { pointerId: event.pointerId, startY: event.clientY, startHeight: height, height };
    setDragHeight(height);
  };

  const move = (event: PointerEvent<HTMLDivElement>) => {
    const current = drag.current;
    if (!current || current.pointerId !== event.pointerId) return;
    current.height = clamp(current.startHeight + event.clientY - current.startY);
    setDragHeight(current.height);
  };

  const finish = (event: PointerEvent<HTMLDivElement>, commit: boolean) => {
    const current = drag.current;
    if (!current || current.pointerId !== event.pointerId) return;
    drag.current = null;
    if (commit && current.height !== current.startHeight) save(current.height);
    setDragHeight(null);
  };

  const step = (event: KeyboardEvent<HTMLDivElement>) => {
    if (drag.current) return;
    const heights: Record<string, number> = {
      ArrowDown: height + 24,
      ArrowUp: height - 24,
      Home: MIN_HEIGHT,
      End: maxHeight,
    };
    if (!Object.hasOwn(heights, event.key)) return;
    event.preventDefault();
    save(clamp(heights[event.key]));
  };

  return (
    <div ref={viewportRef} className="shrink-0">
      <div id="asset-model-viewport" className="relative w-full overflow-hidden bg-obsidian" style={{ height }}>
        {children}
      </div>
      <div
        role="separator"
        tabIndex={0}
        aria-label="Resize 3D viewport height"
        aria-controls="asset-model-viewport"
        aria-orientation="horizontal"
        aria-valuemin={MIN_HEIGHT}
        aria-valuemax={maxHeight}
        aria-valuenow={height}
        title="Drag to change the 3D viewport height"
        onPointerDown={start}
        onPointerMove={move}
        onPointerUp={(event) => finish(event, true)}
        onPointerCancel={(event) => finish(event, false)}
        onLostPointerCapture={(event) => finish(event, false)}
        onKeyDown={step}
        className="group flex h-4 cursor-row-resize touch-none items-center justify-center border-b border-white/10 bg-obsidian-light hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-gold/60"
      >
        <span className="h-1 w-12 rounded-full bg-white/25 group-hover:bg-gold/80" />
      </div>
    </div>
  );
}
