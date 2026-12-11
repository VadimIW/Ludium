import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { CollisionInfo, CollisionMethod } from "@/lib/api";

interface CollisionPanelProps {
  disabled: boolean;
  running: boolean;
  /** Collision stored for the current version, or null */
  collision: CollisionInfo | null;
  showInViewer: boolean;
  onShowInViewer: (show: boolean) => void;
  onBuild: (method: CollisionMethod, maxHulls?: number) => void;
  onRemove: () => void;
}

const METHODS: { value: CollisionMethod; label: string }[] = [
  { value: "decomposed", label: "Convex parts (follows concave shapes)" },
  { value: "convex", label: "One convex hull" },
  { value: "box", label: "One box" },
];

export function CollisionPanel({
  disabled, running, collision, showInViewer, onShowInViewer, onBuild, onRemove,
}: CollisionPanelProps) {
  const [method, setMethod] = useState<CollisionMethod>("decomposed");
  const [maxHulls, setMaxHulls] = useState("8");
  const hullBudget = Number(maxHulls);
  const validBudget = method !== "decomposed"
    || (Number.isInteger(hullBudget) && hullBudget >= 1 && hullBudget <= 32);
  const note = typeof collision?.details.note === "string" ? collision.details.note : null;

  return (
    <section className="space-y-3 border-t border-white/[0.07] pt-4" aria-labelledby="collision-heading">
      <h4 id="collision-heading" className="text-xs font-semibold text-marble">Collision</h4>
      {collision ? (
        <div className="space-y-1 rounded border border-white/[0.07] bg-black/20 p-2 text-[11px] text-marble-dim">
          <div className="flex justify-between gap-2">
            <span>v{collision.version_number} · {METHODS.find((m) => m.value === collision.method)?.label ?? collision.method}</span>
            <span className="text-marble">
              {collision.hulls} hull{collision.hulls === 1 ? "" : "s"} · ≤ {Math.max(...collision.hull_vertices, 0)} vertices
            </span>
          </div>
          {note && <p>{note}</p>}
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={showInViewer} onChange={(event) => onShowInViewer(event.target.checked)} />
            <span>Show in the viewer</span>
          </label>
        </div>
      ) : (
        <p className="text-[11px] text-marble-dim">
          No collision for the current version. Export adds it as UCX_ meshes for Unreal, -convcolonly meshes for
          Godot, or a separate _collision file for Unity. Scale and optimize first: a new version needs its own collision.
        </p>
      )}
      <fieldset disabled={disabled || running} className="space-y-2">
        <label className="block space-y-1 text-[11px] text-marble-dim">
          <span>Shape</span>
          <select className="field text-xs" value={method}
            onChange={(event) => setMethod(event.target.value as CollisionMethod)}>
            {METHODS.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
          </select>
        </label>
        <div className="grid grid-cols-[minmax(0,1fr)_auto] items-end gap-2">
          <label className="space-y-1 text-[11px] text-marble-dim">
            <span>Maximum hulls</span>
            <Input type="number" min={1} max={32} step={1} value={maxHulls} disabled={method !== "decomposed"}
              onChange={(event) => setMaxHulls(event.target.value)} />
          </label>
          <Button size="sm" variant="secondary" disabled={!validBudget}
            onClick={() => onBuild(method, method === "decomposed" ? hullBudget : undefined)}>
            {running ? "Building…" : collision ? "Rebuild collision" : "Build collision"}
          </Button>
        </div>
        {collision && (
          <Button size="sm" variant="ghost" onClick={onRemove}>Remove collision</Button>
        )}
      </fieldset>
    </section>
  );
}
