import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { AssetSpec, AssetVersionWithProvenance, MeshOptimization } from "@/lib/api";

interface MeshOptimizationPanelProps {
  disabled: boolean;
  running: MeshOptimization["operation"] | null;
  versions: AssetVersionWithProvenance[];
  currentVersionId?: string | null;
  spec: AssetSpec | null;
  onRun: (operation: MeshOptimization) => void;
}

export function MeshOptimizationPanel({
  disabled, running, versions, currentVersionId, spec, onRun,
}: MeshOptimizationPanelProps) {
  const [triangles, setTriangles] = useState("");
  const [bakeSize, setBakeSize] = useState("");
  const [sourceVersion, setSourceVersion] = useState("");
  const [maxSize, setMaxSize] = useState("512");
  const [appearance, setAppearance] = useState("");
  const [paintSize, setPaintSize] = useState<512 | 1024>(1024);

  const sourceVersions = versions.filter((version) => version.version_id !== currentVersionId);
  const sourceId = sourceVersions.some((version) => version.version_id === sourceVersion)
    ? sourceVersion
    : undefined;
  const targetTriangles = triangles ? Number(triangles) : undefined;
  const maxPixels = Number(maxSize);
  const validTriangles = targetTriangles === undefined
    || (Number.isInteger(targetTriangles) && targetTriangles >= 32 && targetTriangles <= 200000);
  const validMaxSize = Number.isInteger(maxPixels) && maxPixels >= 4 && maxPixels <= 8192;

  return (
    <section className="space-y-3 border-t border-white/[0.07] pt-4" aria-labelledby="mesh-optimization-heading">
      <h4 id="mesh-optimization-heading" className="text-xs font-semibold text-marble">Mesh and texture optimization</h4>
      <fieldset disabled={disabled || running !== null} className="space-y-3">
        <div className="space-y-2">
          <label className="block space-y-1 text-[11px] text-marble-dim">
            <span>Surface appearance</span>
            <Input value={appearance} maxLength={1600} placeholder="Use the asset spec and approved reference"
              onChange={(event) => setAppearance(event.target.value)} />
          </label>
          <div className="grid grid-cols-[minmax(0,1fr)_auto] items-end gap-2">
            <label className="space-y-1 text-[11px] text-marble-dim">
              <span>Base color texture (px)</span>
              <select className="field text-xs" value={paintSize}
                onChange={(event) => setPaintSize(event.target.value === "512" ? 512 : 1024)}>
                <option value="512">512</option><option value="1024">1024</option>
              </select>
            </label>
            <Button size="sm" variant="secondary" onClick={() => onRun({
              operation: "texture_with_flux", resolution: paintSize, prompt: appearance.trim() || undefined,
            })}>
              {running === "texture_with_flux" ? "Painting views…" : "Texture with FLUX"}
            </Button>
          </div>
        </div>
        <div className="grid grid-cols-[minmax(0,1fr)_auto] items-end gap-2">
          <label className="space-y-1 text-[11px] text-marble-dim">
            <span>Retopology target (triangles)</span>
            <Input type="number" min={32} max={200000} step={1} value={triangles}
              placeholder={String(spec?.geometry.max_triangles ?? 4000)}
              onChange={(event) => setTriangles(event.target.value)} />
          </label>
          <Button size="sm" variant="secondary" disabled={!validTriangles}
            onClick={() => onRun({ operation: "retopology", target_triangles: targetTriangles })}>
            {running === "retopology" ? "Rebuilding…" : "Rebuild mesh"}
          </Button>
        </div>
        <div className="space-y-2">
          <label className="block space-y-1 text-[11px] text-marble-dim">
            <span>High-poly bake source</span>
            <select className="field text-xs" value={sourceId ?? ""}
              onChange={(event) => setSourceVersion(event.target.value)}>
              <option value="">From version history</option>
              {sourceVersions.map((version) => (
                <option key={version.version_id} value={version.version_id}>
                  v{version.version_number} · {version.source ?? "Model"}
                </option>
              ))}
            </select>
          </label>
          <div className="grid grid-cols-[minmax(0,1fr)_auto] items-end gap-2">
            <label className="space-y-1 text-[11px] text-marble-dim">
              <span>Bake resolution (px)</span>
              <select className="field text-xs" value={bakeSize} onChange={(event) => setBakeSize(event.target.value)}>
                <option value="">Spec · {spec?.textures.resolution ?? 1024} px</option>
                {[64, 128, 256, 512, 1024, 2048, 4096].map((size) => (
                  <option key={size} value={size}>{size}</option>
                ))}
              </select>
            </label>
            <Button size="sm" variant="secondary" disabled={sourceVersions.length === 0}
              onClick={() => onRun({
                operation: "bake",
                source_version_id: sourceId,
                resolution: bakeSize ? Number(bakeSize) : undefined,
              })}>
              {running === "bake" ? "Baking…" : "Bake maps"}
            </Button>
          </div>
        </div>
        <div className="grid grid-cols-[minmax(0,1fr)_auto] items-end gap-2">
          <label className="space-y-1 text-[11px] text-marble-dim">
            <span>Maximum texture size (px)</span>
            <Input type="number" min={4} max={8192} step={1} value={maxSize}
              onChange={(event) => setMaxSize(event.target.value)} />
          </label>
          <Button size="sm" variant="secondary" disabled={!validMaxSize}
            onClick={() => onRun({ operation: "resize_textures", max_size: maxPixels })}>
            {running === "resize_textures" ? "Resizing…" : "Resize textures"}
          </Button>
        </div>
      </fieldset>
    </section>
  );
}
