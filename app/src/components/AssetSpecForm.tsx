import type { FormEvent } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { AssetSpec, ManualAssetSpec } from "@/lib/api";

interface AssetSpecFormProps {
  spec: AssetSpec | null;
  saving: boolean;
  onSave: (input: ManualAssetSpec) => void;
  onCancel: () => void;
}

const dimensions = [
  { field: "height_m", label: "Height (m)" },
  { field: "width_m", label: "Width (m)" },
  { field: "depth_m", label: "Depth (m)" },
] as const;

export function AssetSpecForm({ spec, saving, onSave, onCancel }: AssetSpecFormProps) {
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const number = (field: string) => {
      const value = form.get(field);
      return value ? Number(value) : undefined;
    };
    const description = String(form.get("description") ?? "").trim();
    onSave({
      description,
      style: String(form.get("style") ?? "").trim(),
      max_triangles: number("max_triangles"),
      texture_resolution: number("texture_resolution"),
      dimensions: {
        height_m: number("height_m"),
        width_m: number("width_m"),
        depth_m: number("depth_m"),
      },
    });
  }

  return (
    <form onSubmit={submit} className="space-y-3">
      <fieldset disabled={saving} className="min-w-0 space-y-3">
        <label className="block space-y-1 text-xs text-marble-dim">
          <span>Description</span>
          <textarea
            name="description"
            className="field text-xs"
            defaultValue={spec?.description}
            rows={5}
            required
            autoFocus
          />
        </label>
        <label className="block space-y-1 text-xs text-marble-dim">
          <span>Style</span>
          <Input name="style" defaultValue={spec?.visual.style} className="text-xs" />
        </label>
        <div className="grid grid-cols-2 gap-2">
          <label className="space-y-1 text-xs text-marble-dim">
            <span>Triangle budget</span>
            <Input name="max_triangles" type="number" min={1} max={4294967295}
              defaultValue={spec?.geometry.max_triangles} className="text-xs" />
          </label>
          <label className="space-y-1 text-xs text-marble-dim">
            <span>Texture size (px)</span>
            <Input name="texture_resolution" type="number" min={1} max={4294967295}
              placeholder="Default" defaultValue={spec?.textures.resolution} className="text-xs" />
          </label>
        </div>
        <div className="grid grid-cols-3 gap-2">
          {dimensions.map(({ field, label }) => (
            <label key={field} className="space-y-1 text-xs text-marble-dim">
              <span>{label}</span>
              <Input name={field} type="number" min={0} step="any"
                defaultValue={spec?.dimensions?.[field]} className="text-xs" />
            </label>
          ))}
        </div>
      </fieldset>
      <div className="flex flex-wrap justify-end gap-2">
        <Button type="button" size="sm" variant="secondary" disabled={saving} onClick={onCancel}>
          Cancel
        </Button>
        <Button type="submit" size="sm" disabled={saving}>
          {saving ? "Saving…" : "Save specification"}
        </Button>
      </div>
    </form>
  );
}
