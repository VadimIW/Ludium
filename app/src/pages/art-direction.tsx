import { useState, useEffect, useCallback, useMemo } from "react";
import { useProjectStore } from "@/stores/project";
import { api, type ArtStyleGuide } from "@/lib/api";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Chip } from "@/components/ui/chip";
import { Button } from "@/components/ui/button";
import { PageHeader } from "@/components/roman/ornaments";
import { Input } from "@/components/ui/input";
import {
  Save,
  Check,
  RefreshCw,
  Image as ImageIcon,
  Plus,
  Trash2,
  ShieldAlert,
  ChevronDown,
} from "lucide-react";

interface ReferenceImage {
  id: string;
  title: string;
  tag: "Characters" | "Architecture" | "Weapons" | "Environment" | "Textures";
  url: string;
  notes: string;
}

const DEFAULT_REFERENCES: ReferenceImage[] = [];

export default function ArtDirection() {
  const currentProject = useProjectStore((s) => s.currentProject);

  const [styleGuide, setStyleGuide] = useState<ArtStyleGuide | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [saveSuccess, setSaveSuccess] = useState(false);
  const [activeRefTag, setActiveRefTag] = useState<string>("All");

  const [references, setReferences] = useState<ReferenceImage[]>(DEFAULT_REFERENCES);
  const [newRefTitle, setNewRefTitle] = useState("");
  const [newRefTag, setNewRefTag] = useState<ReferenceImage["tag"]>("Architecture");
  const [newRefUrl, setNewRefUrl] = useState("");
  const [newRefNotes, setNewRefNotes] = useState("");
  const [isAddingRef, setIsAddingRef] = useState(false);

  const [description, setDescription] = useState("");
  const [geometry, setGeometry] = useState("");
  const [textures, setTextures] = useState("");
  const [characters, setCharacters] = useState("");
  const [environment, setEnvironment] = useState("");
  const [avoid, setAvoid] = useState("");

  const loadStyle = useCallback(async (projectId: string) => {
    setIsLoading(true);
    try {
      const guide = await api.style.get(projectId);
      setStyleGuide(guide);
      setDescription(guide.style_description || "");
      setGeometry(guide.geometry || "");
      setTextures(guide.textures || "");
      setCharacters(guide.characters || "");
      setEnvironment(guide.environment || "");
      setAvoid(guide.avoid || "");
    } catch (e) {
      console.warn("Failed to load art style guide:", e);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (currentProject) {
      loadStyle(currentProject.id);
    }
  }, [currentProject, loadStyle]);

  const handleSave = async () => {
    if (!currentProject) return;
    setIsSaving(true);
    try {
      const updated = await api.style.update(currentProject.id, {
        style_description: description,
        geometry,
        textures,
        characters,
        environment,
        avoid,
      });
      setStyleGuide(updated);
      setSaveSuccess(true);
      setTimeout(() => setSaveSuccess(false), 2500);
    } catch (e) {
      console.warn("Save style guide failed:", e);
    } finally {
      setIsSaving(false);
    }
  };

  const handleAddReference = () => {
    if (!newRefTitle.trim()) return;
    const newRef: ReferenceImage = {
      id: `ref-${Date.now()}`,
      title: newRefTitle.trim(),
      tag: newRefTag,
      url: newRefUrl.trim() || "https://images.unsplash.com/photo-1552832230-c0197dd311b5?w=600&auto=format&fit=crop&q=80",
      notes: newRefNotes.trim() || "Reference image for art direction",
    };
    setReferences([newRef, ...references]);
    setNewRefTitle("");
    setNewRefUrl("");
    setNewRefNotes("");
    setIsAddingRef(false);
  };

  const handleRemoveReference = (id: string) => {
    setReferences(references.filter((r) => r.id !== id));
  };

  const filteredRefs = useMemo(
    () => (activeRefTag === "All" ? references : references.filter((r) => r.tag === activeRefTag)),
    [references, activeRefTag]
  );

  return (
    <div className="flex flex-1 flex-col overflow-y-auto">
      <PageHeader
        sticky
        title="Art Direction"
        subtitle="Visual identity, geometry, and texture rules inherited by asset specs and generation prompts."
        meta={
          <div className="flex flex-wrap items-center gap-1.5">
            {currentProject && <Chip>{currentProject.engine}</Chip>}
            {styleGuide?.updated_at && (
              <span className="text-xs text-stone">
                Saved {new Date(styleGuide.updated_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
              </span>
            )}
          </div>
        }
        actions={
          <>
            <Button
              variant="secondary"
              size="sm"
              disabled={isLoading}
              onClick={() => currentProject && loadStyle(currentProject.id)}
            >
              <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`} />
              Reload
            </Button>
            <Button variant="primary" size="sm" disabled={isSaving} onClick={handleSave}>
              {saveSuccess ? (
                <>
                  <Check className="h-3.5 w-3.5" />
                  Saved
                </>
              ) : (
                <>
                  <Save className={`h-3.5 w-3.5 ${isSaving ? "animate-spin" : ""}`} />
                  Save style guide
                </>
              )}
            </Button>
          </>
        }
      />

      <div className="mx-auto w-full max-w-6xl space-y-6 p-6">
        {/* Core Identity & Avoid */}
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
          <Card className="lg:col-span-2">
            <CardHeader className="border-b border-white/[0.06] pb-3">
              <CardTitle>Visual identity &amp; aesthetic direction</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3 pt-4">
              <p className="text-xs text-marble-dim">
                Artistic mood, setting, lighting tone, and palette guiding all prompts.
              </p>
              <textarea
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                rows={5}
                placeholder="Describe visual identity, lighting, color palette, architectural influences…"
                className="field resize-y leading-relaxed"
              />
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="mr-1 text-[11px] text-stone">Presets:</span>
                {["Classical Roman Imperial", "Dark Fantasy Gothic", "Brutalist Sci-Fi", "Cel-Shaded Mythic"].map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    onClick={() => setDescription((prev) => (prev ? `${prev} Accentuated with ${preset}.` : preset))}
                    className="rounded-md border border-white/[0.08] bg-obsidian px-2.5 py-1 text-[11px] text-marble-dim transition-colors hover:border-white/20 hover:text-marble"
                  >
                    + {preset}
                  </button>
                ))}
              </div>
            </CardContent>
          </Card>

          <Card className="flex flex-col border-crimson-light/20">
            <CardHeader className="border-b border-white/[0.06] pb-3">
              <div className="flex items-center gap-2">
                <ShieldAlert className="h-4 w-4 text-crimson-light" />
                <CardTitle className="text-crimson-light">Forbidden traits (Avoid)</CardTitle>
              </div>
            </CardHeader>
            <CardContent className="flex flex-1 flex-col space-y-3 pt-4">
              <p className="text-xs text-marble-dim">
                Appended automatically to negative prompts to suppress clashing styles and bad topology.
              </p>
              <textarea
                value={avoid}
                onChange={(e) => setAvoid(e.target.value)}
                rows={5}
                placeholder="e.g. flat low-poly shading, synthetic plastics, neon lines, anime proportions…"
                className="field flex-1 resize-y leading-relaxed"
              />
            </CardContent>
          </Card>
        </div>

        {/* 4 Asset Pillars */}
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
          {[
            {
              title: "Geometry standards & polycounts",
              tag: "Topology",
              hint: "Manifoldness, bevels, silhouette readability, and triangle budgets.",
              value: geometry,
              onChange: setGeometry,
            },
            {
              title: "Texture & material principles",
              tag: "PBR",
              hint: "Albedo/Roughness/Metallic/Normal layout, weathering, and resolution targets.",
              value: textures,
              onChange: setTextures,
            },
            {
              title: "Character silhouettes & attire",
              tag: "Characters",
              hint: "Proportions, armor/costume hierarchy, fabrics, and focal details.",
              value: characters,
              onChange: setCharacters,
            },
            {
              title: "Environment & architecture motifs",
              tag: "World",
              hint: "Architectural orders, masonry, modularity, foliage, and prop rhythm.",
              value: environment,
              onChange: setEnvironment,
            },
          ].map((pillar) => (
            <Card key={pillar.title}>
              <CardHeader className="flex flex-row items-center justify-between border-b border-white/[0.06] pb-3">
                <CardTitle>{pillar.title}</CardTitle>
                <span className="font-mono text-[11px] text-stone">{pillar.tag}</span>
              </CardHeader>
              <CardContent className="space-y-2.5 pt-4">
                <p className="text-xs text-marble-dim">{pillar.hint}</p>
                <textarea
                  value={pillar.value}
                  onChange={(e) => pillar.onChange(e.target.value)}
                  rows={4}
                  className="field resize-y leading-relaxed"
                />
              </CardContent>
            </Card>
          ))}
        </div>

        {/* Collapsible Session Moodboard (keeps unfinished feature out of the way by default) */}
        <details className="panel group overflow-hidden">
          <summary className="flex cursor-pointer list-none items-center justify-between px-5 py-3.5 text-sm font-medium text-marble transition-colors hover:bg-white/[0.02]">
            <span className="flex items-center gap-2">
              <ImageIcon className="h-4 w-4 text-stone" />
              Session moodboard ({references.length})
              <span className="text-xs font-normal text-stone">Temporary — not persisted yet</span>
            </span>
            <ChevronDown className="h-4 w-4 text-stone transition-transform group-open:rotate-180" />
          </summary>

          <div className="space-y-4 border-t border-white/[0.06] p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap gap-1 rounded-md border border-white/[0.08] bg-obsidian p-0.5">
                {["All", "Characters", "Architecture", "Weapons", "Environment", "Textures"].map((tag) => (
                  <button
                    key={tag}
                    type="button"
                    onClick={() => setActiveRefTag(tag)}
                    className={`rounded px-2.5 py-1 text-xs transition-colors ${
                      activeRefTag === tag
                        ? "bg-white/[0.1] font-medium text-marble"
                        : "text-marble-dim hover:text-marble"
                    }`}
                  >
                    {tag}
                  </button>
                ))}
              </div>
              <Button variant="secondary" size="sm" onClick={() => setIsAddingRef(!isAddingRef)}>
                <Plus className="h-3.5 w-3.5" /> Add reference
              </Button>
            </div>

            {isAddingRef && (
              <div className="space-y-3 rounded-md border border-white/10 bg-obsidian p-4">
                <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                  <div className="space-y-1">
                    <label className="text-xs font-medium text-marble-dim">Title</label>
                    <Input
                      placeholder="e.g. Imperial Forum Arch"
                      value={newRefTitle}
                      onChange={(e) => setNewRefTitle(e.target.value)}
                    />
                  </div>
                  <div className="space-y-1">
                    <label className="text-xs font-medium text-marble-dim">Category</label>
                    <select
                      value={newRefTag}
                      onChange={(e) => setNewRefTag(e.target.value as any)}
                      className="field h-9"
                    >
                      <option value="Characters">Characters</option>
                      <option value="Architecture">Architecture</option>
                      <option value="Weapons">Weapons</option>
                      <option value="Environment">Environment</option>
                      <option value="Textures">Textures</option>
                    </select>
                  </div>
                  <div className="space-y-1">
                    <label className="text-xs font-medium text-marble-dim">Image URL</label>
                    <Input
                      placeholder="https://..."
                      value={newRefUrl}
                      onChange={(e) => setNewRefUrl(e.target.value)}
                    />
                  </div>
                </div>
                <div className="space-y-1">
                  <label className="text-xs font-medium text-marble-dim">Notes</label>
                  <Input
                    placeholder="Materials, lighting, silhouette notes…"
                    value={newRefNotes}
                    onChange={(e) => setNewRefNotes(e.target.value)}
                  />
                </div>
                <div className="flex justify-end gap-2">
                  <Button variant="ghost" size="sm" onClick={() => setIsAddingRef(false)}>
                    Cancel
                  </Button>
                  <Button variant="primary" size="sm" onClick={handleAddReference} disabled={!newRefTitle.trim()}>
                    Add
                  </Button>
                </div>
              </div>
            )}

            {filteredRefs.length > 0 && (
              <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-3 lg:grid-cols-5">
                {filteredRefs.map((ref) => (
                  <div
                    key={ref.id}
                    className="group relative flex flex-col overflow-hidden rounded-md border border-white/[0.08] bg-obsidian"
                  >
                    <div className="relative aspect-[4/3] overflow-hidden bg-obsidian-lighter">
                      <img
                        src={ref.url}
                        alt={ref.title}
                        className="h-full w-full object-cover"
                        onError={(e) => {
                          (e.target as HTMLElement).style.display = "none";
                        }}
                      />
                      <button
                        type="button"
                        onClick={() => handleRemoveReference(ref.id)}
                        className="absolute right-1.5 top-1.5 rounded bg-obsidian/80 p-1 text-marble-dim opacity-0 transition-opacity hover:text-crimson-light group-hover:opacity-100"
                        title="Remove reference"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <div className="p-2.5">
                      <div className="truncate text-xs font-medium text-marble">{ref.title}</div>
                      <p className="mt-0.5 line-clamp-2 text-[11px] text-stone">{ref.notes}</p>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </details>
      </div>
    </div>
  );
}
