import { useState, useEffect, useCallback, useMemo } from "react";
import { useProjectStore } from "@/stores/project";
import { api, type ArtStyleGuide } from "@/lib/api";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Palette,
  Save,
  Check,
  RefreshCw,
  Image as ImageIcon,
  Plus,
  Trash2,
  ShieldAlert,
  Sliders,
  Eye,
  Layers,
  Box,
} from "lucide-react";

interface ReferenceImage {
  id: string;
  title: string;
  tag: "Characters" | "Architecture" | "Weapons" | "Environment" | "Textures";
  url: string;
  notes: string;
}

// Moodboard images are kept for this session only (not yet saved or used by generation)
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

  // Form Fields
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
    <div className="flex-1 flex flex-col h-full bg-obsidian text-marble overflow-y-auto">
      {/* Top Header */}
      <header className="p-8 border-b border-bronze/20 bg-obsidian-lighter shrink-0">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-3">
              <h1 className="text-3xl font-display font-bold text-gold tracking-wider">
                ART DIRECTION
              </h1>
              <Badge variant="online" className="font-mono text-xs">
                {currentProject?.stage?.toUpperCase() || "PROTOTYPE"}
              </Badge>
              <Badge variant="draft" className="font-mono text-xs border-bronze/40">
                {currentProject?.engine?.toUpperCase() || "GODOT"}
              </Badge>
              {styleGuide?.updated_at && (
                <span className="text-[11px] text-marble-dim/70 font-mono">
                  Synced: {new Date(styleGuide.updated_at).toLocaleDateString()}
                </span>
              )}
            </div>
            <p className="text-sm text-marble-dim mt-1">
              Visual standards, geometry rules, and prompt compiler constraints for local AI models
            </p>
          </div>

          <div className="flex items-center gap-3">
            <Button
              variant="secondary"
              size="sm"
              disabled={isLoading}
              onClick={() => currentProject && loadStyle(currentProject.id)}
              className="border-bronze/30 hover:border-gold/50"
            >
              <RefreshCw className={`h-4 w-4 mr-2 ${isLoading ? "animate-spin" : ""}`} />
              Reload
            </Button>
            <Button
              variant="primary"
              size="sm"
              disabled={isSaving}
              onClick={handleSave}
              className="bg-gold text-obsidian hover:bg-gold-light"
            >
              {saveSuccess ? (
                <>
                  <Check className="h-4 w-4 mr-2 text-obsidian" />
                  Saved!
                </>
              ) : (
                <>
                  <Save className={`h-4 w-4 mr-2 ${isSaving ? "animate-spin" : ""}`} />
                  Save Style Guide
                </>
              )}
            </Button>
          </div>
        </div>
      </header>

      {/* Main Content Grid */}
      <div className="p-8 space-y-8 flex-1 max-w-7xl mx-auto w-full">
        {/* Row 1: Core Style & Forbidden Traits Banner */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Main Visual Description (2 cols) */}
          <Card className="lg:col-span-2 bg-obsidian-light/40 border-bronze/30 shadow-lg">
            <CardHeader className="pb-3 border-b border-bronze/15">
              <div className="flex items-center gap-2">
                <Palette className="h-5 w-5 text-gold" />
                <CardTitle className="text-base font-bold uppercase tracking-wider text-marble">
                  Visual Identity & Aesthetic Direction
                </CardTitle>
              </div>
            </CardHeader>
            <CardContent className="p-6 space-y-4">
              <p className="text-xs text-marble-dim">
                High-level description of the artistic mood, historical context, lighting tone, and palette that guides all 3D generation prompts.
              </p>
              <textarea
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                rows={5}
                placeholder="Describe your game's visual identity, lighting, color tone, architectural influences..."
                className="w-full bg-obsidian border border-bronze/30 rounded-md p-4 text-sm font-sans focus:outline-none focus:border-gold resize-none leading-relaxed"
              />
              <div className="flex flex-wrap gap-2 pt-1">
                <span className="text-[11px] font-mono text-marble-dim/60 mr-1 self-center">Presets:</span>
                {["Classical Roman Imperial", "Dark Fantasy Gothic", "Brutalist Sci-Fi", "Cel-Shaded Mythic"].map((preset) => (
                  <button
                    key={preset}
                    onClick={() => setDescription((prev) => (prev ? `${prev} Accentuated with ${preset}.` : preset))}
                    className="text-[11px] px-2.5 py-1 rounded bg-obsidian border border-bronze/25 text-marble-dim hover:text-gold hover:border-gold/50 transition-colors"
                  >
                    + {preset}
                  </button>
                ))}
              </div>
            </CardContent>
          </Card>

          {/* Avoid / Negative Guidance (1 col) */}
          <Card className="bg-obsidian-light/40 border-crimson/30 shadow-lg flex flex-col">
            <CardHeader className="pb-3 border-b border-crimson/20 bg-crimson/5">
              <div className="flex items-center gap-2">
                <ShieldAlert className="h-5 w-5 text-crimson" />
                <CardTitle className="text-base font-bold uppercase tracking-wider text-crimson">
                  Forbidden Traits ("Avoid")
                </CardTitle>
              </div>
            </CardHeader>
            <CardContent className="p-6 space-y-4 flex-1 flex flex-col">
              <p className="text-xs text-marble-dim">
                Injected into negative prompts for local AI workers to strictly suppress anachronisms, bad topology, and clashing styles.
              </p>
              <textarea
                value={avoid}
                onChange={(e) => setAvoid(e.target.value)}
                rows={5}
                placeholder="e.g. low-poly flat shading, modern synthetic plastics, neon glow lines, anime proportions, floating unattached vertices..."
                className="w-full bg-obsidian border border-crimson/30 rounded-md p-4 text-sm font-sans focus:outline-none focus:border-crimson resize-none leading-relaxed flex-1"
              />
              <div className="text-[11px] font-mono text-crimson/80 flex items-center gap-1.5">
                <span className="h-1.5 w-1.5 rounded-full bg-crimson inline-block" />
                Appended automatically to every negative prompt
              </div>
            </CardContent>
          </Card>
        </div>

        {/* Row 2: 4 Pillars of Asset Specification */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* Geometry Rules */}
          <Card className="bg-obsidian-light/40 border-bronze/30">
            <CardHeader className="pb-3 border-b border-bronze/15">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Box className="h-5 w-5 text-gold" />
                  <CardTitle className="text-sm font-bold uppercase tracking-wider text-marble">
                    Geometry Standards & Polycounts
                  </CardTitle>
                </div>
                <span className="text-[11px] font-mono text-stone">Topology</span>
              </div>
            </CardHeader>
            <CardContent className="p-5 space-y-3">
              <p className="text-xs text-marble-dim">
                Requirements for manifoldness, edge bevels, silhouette readability, and polygon targets per category.
              </p>
              <textarea
                value={geometry}
                onChange={(e) => setGeometry(e.target.value)}
                rows={4}
                className="w-full bg-obsidian border border-bronze/30 rounded-md p-3 text-sm focus:outline-none focus:border-gold resize-none"
              />
            </CardContent>
          </Card>

          {/* Texture Principles */}
          <Card className="bg-obsidian-light/40 border-bronze/30">
            <CardHeader className="pb-3 border-b border-bronze/15">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Layers className="h-5 w-5 text-gold" />
                  <CardTitle className="text-sm font-bold uppercase tracking-wider text-marble">
                    Texture & Material Principles
                  </CardTitle>
                </div>
                <span className="text-[11px] font-mono text-stone">PBR Standards</span>
              </div>
            </CardHeader>
            <CardContent className="p-5 space-y-3">
              <p className="text-xs text-marble-dim">
                PBR map layout (Albedo, Roughness, Metallic, Normal, AO), surface weathering, edge scratches, and resolution budgets.
              </p>
              <textarea
                value={textures}
                onChange={(e) => setTextures(e.target.value)}
                rows={4}
                className="w-full bg-obsidian border border-bronze/30 rounded-md p-3 text-sm focus:outline-none focus:border-gold resize-none"
              />
            </CardContent>
          </Card>

          {/* Character Rules */}
          <Card className="bg-obsidian-light/40 border-bronze/30">
            <CardHeader className="pb-3 border-b border-bronze/15">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Sliders className="h-5 w-5 text-gold" />
                  <CardTitle className="text-sm font-bold uppercase tracking-wider text-marble">
                    Character Silhouettes & Armor
                  </CardTitle>
                </div>
                <span className="text-[11px] font-mono text-stone">Anatomy & Silhouettes</span>
              </div>
            </CardHeader>
            <CardContent className="p-5 space-y-3">
              <p className="text-xs text-marble-dim">
                Proportions, costume hierarchy, military ranks, fabrics, crests, and footwear rules for humanoids and creatures.
              </p>
              <textarea
                value={characters}
                onChange={(e) => setCharacters(e.target.value)}
                rows={4}
                className="w-full bg-obsidian border border-bronze/30 rounded-md p-3 text-sm focus:outline-none focus:border-gold resize-none"
              />
            </CardContent>
          </Card>

          {/* Environment Rules */}
          <Card className="bg-obsidian-light/40 border-bronze/30">
            <CardHeader className="pb-3 border-b border-bronze/15">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Eye className="h-5 w-5 text-gold" />
                  <CardTitle className="text-sm font-bold uppercase tracking-wider text-marble">
                    Environment & Architecture Motifs
                  </CardTitle>
                </div>
                <span className="text-[11px] font-mono text-stone">World Building</span>
              </div>
            </CardHeader>
            <CardContent className="p-5 space-y-3">
              <p className="text-xs text-marble-dim">
                Architectural orders (Doric/Corinthian), masonry styles, modularity, vegetation species, and plaza compositions.
              </p>
              <textarea
                value={environment}
                onChange={(e) => setEnvironment(e.target.value)}
                rows={4}
                className="w-full bg-obsidian border border-bronze/30 rounded-md p-3 text-sm focus:outline-none focus:border-gold resize-none"
              />
            </CardContent>
          </Card>
        </div>

        {/* Row 3: Reference Image Gallery */}
        <Card className="bg-obsidian-light/40 border-bronze/30 shadow-lg">
          <CardHeader className="p-6 border-b border-bronze/20 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div>
              <div className="flex items-center gap-2">
                <ImageIcon className="h-5 w-5 text-gold" />
                <CardTitle className="text-base font-bold uppercase tracking-wider text-marble">
                  Reference Visual Gallery ({filteredRefs.length})
                </CardTitle>
              </div>
              <p className="text-xs text-marble-dim mt-1">
                Session moodboard: not saved yet and not used by generation
              </p>
            </div>

            <div className="flex items-center gap-3">
              {/* Tag Filters */}
              <div className="flex bg-obsidian rounded border border-bronze/30 p-0.5">
                {["All", "Characters", "Architecture", "Weapons", "Environment", "Textures"].map((tag) => (
                  <button
                    key={tag}
                    onClick={() => setActiveRefTag(tag)}
                    className={`px-3 py-1 rounded text-xs font-semibold tracking-wider transition-colors ${
                      activeRefTag === tag
                        ? "bg-gold text-obsidian"
                        : "text-marble-dim hover:text-marble"
                    }`}
                  >
                    {tag.toUpperCase()}
                  </button>
                ))}
              </div>

              <Button
                variant="secondary"
                size="sm"
                onClick={() => setIsAddingRef(!isAddingRef)}
                className="border-gold/40 text-gold hover:bg-gold/10"
              >
                <Plus className="h-4 w-4 mr-1.5" />
                Add Reference
              </Button>
            </div>
          </CardHeader>

          <CardContent className="p-6 space-y-6">
            {/* Add Reference Collapsible Form */}
            {isAddingRef && (
              <div className="p-5 bg-obsidian border border-gold/40 rounded-lg space-y-4 animate-in fade-in">
                <h4 className="text-sm font-bold text-gold uppercase tracking-wider flex items-center gap-2">
                  <Plus className="h-4 w-4" /> Add Reference Image
                </h4>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold text-marble-dim uppercase">Title</label>
                    <Input
                      placeholder="e.g. Imperial Forum Arch"
                      value={newRefTitle}
                      onChange={(e) => setNewRefTitle(e.target.value)}
                      className="bg-obsidian-lighter border-bronze/30"
                    />
                  </div>
                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold text-marble-dim uppercase">Category Tag</label>
                    <select
                      value={newRefTag}
                      onChange={(e) => setNewRefTag(e.target.value as any)}
                      className="w-full h-10 px-3 rounded-md bg-obsidian-lighter border border-bronze/30 text-sm text-marble focus:outline-none focus:border-gold"
                    >
                      <option value="Characters">Characters</option>
                      <option value="Architecture">Architecture</option>
                      <option value="Weapons">Weapons</option>
                      <option value="Environment">Environment</option>
                      <option value="Textures">Textures</option>
                    </select>
                  </div>
                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold text-marble-dim uppercase">Image URL</label>
                    <Input
                      placeholder="https://..."
                      value={newRefUrl}
                      onChange={(e) => setNewRefUrl(e.target.value)}
                      className="bg-obsidian-lighter border-bronze/30"
                    />
                  </div>
                </div>
                <div className="space-y-1.5">
                  <label className="text-xs font-semibold text-marble-dim uppercase">Key Notes for Prompts</label>
                  <Input
                    placeholder="Specific design notes, materials, lighting details to extract..."
                    value={newRefNotes}
                    onChange={(e) => setNewRefNotes(e.target.value)}
                    className="bg-obsidian-lighter border-bronze/30"
                  />
                </div>
                <div className="flex justify-end gap-2 pt-2">
                  <Button variant="ghost" size="sm" onClick={() => setIsAddingRef(false)}>
                    Cancel
                  </Button>
                  <Button variant="primary" size="sm" onClick={handleAddReference} disabled={!newRefTitle.trim()}>
                    Save Reference
                  </Button>
                </div>
              </div>
            )}

            {/* Gallery Grid */}
            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-5">
              {filteredRefs.map((ref) => (
                <div
                  key={ref.id}
                  className="group relative bg-obsidian rounded-lg border border-bronze/25 overflow-hidden hover:border-gold/60 transition-all hover:shadow-[0_4px_16px_rgba(212,175,55,0.15)] flex flex-col"
                >
                  <div className="aspect-[4/3] bg-obsidian-lighter relative overflow-hidden">
                    <img
                      src={ref.url}
                      alt={ref.title}
                      className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-500"
                      onError={(e) => {
                        // Fallback image icon on broken URL
                        (e.target as HTMLElement).style.display = "none";
                      }}
                    />
                    <div className="absolute top-2 left-2">
                      <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-obsidian/85 text-gold border border-gold/40">
                        {ref.tag.toUpperCase()}
                      </span>
                    </div>
                    <button
                      onClick={() => handleRemoveReference(ref.id)}
                      className="absolute top-2 right-2 p-1.5 rounded bg-obsidian/80 text-marble-dim hover:text-crimson opacity-0 group-hover:opacity-100 transition-opacity"
                      title="Remove reference"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>

                  <div className="p-3 flex-1 flex flex-col justify-between">
                    <div>
                      <h4 className="text-xs font-bold text-marble truncate">{ref.title}</h4>
                      <p className="text-[11px] text-marble-dim/80 line-clamp-2 mt-1">{ref.notes}</p>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
