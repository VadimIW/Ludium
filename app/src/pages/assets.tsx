import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Chip } from "@/components/ui/chip";
import { Input } from "@/components/ui/input";
import { Tabs } from "@/components/ui/tabs";
import { PageHero, EmptyState } from "@/components/roman/ornaments";
import { AssetArt } from "@/components/roman/AssetArt";
import {
  Sparkles,
  FolderPlus,
  Filter,
  Grid,
  Columns3,
  ChevronLeft,
  ChevronRight,
  Wrench,
  ShieldCheck,
  RefreshCw,
  Download,
  FolderSearch,
  GitBranch,
  Scissors,
  Layers,
  CheckCircle2,
  X,
  Share2,
  Landmark,
  Trees,
  UserRound,
  Amphora,
  Swords,
  Castle,
  Flame,
} from "lucide-react";
import { useState, useEffect, useCallback, useMemo } from "react";
import { useAssetStore } from "@/stores/asset";
import { useProjectStore } from "@/stores/project";
import { useGenerationStore } from "@/stores/generation";
import { LazyModelViewer3D } from "@/components/LazyModelViewer3D";
import { ReferencePanel } from "@/components/ReferencePanel";
import { HealthReportCard } from "@/components/HealthReportCard";
import { statusLabel } from "@/lib/utils";
import {
  api,
  type AssetHealthReport,
  type ExportAssetResult,
  type DecimateResult,
  type LodGenerationResult,
  type AssetVersionWithProvenance,
  type GameEngine,
  type AssetPlanItem,
  type AssetSpec,
  TERMINAL_JOB_STATUSES,
} from "@/lib/api";

export function Assets() {
  const currentProject = useProjectStore((s) => s.currentProject);
  const { assets, loadAssets, createAsset, updateAsset, selectedAsset, setSelectedAsset } = useAssetStore();
  const generateAsset = useGenerationStore((s) => s.generateAsset);
  const jobs = useGenerationStore((s) => s.jobs);
  const loadJobs = useGenerationStore((s) => s.loadJobs);

  const [activeCategory, setActiveCategory] = useState("all");
  const [statusFilter, setStatusFilter] = useState("all");
  const [sortBy, setSortBy] = useState<"recent" | "name">("recent");
  const [activeSidebarTab, setActiveSidebarTab] = useState("generate");
  const [searchQuery, setSearchQuery] = useState("");
  const [variationPrompt, setVariationPrompt] = useState("");
  const [variationSeed, setVariationSeed] = useState<number | undefined>(undefined);
  const [isGeneratingVersion, setIsGeneratingVersion] = useState(false);
  const [feedbackMessage, setFeedbackMessage] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<"grid" | "kanban">("grid");
  const [draggedAssetId, setDraggedAssetId] = useState<string | null>(null);

  // Raw model bytes (GLB) shown in the 3D viewer
  const [activeModel, setActiveModel] = useState<ArrayBuffer | null>(null);

  // Asset Scanner
  const [isScanning, setIsScanning] = useState(false);
  const [scanMessage, setScanMessage] = useState<string | null>(null);

  // Export to Engine
  const [isExportModalOpen, setIsExportModalOpen] = useState(false);
  const [exportEngine, setExportEngine] = useState<GameEngine>('Godot');
  const [exportFormat, setExportFormat] = useState('glb');
  const [exportDestDir, setExportDestDir] = useState('');
  const [isExporting, setIsExporting] = useState(false);
  const [exportResult, setExportResult] = useState<ExportAssetResult | null>(null);

  // Decimation & LODs
  const [decimateRatio, setDecimateRatio] = useState(0.5);
  const [isDecimating, setIsDecimating] = useState(false);
  const [decimateResult, setDecimateResult] = useState<DecimateResult | null>(null);
  const [isGeneratingLods, setIsGeneratingLods] = useState(false);
  const [lodResult, setLodResult] = useState<LodGenerationResult | null>(null);
  const [selectedLodLevel, setSelectedLodLevel] = useState<number>(0);

  // Asset Versions & Provenance
  const [versions, setVersions] = useState<AssetVersionWithProvenance[]>([]);
  const [isLoadingVersions, setIsLoadingVersions] = useState(false);

  // Approved reference images of the preview asset (what image-to-3D uses)
  const [approvedReferenceCount, setApprovedReferenceCount] = useState(0);

  // Asset planning from the GDD (LLM)
  const [isPlanOpen, setIsPlanOpen] = useState(false);
  const [isPlanning, setIsPlanning] = useState(false);
  const [planItems, setPlanItems] = useState<AssetPlanItem[]>([]);
  const [planSelected, setPlanSelected] = useState<Set<number>>(new Set());
  const [planError, setPlanError] = useState<string | null>(null);
  const [isApplyingPlan, setIsApplyingPlan] = useState(false);

  // Asset specification (source of truth for generation)
  const [spec, setSpec] = useState<AssetSpec | null>(null);
  const [specVersion, setSpecVersion] = useState(0);
  const [switchingVersionId, setSwitchingVersionId] = useState<string | null>(null);
  const [isWritingSpec, setIsWritingSpec] = useState(false);
  const [specError, setSpecError] = useState<string | null>(null);

  const [healthReport, setHealthReport] = useState<AssetHealthReport | null>(null);
  const [isInspecting, setIsInspecting] = useState(false);
  const [isRepairing, setIsRepairing] = useState(false);

  const handleInspect = useCallback(async (assetId: string) => {
    setIsInspecting(true);
    try {
      const rep = await api.doctor.inspectAsset(assetId);
      setHealthReport(rep);
    } catch (e) {
      console.warn("Inspect warning:", e);
    } finally {
      setIsInspecting(false);
    }
  }, []);

  const handleRepair = useCallback(async (assetId: string) => {
    setIsRepairing(true);
    try {
      const rep = await api.doctor.repairAsset(assetId);
      setHealthReport(rep);
      // The repaired mesh is a new current version
      const data = await api.assets.getModelData({ assetId });
      setActiveModel(data);
      setVersions(await api.assets.listVersions(assetId));
    } catch (e) {
      console.warn("Repair warning:", e);
    } finally {
      setIsRepairing(false);
    }
  }, []);

  const kanbanColumns = [
    { id: "planned", label: "Planned", statuses: ["Planned", "NeedsSpec"], targetStatus: "Planned" as const, color: "border-stone/40" },
    { id: "spec_ready", label: "Spec Ready", statuses: ["SpecReady"], targetStatus: "SpecReady" as const, color: "border-stone" },
    { id: "ready_to_generate", label: "Ready to Generate", statuses: ["ReadyToGenerate"], targetStatus: "ReadyToGenerate" as const, color: "border-midnight" },
    { id: "generating", label: "Generating", statuses: ["Generating"], targetStatus: "Generating" as const, color: "border-gold" },
    { id: "processing", label: "Processing", statuses: ["Processing", "Generated"], targetStatus: "Processing" as const, color: "border-bronze" },
    { id: "review", label: "In Review", statuses: ["Review"], targetStatus: "Review" as const, color: "border-crimson" },
    { id: "approved", label: "Approved", statuses: ["Approved"], targetStatus: "Approved" as const, color: "border-laurel" },
    { id: "exported", label: "Exported", statuses: ["Exported"], targetStatus: "Exported" as const, color: "border-gold/80" },
  ];

  const handleMoveStage = useCallback(
    async (asset: any, forward: boolean) => {
      const currentIdx = kanbanColumns.findIndex((col) =>
        col.statuses.some((s) => s.toLowerCase() === (asset.status || "").toLowerCase())
      );
      const safeIdx = currentIdx === -1 ? 0 : currentIdx;
      const nextIdx = forward ? safeIdx + 1 : safeIdx - 1;
      if (nextIdx >= 0 && nextIdx < kanbanColumns.length) {
        const nextStatus = kanbanColumns[nextIdx].targetStatus;
        try {
          await updateAsset(asset.id, { status: nextStatus });
        } catch (e) {
          console.warn("Move stage failed:", e);
        }
      }
    },
    [kanbanColumns, updateAsset]
  );

  const handleDropToStatus = useCallback(
    async (assetId: string, targetStatus: any) => {
      try {
        await updateAsset(assetId, { status: targetStatus });
      } catch (e) {
        console.warn("Drop stage update failed:", e);
      }
    },
    [updateAsset]
  );

  useEffect(() => {
    if (currentProject) {
      loadAssets(currentProject.id);
    }
  }, [currentProject, loadAssets]);

  const categories = [
    { id: "all", label: "All assets", icon: Landmark },
    { id: "environment", label: "Environment", icon: Trees },
    { id: "characters", label: "Characters", icon: UserRound },
    { id: "props", label: "Props", icon: Amphora },
    { id: "weapons", label: "Weapons", icon: Swords },
    { id: "architecture", label: "Architecture", icon: Columns3 },
    { id: "buildings", label: "Buildings", icon: Castle },
    { id: "vfx", label: "VFX", icon: Flame },
  ];

  const sidebarTabs = [
    { id: "generate", label: "Generate" },
    { id: "doctor", label: "Doctor" },
    { id: "versions", label: "Versions" },
  ];

  const matchesCategory = useCallback(
    (a: { category: string; asset_type: string }, cat: string) =>
      cat === "all" ||
      a.category.toLowerCase().includes(cat.slice(0, 5)) ||
      a.asset_type.toLowerCase().includes(cat.slice(0, 5)),
    []
  );
  const filteredAssets = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const list = assets.filter(
      (a) =>
        matchesCategory(a, activeCategory) &&
        (statusFilter === "all" || a.status === statusFilter) &&
        (!q || a.name.toLowerCase().includes(q) || a.style.toLowerCase().includes(q))
    );
    return [...list].sort((a, b) =>
      sortBy === "name" ? a.name.localeCompare(b.name) : b.updated_at.localeCompare(a.updated_at)
    );
  }, [assets, activeCategory, searchQuery, statusFilter, sortBy, matchesCategory]);

  const activePreviewAsset = selectedAsset || filteredAssets[0];

  useEffect(() => {
    if (activePreviewAsset) {
      setVariationPrompt(`An ornate ${activePreviewAsset.name}, classical high-detail bronze.`);
    }
  }, [activePreviewAsset?.id, activePreviewAsset?.name]);

  // Load Model 3D binary data into viewer
  useEffect(() => {
    let cancelled = false;
    if (activePreviewAsset?.id) {
      api.assets.getModelData({ assetId: activePreviewAsset.id })
        .then((data) => {
          if (!cancelled) setActiveModel(data);
        })
        .catch(() => {
          if (!cancelled) setActiveModel(null);
        });
    } else {
      setActiveModel(null);
    }
    return () => { cancelled = true; };
  }, [activePreviewAsset?.id]);

  // Load version history whenever preview asset changes
  const loadAssetVersions = useCallback(async (assetId: string) => {
    setIsLoadingVersions(true);
    try {
      const v = await api.assets.listVersions(assetId);
      setVersions(v);
    } catch (e) {
      console.warn("Failed to load asset versions:", e);
    } finally {
      setIsLoadingVersions(false);
    }
  }, []);

  useEffect(() => {
    if (activePreviewAsset?.id) {
      loadAssetVersions(activePreviewAsset.id);
    }
  }, [activePreviewAsset?.id, loadAssetVersions]);

  // Asset Scanner
  const handleScanProjectAssets = async () => {
    if (!currentProject) return;
    setIsScanning(true);
    setScanMessage(null);
    try {
      const imported = await api.assets.scanProjectAssets(currentProject.id);
      await loadAssets(currentProject.id);
      setScanMessage(`Scan complete: found and synchronized ${imported.length} 3D assets in project directory.`);
      setTimeout(() => setScanMessage(null), 5000);
    } catch (err: any) {
      setScanMessage(`Scan error: ${err.message || err}`);
    } finally {
      setIsScanning(false);
    }
  };

  // Export Asset to Game Engine
  const handleExportAsset = async () => {
    if (!activePreviewAsset) return;
    setIsExporting(true);
    setExportResult(null);
    try {
      const res = await api.assets.exportAsset(
        activePreviewAsset.id,
        exportEngine,
        exportFormat,
        exportDestDir ? exportDestDir : undefined
      );
      setExportResult(res);
      await updateAsset(activePreviewAsset.id, { status: 'Exported' });
    } catch (err: any) {
      alert(`Export failed: ${err.message || err}`);
    } finally {
      setIsExporting(false);
    }
  };

  // Decimate Mesh
  const handleDecimate = async () => {
    if (!activePreviewAsset) return;
    setIsDecimating(true);
    try {
      const res = await api.doctor.decimateAsset(activePreviewAsset.id, decimateRatio);
      setDecimateResult(res);
      const data = await api.assets.getModelData({ assetId: activePreviewAsset.id });
      if (data) setActiveModel(data);
      await loadAssetVersions(activePreviewAsset.id);
    } catch (err: any) {
      alert(`Decimation failed: ${err.message || err}`);
    } finally {
      setIsDecimating(false);
    }
  };

  // Generate LODs
  const handleGenerateLods = async () => {
    if (!activePreviewAsset) return;
    setIsGeneratingLods(true);
    try {
      const res = await api.doctor.generateLods(activePreviewAsset.id);
      setLodResult(res);
      setSelectedLodLevel(0);
    } catch (err: any) {
      alert(`LOD generation failed: ${err.message || err}`);
    } finally {
      setIsGeneratingLods(false);
    }
  };

  // Create Variation with Provenance
  const handleCreateVariation = async () => {
    if (!activePreviewAsset || !variationPrompt.trim()) return;
    setIsGeneratingVersion(true);
    setFeedbackMessage(null);
    try {
      const job = await api.assets.createVariation(
        activePreviewAsset.id,
        variationPrompt,
        variationSeed,
        "trellis"
      );
      setFeedbackMessage(`Variation job created: ${job.id.slice(0, 8)}... (${job.status})`);
      await loadAssetVersions(activePreviewAsset.id);
    } catch (err: any) {
      setFeedbackMessage(`Variation failed: ${err.message || err}`);
    } finally {
      setIsGeneratingVersion(false);
    }
  };

  const handleGenerateVersion = async () => {
    if (!activePreviewAsset || !currentProject) return;
    if (approvedReferenceCount === 0) {
      setFeedbackMessage("Approve a reference image first: TRELLIS generates 3D models from images.");
      return;
    }
    setIsGeneratingVersion(true);
    setFeedbackMessage(null);
    try {
      // No images: the backend uses the asset's approved references
      const job = await generateAsset({
        assetId: activePreviewAsset.id,
        projectId: currentProject.id,
        imagesBase64: [],
        seed: variationSeed,
      });
      setFeedbackMessage(`Generation queued (job ${job.id.slice(0, 8)}…). The model appears as a new version when it finishes.`);
    } catch (err: any) {
      setFeedbackMessage(`Failed: ${err.message || err}`);
    } finally {
      setIsGeneratingVersion(false);
    }
  };

  // Latest generation job of the asset in the preview (jobs are newest first)
  const activeAssetJob = useMemo(
    () => jobs.find((j) => j.asset_id === activePreviewAsset?.id && j.job_type === "Generate3D"),
    [jobs, activePreviewAsset?.id]
  );
  const anyJobActive = jobs.some((j) => !TERMINAL_JOB_STATUSES.includes(j.status));

  useEffect(() => {
    if (currentProject) loadJobs(currentProject.id);
  }, [currentProject, loadJobs]);

  // Follow running jobs; asset statuses change as the backend advances them
  useEffect(() => {
    if (!currentProject || !anyJobActive) return;
    const timer = setInterval(() => {
      if (document.hidden) return; // minimized / hidden window: refresh once visible again
      loadJobs(currentProject.id);
      loadAssets(currentProject.id);
    }, 3000);
    return () => clearInterval(timer);
  }, [currentProject, anyJobActive, loadJobs, loadAssets]);

  // When the preview asset's generation finishes, show the new model, versions and health
  const finishedJobId =
    activeAssetJob && TERMINAL_JOB_STATUSES.includes(activeAssetJob.status) ? activeAssetJob.id : null;
  useEffect(() => {
    if (!finishedJobId || !activeAssetJob || !activePreviewAsset) return;
    if (activeAssetJob.status === "Ready") {
      api.assets
        .getModelData({ assetId: activePreviewAsset.id })
        .then((data) => setActiveModel(data))
        .catch(() => setActiveModel(null));
      loadAssetVersions(activePreviewAsset.id);
      // The generation run already inspected (and repaired) the model and stored the report
      api.doctor
        .getLatestReport(activePreviewAsset.id)
        .then(setHealthReport)
        .catch(() => {});
    } else if (activeAssetJob.status === "Failed") {
      setFeedbackMessage(`Generation failed: ${activeAssetJob.error || "unknown error"}`);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [finishedJobId]);

  const handleCancelGeneration = async () => {
    if (!activeAssetJob || !currentProject) return;
    try {
      await useGenerationStore.getState().cancelJob(activeAssetJob.id, currentProject.id);
    } catch (err: any) {
      setFeedbackMessage(`Cancel failed: ${err.message || err}`);
    }
  };

  const handleCreateAsset = async () => {
    if (!currentProject) return;
    const name = window.prompt("Enter new asset name:")?.trim();
    if (!name) return;
    await createAsset(currentProject.id, name, "Prop", "Props");
  };

  const handleOpenPlan = async () => {
    if (!currentProject) return;
    setIsPlanOpen(true);
    setIsPlanning(true);
    setPlanError(null);
    setPlanItems([]);
    try {
      const items = await api.planner.planAssetsFromGdd(currentProject.id);
      setPlanItems(items);
      setPlanSelected(new Set(items.map((_, i) => i)));
    } catch (err: any) {
      setPlanError(err.message || String(err));
    } finally {
      setIsPlanning(false);
    }
  };

  const handleApplyPlan = async () => {
    if (!currentProject) return;
    setIsApplyingPlan(true);
    try {
      await api.planner.applyPlan(
        currentProject.id,
        planItems.filter((_, i) => planSelected.has(i))
      );
      await loadAssets(currentProject.id);
      setIsPlanOpen(false);
    } catch (err: any) {
      setPlanError(err.message || String(err));
    } finally {
      setIsApplyingPlan(false);
    }
  };

  useEffect(() => {
    setSpec(null);
    setSpecVersion(0);
    setSpecError(null);
    setHealthReport(null);
    if (!activePreviewAsset?.id) return;
    let cancelled = false;
    api.assets
      .getSpec(activePreviewAsset.id)
      .then((s) => {
        if (!cancelled) setSpec(s);
      })
      .catch(() => {});
    api.assets
      .listSpecRevisions(activePreviewAsset.id)
      .then((revs) => {
        if (!cancelled) setSpecVersion(revs.length ? revs[revs.length - 1].version : 0);
      })
      .catch(() => {});
    // LODs stored for the current version
    setLodResult(null);
    setSelectedLodLevel(0);
    const versionId = activePreviewAsset.current_version_id;
    if (versionId) {
      api.doctor
        .listLods(versionId)
        .then((lods) => {
          if (cancelled || lods.length === 0) return;
          setLodResult({
            asset_id: activePreviewAsset.id,
            version_id: versionId,
            lods: lods.map((l) => ({
              level: l.level,
              target_ratio: l.ratio,
              actual_faces: l.face_count,
              file_path: l.file_path,
            })),
          });
        })
        .catch(() => {});
    }
    // The last inspection of the current version, without running a new one
    api.doctor
      .getLatestReport(activePreviewAsset.id)
      .then((r) => {
        if (!cancelled && r) setHealthReport(r);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [activePreviewAsset?.id, activePreviewAsset?.current_version_id]);

  const handleWriteSpec = async () => {
    if (!activePreviewAsset || !currentProject) return;
    setIsWritingSpec(true);
    setSpecError(null);
    try {
      const written = await api.planner.generateAssetSpec({
        projectId: currentProject.id,
        assetId: activePreviewAsset.id,
        title: activePreviewAsset.name,
        category: activePreviewAsset.category,
      });
      setSpec(written);
      setSpecVersion((v) => v + 1);
      await loadAssets(currentProject.id);
    } catch (err: any) {
      setSpecError(err.message || String(err));
    } finally {
      setIsWritingSpec(false);
    }
  };

  return (
    <div className="flex h-full overflow-hidden text-marble">
      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col overflow-y-auto">
        <div className="space-y-4 px-6 pt-6">
          <PageHero
            eyebrow="Asset Studio"
            title="Build legendary worlds"
            subtitle="Plan assets from the design, generate them from reference images, inspect, version and ship them to your engine."
            actions={
              <>
                <Button variant="primary" onClick={handleOpenPlan} disabled={!currentProject}>
                  <Sparkles className="h-4 w-4" />
                  Plan from GDD
                </Button>
                <Button variant="secondary" onClick={handleCreateAsset} disabled={!currentProject}>
                  <FolderPlus className="h-4 w-4 text-gold" />
                  New asset
                </Button>
                <Button
                  variant="secondary"
                  onClick={handleScanProjectAssets}
                  disabled={isScanning}
                  title="Scan the game project for .glb, .gltf, .fbx and .obj models"
                >
                  <FolderSearch className={`h-4 w-4 text-gold ${isScanning ? "animate-spin" : ""}`} />
                  {isScanning ? "Scanning…" : "Import from project"}
                </Button>
              </>
            }
          />

          <div className="flex flex-wrap gap-2">
            {categories.map((c) => {
              const Icon = c.icon;
              const active = activeCategory === c.id;
              const count = assets.filter((a) => matchesCategory(a, c.id)).length;
              return (
                <button
                  key={c.id}
                  onClick={() => setActiveCategory(c.id)}
                  className={`flex items-center gap-2 rounded-sm border px-3 py-2 text-xs uppercase tracking-[0.14em] font-display transition-colors ${
                    active
                      ? "border-gold/50 bg-gradient-to-b from-crimson to-burgundy text-marble"
                      : "border-bronze/25 bg-obsidian/50 text-marble-dim hover:border-gold/40 hover:text-marble"
                  }`}
                >
                  <Icon className={`h-4 w-4 ${active ? "text-gold-light" : "text-gold/70"}`} strokeWidth={1.6} />
                  {c.label}
                  <span className={active ? "text-gold-light" : "text-stone"}>{count}</span>
                </button>
              );
            })}
          </div>

          {scanMessage && (
            <div className="flex items-center justify-between rounded-sm border border-gold/40 bg-obsidian/70 px-3 py-2 text-xs text-gold-light">
              <span>{scanMessage}</span>
              <button onClick={() => setScanMessage(null)} className="text-marble-dim hover:text-marble">
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 px-6 py-4">
          <div className="flex flex-1 flex-wrap items-center gap-3">
            <div className="w-56">
              <Input
                isSearch
                placeholder="Search by name or style…"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
            </div>
            <label className="flex items-center gap-2 text-xs text-marble-dim">
              <Filter className="h-3.5 w-3.5 text-gold/70" />
              <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)} className="field h-10 w-40 py-0">
                <option value="all">All statuses</option>
                {["Planned", "SpecReady", "Generating", "Processing", "Review", "Approved", "Exported"].map((st) => (
                  <option key={st} value={st}>{st}</option>
                ))}
              </select>
            </label>
            <select value={sortBy} onChange={(e) => setSortBy(e.target.value as "recent" | "name")} className="field h-10 w-44 py-0">
              <option value="recent">Recently updated</option>
              <option value="name">Name A–Z</option>
            </select>
          </div>
          <div className="flex items-center gap-4">
            <span className="engraved text-[10px] text-marble-dim">
              {filteredAssets.length} of {assets.length} assets
            </span>
            <div className="flex rounded-sm border border-bronze/30 bg-obsidian/70">
              <button
                onClick={() => setViewMode("grid")}
                className={`p-2 transition-colors ${viewMode === "grid" ? "bg-gold/10 text-gold" : "text-marble-dim hover:text-marble"}`}
                title="Grid view"
              >
                <Grid className="h-4 w-4" />
              </button>
              <button
                onClick={() => setViewMode("kanban")}
                className={`p-2 transition-colors ${viewMode === "kanban" ? "bg-gold/10 text-gold" : "text-marble-dim hover:text-marble"}`}
                title="Pipeline board"
              >
                <Columns3 className="h-4 w-4" />
              </button>
            </div>
          </div>
        </div>

        {viewMode === "grid" ? (
          <div className="flex-1 overflow-y-auto p-6">
            {filteredAssets.length === 0 ? (
              <EmptyState
                title={assets.length ? "No asset matches these filters" : "The registry is empty"}
                hint={assets.length ? "Clear the search or pick another category." : "Plan assets from the GDD, add one by hand, or import the models already in your game project."}
                action={!assets.length && currentProject ? <Button onClick={handleOpenPlan}><Sparkles className="h-4 w-4" />Plan from GDD</Button> : undefined}
              />
            ) : (
            <div className="grid grid-cols-2 gap-4 lg:grid-cols-3 2xl:grid-cols-4">
              {filteredAssets.map((asset, i) => {
                const isSelected = activePreviewAsset?.id === asset.id;
                return (
                  <button
                    key={asset.id}
                    type="button"
                    onClick={() => setSelectedAsset(asset as any)}
                    className={`group relative overflow-hidden rounded-md border bg-obsidian-light text-left transition-all animate-fade-up hover:-translate-y-0.5 ${
                      isSelected
                        ? "border-gold/80 shadow-[0_0_0_1px_rgba(212,175,55,0.4),0_14px_34px_-14px_rgba(212,175,55,0.45)]"
                        : "border-gold/15 hover:border-gold/45"
                    }`}
                    style={{ animationDelay: `${Math.min(i, 12) * 30}ms` }}
                  >
                    <AssetArt category={asset.category} className="aspect-[4/3] transition-transform duration-500 group-hover:scale-[1.03]" />
                    <div className="absolute left-2 top-2">
                      <Badge variant={asset.status} className="bg-obsidian/80 backdrop-blur-sm">{statusLabel(asset.status)}</Badge>
                    </div>
                    {isSelected && (
                      <div className="absolute right-2 top-2 grid h-6 w-6 place-items-center rounded-full border border-gold/70 bg-obsidian/80">
                        <CheckCircle2 className="h-3.5 w-3.5 text-gold" />
                      </div>
                    )}
                    <div className="space-y-1 p-3">
                      <div className="truncate font-display text-sm font-semibold text-marble">{asset.name}</div>
                      <div className="flex items-center justify-between gap-2 text-[11px] text-marble-dim">
                        <span className="truncate">{asset.category} · {asset.asset_type}</span>
                        {asset.reusable && <span className="shrink-0 text-gold/80">Reusable</span>}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
            )}
          </div>
        ) : (
          /* Kanban Board View */
          <div className="flex-1 overflow-x-auto overflow-y-hidden p-6">
            <div className="flex gap-4 h-full min-w-max pb-2">
              {kanbanColumns.map((col, colIdx) => {
                const colAssets = filteredAssets.filter((a) =>
                  col.statuses.some((s) => s.toLowerCase() === (a.status || "").toLowerCase())
                );
                return (
                  <div
                    key={col.id}
                    onDragOver={(e) => {
                      e.preventDefault();
                      e.dataTransfer.dropEffect = "move";
                    }}
                    onDrop={(e) => {
                      e.preventDefault();
                      const assetId = e.dataTransfer.getData("text/plain") || draggedAssetId;
                      if (assetId) {
                        handleDropToStatus(assetId, col.targetStatus);
                        setDraggedAssetId(null);
                      }
                    }}
                    className={`panel w-72 flex flex-col border-t-2 ${col.color} p-3 h-full`}
                  >
                    {/* Column Header */}
                    <div className="flex items-center justify-between pb-3 border-b border-bronze/15 mb-3 px-1">
                      <span className="engraved text-[10px] text-marble">
                        {col.label}
                      </span>
                      <span className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-obsidian-lighter text-gold border border-bronze/30">
                        {colAssets.length}
                      </span>
                    </div>

                    {/* Column Content */}
                    <div className="flex-1 overflow-y-auto space-y-3 pr-1">
                      {colAssets.length === 0 ? (
                        <div className="h-32 border border-dashed border-bronze/20 rounded flex items-center justify-center text-xs text-marble-dim/50 font-mono">
                          Drop assets here
                        </div>
                      ) : (
                        colAssets.map((asset) => {
                          const isSelected = activePreviewAsset?.id === asset.id;
                          return (
                            <div
                              key={asset.id}
                              draggable
                              onDragStart={(e) => {
                                e.dataTransfer.setData("text/plain", asset.id);
                                setDraggedAssetId(asset.id);
                              }}
                              onDragEnd={() => setDraggedAssetId(null)}
                              onClick={() => setSelectedAsset(asset as any)}
                              className={`p-3 rounded bg-obsidian border transition-all cursor-grab active:cursor-grabbing hover:border-gold/60 ${
                                isSelected ? "border-gold shadow-[0_0_8px_rgba(212,175,55,0.3)] bg-obsidian-lighter" : "border-bronze/25"
                              }`}
                            >
                              <div className="flex items-start justify-between gap-2 mb-2">
                                <h4 className="text-sm font-medium text-marble line-clamp-2">{asset.name}</h4>
                                <span className="text-[10px] text-stone font-mono shrink-0">
                                  #{asset.id.slice(0, 4)}
                                </span>
                              </div>

                              <div className="flex items-center justify-between mt-3 pt-2 border-t border-bronze/15">
                                <Chip
                                  type={
                                    asset.category === "Environment"
                                      ? "environment"
                                      : asset.category === "Characters"
                                      ? "character"
                                      : "ui"
                                  }
                                  className="text-[10px] py-0"
                                >
                                  {asset.category}
                                </Chip>

                                <div className="flex items-center gap-1">
                                  {colIdx > 0 && (
                                    <button
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        handleMoveStage(asset, false);
                                      }}
                                      title="Move back"
                                      className="p-1 rounded text-marble-dim hover:text-gold hover:bg-obsidian-light transition-colors"
                                    >
                                      <ChevronLeft className="h-3.5 w-3.5" />
                                    </button>
                                  )}
                                  {colIdx < kanbanColumns.length - 1 && (
                                    <button
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        handleMoveStage(asset, true);
                                      }}
                                      title="Advance stage"
                                      className="p-1 rounded text-marble-dim hover:text-gold hover:bg-obsidian-light transition-colors"
                                    >
                                      <ChevronRight className="h-3.5 w-3.5" />
                                    </button>
                                  )}
                                </div>
                              </div>
                            </div>
                          );
                        })
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Asset Preview Sidebar */}
      <div className="m-6 ml-0 flex w-[380px] shrink-0 flex-col overflow-y-auto panel">
        <div className="relative flex aspect-square shrink-0 items-center justify-center overflow-hidden rounded-t-[13px] border-b border-gold/15 bg-obsidian">
          <LazyModelViewer3D
            modelData={activeModel}
            assetName={activePreviewAsset?.name}
            className="w-full h-full"
            emptyMessage={
              activePreviewAsset
                ? "No model yet: generate one from a reference image"
                : "No asset selected"
            }
          />
        </div>
        
        <div className="space-y-4 border-b border-gold/15 p-5">
          <div className="flex items-center justify-between gap-3">
            <h2 className="truncate font-display text-xl font-bold text-marble-metal">
              {activePreviewAsset?.name || "No asset selected"}
            </h2>
            {activePreviewAsset && (
              <Badge variant={activePreviewAsset.status}>{statusLabel(activePreviewAsset.status)}</Badge>
            )}
          </div>
          <div className="flex gap-2">
            <Button
              variant="primary"
              onClick={() => setIsExportModalOpen(true)}
              className="flex-1 gap-1.5"
            >
              <Share2 className="w-4 h-4" />
              Export to Engine
            </Button>
            <Button
              variant="secondary"
              onClick={() => setActiveSidebarTab("versions")}
              className="flex-1 gap-1.5"
            >
              <GitBranch className="w-4 h-4 text-gold" />
              History ({versions.length})
            </Button>
          </div>
        </div>

        <div className="border-b border-bronze/20">
          <Tabs tabs={sidebarTabs} activeTab={activeSidebarTab} onTabChange={setActiveSidebarTab} className="px-3" />
        </div>

        <div className="p-6 space-y-6 flex-1">
          {/* TAB 1: GENERATE */}
          {activeSidebarTab === "generate" && (
            <div className="space-y-4">
              <div className="p-3 bg-obsidian border border-bronze/30 rounded space-y-2">
                <div className="flex items-center justify-between">
                  <span className="engraved text-[10px] text-marble-dim">
                    Specification{specVersion > 0 && <span className="ml-1.5 font-mono normal-case text-stone">rev {specVersion}</span>}
                  </span>
                  <button
                    type="button"
                    onClick={handleWriteSpec}
                    disabled={!activePreviewAsset || isWritingSpec}
                    className="text-[11px] text-gold hover:underline disabled:opacity-50"
                  >
                    {isWritingSpec ? "Writing..." : spec ? "Rewrite with AI" : "Write with AI"}
                  </button>
                </div>
                {spec ? (
                  <div className="space-y-1 text-xs">
                    <p className="text-marble">{spec.description}</p>
                    {spec.visual.style && <p className="text-marble-dim">Style: {spec.visual.style}</p>}
                    <p className="text-marble-dim font-mono">
                      ≤ {spec.geometry.max_triangles?.toLocaleString() ?? "?"} tris · {spec.textures.resolution}px
                      {spec.dimensions &&
                        ` · ${[spec.dimensions.height_m, spec.dimensions.width_m, spec.dimensions.depth_m]
                          .map((v) => (v ? v.toFixed(2) : "?"))
                          .join(" × ")} m`}
                    </p>
                  </div>
                ) : (
                  <p className="text-xs text-marble-dim">No specification yet.</p>
                )}
                {specError && <p className="text-xs text-crimson-light font-mono break-words">{specError}</p>}
              </div>

                {activePreviewAsset && (
                  <ReferencePanel
                    asset={activePreviewAsset}
                    jobs={jobs}
                    onChanged={() => {
                      if (!currentProject) return;
                      loadJobs(currentProject.id);
                      loadAssets(currentProject.id);
                    }}
                    onApprovedCountChange={setApprovedReferenceCount}
                  />
                )}

                <div className="space-y-3">
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-marble-dim">Seed:</span>
                    <input
                      type="number"
                      placeholder="Random"
                      value={variationSeed ?? ''}
                      onChange={(e) => setVariationSeed(e.target.value ? parseInt(e.target.value) : undefined)}
                      className="w-24 px-2 py-1 bg-obsidian border border-bronze/30 rounded text-xs text-marble font-mono"
                    />
                  </div>
                </div>

              {activeAssetJob && !TERMINAL_JOB_STATUSES.includes(activeAssetJob.status) && (
                <div className="p-3 bg-obsidian border border-gold/30 rounded space-y-2">
                  <div className="flex justify-between text-xs font-mono">
                    <span className="text-gold">{activeAssetJob.status}</span>
                    <span className="text-marble-dim">{Math.round(activeAssetJob.progress * 100)}%</span>
                  </div>
                  <div className="h-1.5 bg-obsidian-light rounded overflow-hidden">
                    <div className="h-full bg-gold transition-all" style={{ width: `${Math.round(activeAssetJob.progress * 100)}%` }} />
                  </div>
                  <button type="button" onClick={handleCancelGeneration} className="text-[11px] text-crimson-light hover:underline">
                    Cancel generation
                  </button>
                </div>
              )}

              <Button
                variant="secondary"
                onClick={handleGenerateVersion}
                disabled={
                  isGeneratingVersion ||
                  !activePreviewAsset ||
                  approvedReferenceCount === 0 ||
                  (activeAssetJob !== undefined && !TERMINAL_JOB_STATUSES.includes(activeAssetJob.status))
                }
                className="w-full border-gold/50 text-gold hover:bg-gold/10"
              >
                <Sparkles className={`h-4 w-4 mr-2 ${isGeneratingVersion ? 'animate-spin' : ''}`} />
                {isGeneratingVersion
                  ? 'Generating in Background...'
                  : versions.length > 0
                    ? '✦ Generate New 3D Version'
                    : '✦ Generate 3D Model'}
              </Button>
              {feedbackMessage && (
                <p className="text-xs text-gold font-mono text-center">{feedbackMessage}</p>
              )}
            </div>
          )}

          {/* TAB 2: DOCTOR & LODS */}
          {activeSidebarTab === "doctor" && (
            <div className="space-y-6">
              {/* Asset Health Inspection */}
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="h-4 w-4 text-gold" />
                    <h3 className="text-xs font-semibold text-marble uppercase tracking-wider">Health Doctor</h3>
                  </div>
                  <div className="flex gap-1.5">
                    <Button
                      variant="ghost"
                      size="sm"
                      disabled={isInspecting || !activePreviewAsset}
                      onClick={() => activePreviewAsset && handleInspect(activePreviewAsset.id)}
                      className="h-7 px-2 text-xs text-stone hover:text-gold"
                    >
                      <RefreshCw className={`h-3 w-3 mr-1 ${isInspecting ? 'animate-spin' : ''}`} />
                      Inspect
                    </Button>
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={isRepairing || !activePreviewAsset}
                      onClick={() => activePreviewAsset && handleRepair(activePreviewAsset.id)}
                      className="h-7 px-2 text-xs border-gold/40 text-gold hover:bg-gold/10"
                    >
                      <Wrench className={`h-3 w-3 mr-1 ${isRepairing ? 'animate-spin' : ''}`} />
                      Repair
                    </Button>
                  </div>
                </div>

                <HealthReportCard report={healthReport} />
              </div>

              {/* Decimation Controls */}
              <div className="space-y-3 pt-3 border-t border-bronze/20">
                <div className="flex items-center justify-between">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-marble flex items-center gap-1.5">
                    <Scissors className="w-3.5 h-3.5 text-gold" />
                    Mesh Decimation
                  </h4>
                  <span className="text-xs font-mono text-gold">{Math.round(decimateRatio * 100)}%</span>
                </div>

                <div className="space-y-2">
                  <input
                    type="range"
                    min="0.1"
                    max="0.9"
                    step="0.05"
                    value={decimateRatio}
                    onChange={(e) => setDecimateRatio(parseFloat(e.target.value))}
                    className="w-full accent-gold"
                  />
                  <div className="flex justify-between text-[10px] text-marble-dim font-mono">
                    <span>10% (Ultra-Low)</span>
                    <span>50% (Standard)</span>
                    <span>90% (High-Poly)</span>
                  </div>
                </div>

                <Button
                  variant="secondary"
                  size="sm"
                  onClick={handleDecimate}
                  disabled={isDecimating || !activePreviewAsset}
                  className="w-full border-bronze/40 text-marble hover:text-gold"
                >
                  <Scissors className={`h-3.5 w-3.5 mr-1.5 ${isDecimating ? 'animate-spin' : ''}`} />
                  {isDecimating ? 'Decimating Mesh...' : 'Apply Mesh Decimation'}
                </Button>

                {decimateResult && (
                  <div className="p-2.5 rounded bg-obsidian border border-bronze/20 text-[11px] font-mono space-y-1">
                    <div className="flex justify-between text-marble-dim">
                      <span>Original Faces:</span>
                      <span className="text-marble">{decimateResult.original_faces ?? 0}</span>
                    </div>
                    <div className="flex justify-between text-gold">
                      <span>Decimated Faces:</span>
                      <span>
                        {decimateResult.decimated_faces ?? 0}
                        {decimateResult.reduction_ratio !== undefined && !isNaN(decimateResult.reduction_ratio)
                          ? ` (-${Math.round((1 - decimateResult.reduction_ratio) * 100)}%)`
                          : ''}
                      </span>
                    </div>
                  </div>
                )}
              </div>

              {/* LOD Generation Controls */}
              <div className="space-y-3 pt-3 border-t border-bronze/20">
                <div className="flex items-center justify-between">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-marble flex items-center gap-1.5">
                    <Layers className="w-3.5 h-3.5 text-gold" />
                    Level of Detail (LODs)
                  </h4>
                </div>

                <Button
                  variant="secondary"
                  size="sm"
                  onClick={handleGenerateLods}
                  disabled={isGeneratingLods || !activePreviewAsset}
                  className="w-full border-bronze/40 text-marble hover:text-gold"
                >
                  <Layers className={`h-3.5 w-3.5 mr-1.5 ${isGeneratingLods ? 'animate-spin' : ''}`} />
                  {isGeneratingLods ? 'Generating LODs...' : lodResult ? 'Regenerate LODs' : 'Generate LODs'}
                </Button>

                {lodResult && (
                  <div className="space-y-1.5 pt-1">
                    <span className="text-[10px] text-marble-dim uppercase font-semibold">Preview LOD in the viewer:</span>
                    <div className="grid grid-cols-4 gap-1.5">
                      {lodResult.lods.map((lod) => (
                        <button
                          key={lod.level}
                          type="button"
                          onClick={() => {
                            setSelectedLodLevel(lod.level);
                            if (lod.file_path) {
                              api.assets.getModelData({ filePath: lod.file_path }).then((data) => {
                                if (data) setActiveModel(data);
                              }).catch(console.warn);
                            }
                          }}
                          className={`p-1.5 rounded text-center border font-mono text-[10px] transition-colors ${
                            selectedLodLevel === lod.level
                              ? 'border-gold bg-gold/15 text-gold font-bold'
                              : 'border-bronze/30 bg-obsidian text-marble-dim hover:text-marble'
                          }`}
                        >
                          <div>LOD {lod.level}</div>
                          <div className="text-[9px] text-stone">{lod.actual_faces}f</div>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* TAB 3: VERSIONS & PROVENANCE */}
          {activeSidebarTab === "versions" && (
            <div className="space-y-5">
              {/* Create Variation Card */}
              <div className="p-3.5 rounded bg-obsidian border border-gold/30 space-y-3">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-gold flex items-center gap-1.5">
                  <GitBranch className="w-3.5 h-3.5" />
                  Create Model Variation
                </h4>
                <textarea
                  rows={2}
                  value={variationPrompt}
                  onChange={(e) => setVariationPrompt(e.target.value)}
                  placeholder="Describe variation differences..."
                  className="w-full px-2.5 py-1.5 bg-obsidian-light border border-bronze/30 rounded text-xs text-marble resize-none"
                />
                <div className="flex items-center justify-between">
                  <input
                    type="number"
                    placeholder="Seed"
                    value={variationSeed ?? ''}
                    onChange={(e) => setVariationSeed(e.target.value ? parseInt(e.target.value) : undefined)}
                    className="w-20 px-2 py-1 bg-obsidian-light border border-bronze/30 rounded text-xs font-mono"
                  />
                  <Button
                    size="sm"
                    variant="primary"
                    onClick={handleCreateVariation}
                    disabled={isGeneratingVersion || !variationPrompt.trim()}
                    className="h-7 text-xs px-3"
                  >
                    <Sparkles className="w-3 h-3 mr-1" />
                    Fork Variation
                  </Button>
                </div>
              </div>

              {/* Version History List */}
              <div className="space-y-2.5">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-marble-dim">
                  Version History &amp; Provenance ({versions.length})
                </h4>

                {isLoadingVersions ? (
                  <div className="p-4 text-center text-xs text-marble-dim">Loading versions...</div>
                ) : versions.length === 0 ? (
                  <div className="p-3 rounded bg-obsidian border border-bronze/20 text-xs text-marble-dim text-center">
                    No prior versions tracked yet.
                  </div>
                ) : (
                  [...versions].reverse().map((ver) => {
                    const isCurrent = activePreviewAsset?.current_version_id === ver.version_id;
                    const steps = ver.provenance?.processing_pipeline ?? [];
                    return (
                      <div
                        key={ver.version_id}
                        className={`p-3 rounded bg-obsidian border space-y-1.5 text-xs font-mono ${
                          isCurrent ? "border-gold/60" : "border-bronze/20"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="flex items-center gap-2">
                            <span className="font-bold text-gold">v{ver.version_number}</span>
                            <span className="text-[10px] text-marble-dim">{ver.source}</span>
                            {isCurrent && (
                              <span className="text-[10px] px-1.5 rounded border border-gold/50 text-gold">current</span>
                            )}
                          </span>
                          {ver.health_score != null && (
                            <span
                              title="Asset Doctor score"
                              className={`text-[10px] ${ver.health_score >= 80 ? "text-laurel" : ver.health_score >= 50 ? "text-gold" : "text-crimson"}`}
                            >
                              health {ver.health_score}
                            </span>
                          )}
                        </div>
                        <div className="text-[10px] text-stone">
                          {ver.provenance?.model || (ver.worker ? ver.worker.toUpperCase() : "external file")}
                          {ver.seed != null && ` · seed ${ver.seed}`}
                          {ver.provenance && ver.provenance.asset_spec_version > 0 && ` · spec rev ${ver.provenance.asset_spec_version}`}
                        </div>
                        {steps.length > 0 && (
                          <ol className="text-[10px] text-marble-dim list-decimal list-inside space-y-0.5">
                            {steps.map((step, i) => (
                              <li key={i} className="truncate" title={step}>{step}</li>
                            ))}
                          </ol>
                        )}
                        {!isCurrent && (
                          <button
                            type="button"
                            disabled={switchingVersionId !== null}
                            onClick={async () => {
                              if (!activePreviewAsset || !currentProject) return;
                              setSwitchingVersionId(ver.version_id);
                              try {
                                await api.assets.setCurrentVersion(activePreviewAsset.id, ver.version_id);
                                await loadAssets(currentProject.id);
                                const data = await api.assets.getModelData({ assetId: activePreviewAsset.id });
                                setActiveModel(data);
                              } catch (err: any) {
                                setFeedbackMessage(`Could not switch version: ${err.message || err}`);
                              } finally {
                                setSwitchingVersionId(null);
                              }
                            }}
                            className="text-[11px] text-gold hover:underline disabled:opacity-50"
                          >
                            {switchingVersionId === ver.version_id ? "Switching…" : "Make current"}
                          </button>
                        )}
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Export to Engine Modal */}
      {isPlanOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm">
          <div className="relative w-full max-w-2xl max-h-[85vh] flex flex-col bg-charcoal-light border border-gold/40 rounded-lg shadow-2xl p-6 space-y-4">
            <div className="flex items-center justify-between border-b border-bronze/20 pb-3">
              <div className="flex items-center gap-2 text-gold">
                <Sparkles className="w-5 h-5" />
                <h3 className="font-display font-bold text-base text-marble">Asset plan from the GDD</h3>
              </div>
              <button onClick={() => setIsPlanOpen(false)} className="text-marble-dim hover:text-marble">
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto space-y-2 text-xs">
              {isPlanning && <p className="text-marble-dim">The AI is reading the design document...</p>}
              {planError && <p className="text-crimson-light font-mono break-words">{planError}</p>}
              {!isPlanning && !planError && planItems.length === 0 && (
                <p className="text-marble-dim">No new assets proposed: the registry already covers the design.</p>
              )}
              {planItems.map((item, i) => (
                <label
                  key={i}
                  className="flex items-start gap-3 p-2.5 rounded border border-bronze/20 bg-obsidian hover:border-gold/40 cursor-pointer"
                >
                  <input
                    type="checkbox"
                    className="mt-0.5"
                    checked={planSelected.has(i)}
                    onChange={() =>
                      setPlanSelected((prev) => {
                        const next = new Set(prev);
                        if (next.has(i)) next.delete(i);
                        else next.add(i);
                        return next;
                      })
                    }
                  />
                  <div className="space-y-0.5">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-marble">{item.name}</span>
                      <span className="text-marble-dim">
                        {item.asset_type} · {item.category} · {item.priority}
                      </span>
                    </div>
                    <p className="text-marble-dim">{item.reason}</p>
                    {item.suggested_style && <p className="text-stone">{item.suggested_style}</p>}
                  </div>
                </label>
              ))}
            </div>

            <div className="flex justify-end gap-3 border-t border-bronze/20 pt-3">
              <Button variant="secondary" onClick={() => setIsPlanOpen(false)}>
                Close
              </Button>
              <Button
                variant="primary"
                onClick={handleApplyPlan}
                disabled={isPlanning || isApplyingPlan || planSelected.size === 0}
              >
                {isApplyingPlan ? "Adding..." : `Add ${planSelected.size} to registry`}
              </Button>
            </div>
          </div>
        </div>
      )}

      {isExportModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm animate-in fade-in">
          <div className="relative w-full max-w-lg bg-charcoal-light border border-gold/40 rounded-lg shadow-2xl p-6 space-y-5">
            <div className="flex items-center justify-between border-b border-bronze/20 pb-3">
              <div className="flex items-center gap-2 text-gold">
                <Share2 className="w-5 h-5" />
                <h3 className="font-display font-bold text-base text-marble">
                  Export Asset: {activePreviewAsset?.name}
                </h3>
              </div>
              <button
                onClick={() => {
                  setIsExportModalOpen(false);
                  setExportResult(null);
                }}
                className="text-marble-dim hover:text-marble"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="space-y-4 text-xs">
              <div className="space-y-1.5">
                <label className="font-semibold uppercase tracking-wider text-marble-dim">Target Game Engine</label>
                <div className="grid grid-cols-3 gap-2">
                  {(['Godot', 'Unity', 'Unreal'] as GameEngine[]).map((eng) => (
                    <button
                      key={eng}
                      type="button"
                      onClick={() => setExportEngine(eng)}
                      className={`py-2 px-3 rounded border text-center transition-colors font-medium ${
                        exportEngine === eng
                          ? 'border-gold bg-gold/15 text-gold font-bold'
                          : 'border-bronze/30 bg-charcoal text-marble-dim hover:text-marble'
                      }`}
                    >
                      {eng}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="font-semibold uppercase tracking-wider text-marble-dim">Asset Format</label>
                <div className="flex gap-3">
                  {['glb', 'gltf'].map((fmt) => (
                    <label key={fmt} className="flex items-center gap-2 cursor-pointer text-marble">
                      <input
                        type="radio"
                        name="exportFormat"
                        checked={exportFormat === fmt}
                        onChange={() => setExportFormat(fmt)}
                        className="accent-gold"
                      />
                      <span className="uppercase font-mono">{fmt}</span>
                    </label>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="font-semibold uppercase tracking-wider text-marble-dim">Destination Directory</label>
                <input
                  type="text"
                  placeholder="Default project export folder..."
                  value={exportDestDir}
                  onChange={(e) => setExportDestDir(e.target.value)}
                  className="w-full px-3 py-2 bg-charcoal border border-bronze/30 rounded text-xs text-marble font-mono"
                />
              </div>

              {exportResult && (
                <div className="p-3 rounded bg-obsidian border border-laurel/40 space-y-1.5">
                  <div className="flex items-center gap-1.5 text-laurel font-bold">
                    <CheckCircle2 className="w-4 h-4" />
                    Asset exported successfully for {exportResult.engine}!
                  </div>
                  <div className="text-[11px] text-marble-dim space-y-0.5">
                    <div>Destination: <span className="text-marble font-mono">{exportResult.destination_dir || 'Default'}</span></div>
                    <div>Files: <span className="text-stone font-mono">{exportResult.exported_files?.join(', ') || 'None'}</span></div>
                    {exportResult.metadata_created && exportResult.metadata_created.length > 0 && (
                      <div>Metadata generated: <span className="text-gold font-mono">{exportResult.metadata_created.join(', ')}</span></div>
                    )}
                  </div>
                </div>
              )}
            </div>

            <div className="flex justify-end gap-3 pt-2 border-t border-bronze/20">
              <Button
                variant="secondary"
                size="sm"
                onClick={() => {
                  setIsExportModalOpen(false);
                  setExportResult(null);
                }}
              >
                Close
              </Button>
              <Button
                variant="primary"
                size="md"
                disabled={isExporting}
                onClick={handleExportAsset}
                className="gap-2"
              >
                <Download className="w-4 h-4" />
                {isExporting ? 'Exporting...' : 'Export Asset'}
              </Button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
