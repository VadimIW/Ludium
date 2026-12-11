import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Chip } from "@/components/ui/chip";
import { Input } from "@/components/ui/input";
import { Tabs } from "@/components/ui/tabs";
import { PageHeader, EmptyState } from "@/components/roman/ornaments";
import { AssetCardPreview } from "@/components/AssetCardPreview";
import {
  Sparkles,
  FolderPlus,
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
  Box,
} from "lucide-react";
import { useState, useEffect, useCallback, useMemo, useRef } from "react";
import { useAssetStore } from "@/stores/asset";
import { useProjectStore } from "@/stores/project";
import { useGenerationStore } from "@/stores/generation";
import { LazyModelViewer3D } from "@/components/LazyModelViewer3D";
import { AssetPreviewSidebar } from "@/components/AssetPreviewSidebar";
import { AssetPreviewViewport } from "@/components/AssetPreviewViewport";
import { ReferencePanel } from "@/components/ReferencePanel";
import { AssetSpecForm } from "@/components/AssetSpecForm";
import { HealthReportCard } from "@/components/HealthReportCard";
import { MeshOptimizationPanel } from "@/components/MeshOptimizationPanel";
import { CollisionPanel } from "@/components/CollisionPanel";
import { MeshPaintPanel } from "@/components/MeshPaintPanel";
import { cn, statusLabel } from "@/lib/utils";
import {
  api,
  type AssetHealthReport,
  type ExportAssetResult,
  type DecimateResult,
  type LodGenerationResult,
  type MeshOptimization,
  type CollisionInfo,
  type CollisionMethod,
  type AssetVersionWithProvenance,
  type GameEngine,
  type AssetPlanItem,
  type AssetSpec,
  type ManualAssetSpec,
  TERMINAL_JOB_STATUSES,
} from "@/lib/api";

const CATEGORIES = [
  { id: "all", label: "All" },
  { id: "environment", label: "Environment" },
  { id: "characters", label: "Characters" },
  { id: "props", label: "Props" },
  { id: "weapons", label: "Weapons" },
  { id: "architecture", label: "Architecture" },
  { id: "buildings", label: "Buildings" },
  { id: "vfx", label: "VFX" },
];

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

  const [activeModel, setActiveModel] = useState<ArrayBuffer | null>(null);

  const [isScanning, setIsScanning] = useState(false);
  const [scanMessage, setScanMessage] = useState<string | null>(null);

  const [isExportModalOpen, setIsExportModalOpen] = useState(false);
  const [exportEngine, setExportEngine] = useState<GameEngine>('Godot');
  const [exportFormat, setExportFormat] = useState('glb');
  const [exportDestDir, setExportDestDir] = useState('');
  const [exportLods, setExportLods] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const [exportResult, setExportResult] = useState<ExportAssetResult | null>(null);

  const [decimateRatio, setDecimateRatio] = useState(0.5);
  const [isDecimating, setIsDecimating] = useState(false);
  const [decimateResult, setDecimateResult] = useState<DecimateResult | null>(null);
  const [isGeneratingLods, setIsGeneratingLods] = useState(false);
  const [lodResult, setLodResult] = useState<LodGenerationResult | null>(null);
  const [selectedLodLevel, setSelectedLodLevel] = useState<number>(0);

  const [versions, setVersions] = useState<AssetVersionWithProvenance[]>([]);
  const [isLoadingVersions, setIsLoadingVersions] = useState(false);
  const [referenceApproval, setReferenceApproval] = useState<{ assetId: string; count: number } | null>(null);
  const [clayAssetId, setClayAssetId] = useState<string | null>(null);
  const [referenceChanges, setReferenceChanges] = useState<Record<string, number>>({});

  const [isPlanOpen, setIsPlanOpen] = useState(false);
  const [isPlanning, setIsPlanning] = useState(false);
  const [planItems, setPlanItems] = useState<AssetPlanItem[]>([]);
  const [planSelected, setPlanSelected] = useState<Set<number>>(new Set());
  const [planError, setPlanError] = useState<string | null>(null);
  const [isApplyingPlan, setIsApplyingPlan] = useState(false);

  const [spec, setSpec] = useState<AssetSpec | null>(null);
  const [specVersion, setSpecVersion] = useState(0);
  const [switchingVersionId, setSwitchingVersionId] = useState<string | null>(null);
  const [isWritingSpec, setIsWritingSpec] = useState(false);
  const [isEditingSpec, setIsEditingSpec] = useState(false);
  const [isSavingSpec, setIsSavingSpec] = useState(false);
  const [specLoadedFor, setSpecLoadedFor] = useState<string | null>(null);
  const specRequest = useRef(0);
  const [specError, setSpecError] = useState<string | null>(null);

  const [healthReport, setHealthReport] = useState<AssetHealthReport | null>(null);
  const [isInspecting, setIsInspecting] = useState(false);
  const [isRepairing, setIsRepairing] = useState(false);
  const [meshOperation, setMeshOperation] = useState<MeshOptimization["operation"] | null>(null);
  const [meshFeedback, setMeshFeedback] = useState<{ assetId: string; text: string; error?: boolean } | null>(null);
  const [collision, setCollision] = useState<CollisionInfo | null>(null);
  const [collisionModel, setCollisionModel] = useState<ArrayBuffer | null>(null);
  const [showCollision, setShowCollision] = useState(true);
  const [isBuildingCollision, setIsBuildingCollision] = useState(false);
  const [collisionRevision, setCollisionRevision] = useState(0);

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
      const data = await api.assets.getModelData({ assetId });
      setActiveModel(data);
      setVersions(await api.assets.listVersions(assetId));
      if (currentProject?.id === useProjectStore.getState().currentProject?.id && currentProject) {
        await loadAssets(currentProject.id);
      }
    } catch (e) {
      console.warn("Repair warning:", e);
    } finally {
      setIsRepairing(false);
    }
  }, [currentProject, loadAssets]);

  const kanbanColumns = useMemo(
    () => [
      { id: "planned", label: "Planned", statuses: ["Planned", "NeedsSpec"], targetStatus: "Planned" as const, color: "border-t-stone/60" },
      { id: "spec_ready", label: "Spec Ready", statuses: ["SpecReady"], targetStatus: "SpecReady" as const, color: "border-t-purple/60" },
      { id: "ready_to_generate", label: "Ready to Generate", statuses: ["ReadyToGenerate"], targetStatus: "ReadyToGenerate" as const, color: "border-t-midnight/70" },
      { id: "generating", label: "Generating", statuses: ["Generating"], targetStatus: "Generating" as const, color: "border-t-gold" },
      { id: "processing", label: "Processing", statuses: ["Processing", "Generated"], targetStatus: "Processing" as const, color: "border-t-gold-dim" },
      { id: "review", label: "In Review", statuses: ["Review"], targetStatus: "Review" as const, color: "border-t-amber" },
      { id: "approved", label: "Approved", statuses: ["Approved"], targetStatus: "Approved" as const, color: "border-t-laurel" },
      { id: "exported", label: "Exported", statuses: ["Exported"], targetStatus: "Exported" as const, color: "border-t-laurel" },
    ],
    []
  );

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

  const sidebarTabs = [
    { id: "generate", label: "Generate" },
    { id: "doctor", label: "Doctor" },
    { id: "versions", label: "Versions", count: versions.length },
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
  const activeAssetId = activePreviewAsset?.id;
  const activeAssetName = activePreviewAsset?.name;
  const previewAssetRef = useRef(activeAssetId);
  previewAssetRef.current = activeAssetId;
  const versionRequest = useRef(0);
  const approvedReferenceCount = referenceApproval?.assetId === activeAssetId ? referenceApproval?.count ?? 0 : 0;
  const recordReferenceApproval = useCallback((count: number) => {
    if (activeAssetId) setReferenceApproval({ assetId: activeAssetId, count });
  }, [activeAssetId]);
  const validGeometrySeed = variationSeed === undefined ||
    (Number.isInteger(variationSeed) && variationSeed >= 0 && variationSeed <= 0xffffffff);
  const specReady = !!activePreviewAsset && specLoadedFor === activePreviewAsset.id;
  const hasCurrentLods = Boolean(activePreviewAsset?.current_version_id
    && lodResult?.asset_id === activePreviewAsset.id
    && lodResult.version_id === activePreviewAsset.current_version_id
    && lodResult.lods.length);
  const canExport = activePreviewAsset?.status === "Approved" || activePreviewAsset?.status === "Exported";
  const exportHint = canExport ? undefined : "Approve the asset before exporting it";
  const doctorBusy = meshOperation !== null || isBuildingCollision || isRepairing || isDecimating || isGeneratingLods || switchingVersionId !== null;

  useEffect(() => {
    if (activeAssetName) {
      setVariationPrompt(`An ornate ${activeAssetName}, high-detail game-ready prop.`);
    }
  }, [activeAssetId, activeAssetName]);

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
  }, [activePreviewAsset?.id, activePreviewAsset?.current_version_id]);

  // Collision belongs to one version: reload it whenever the current version changes
  useEffect(() => {
    let cancelled = false;
    setCollision(null);
    setCollisionModel(null);
    const assetId = activePreviewAsset?.id;
    if (assetId && activePreviewAsset?.current_version_id) {
      api.doctor.getCollision(assetId)
        .then(async (info) => {
          if (cancelled) return;
          setCollision(info);
          if (info) {
            const data = await api.assets.getModelData({ filePath: info.file_path });
            if (!cancelled) setCollisionModel(data);
          }
        })
        .catch((error) => console.warn("Failed to load collision:", error));
    }
    return () => { cancelled = true; };
  }, [activePreviewAsset?.id, activePreviewAsset?.current_version_id, collisionRevision]);

  const loadAssetVersions = useCallback(async (assetId: string) => {
    if (previewAssetRef.current !== assetId) return;
    const request = ++versionRequest.current;
    setIsLoadingVersions(true);
    try {
      const v = await api.assets.listVersions(assetId);
      if (previewAssetRef.current === assetId && request === versionRequest.current) setVersions(v);
    } catch (e) {
      console.warn("Failed to load asset versions:", e);
    } finally {
      if (request === versionRequest.current) setIsLoadingVersions(false);
    }
  }, []);

  useEffect(() => {
    setVersions([]);
    if (activePreviewAsset?.id) {
      loadAssetVersions(activePreviewAsset.id);
    }
  }, [activePreviewAsset?.id, activePreviewAsset?.current_version_id, loadAssetVersions]);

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

  const setEngineFormat = (engine: GameEngine) => {
    setExportEngine(engine);
    setExportFormat(engine === "Unity" || engine === "Unreal" ? "fbx" : "glb");
  };

  const openExport = (includeLods: boolean) => {
    setExportLods(includeLods);
    setExportResult(null);
    setEngineFormat(currentProject?.engine ?? "Godot");
    setIsExportModalOpen(true);
  };

  const handleExportAsset = async () => {
    if (!activePreviewAsset) return;
    setIsExporting(true);
    setExportResult(null);
    try {
      const res = await api.assets.exportAsset(
        activePreviewAsset.id,
        exportEngine,
        exportFormat,
        exportDestDir.trim() || undefined,
        exportLods,
      );
      setExportResult(res);
      if (currentProject?.id === useProjectStore.getState().currentProject?.id && currentProject) {
        await loadAssets(currentProject.id);
      }
    } catch (err: any) {
      alert(`Export failed: ${err.message || err}`);
    } finally {
      setIsExporting(false);
    }
  };

  const handleMeshOptimization = async (operation: MeshOptimization) => {
    if (!activePreviewAsset || !currentProject || doctorBusy) return;
    const assetId = activePreviewAsset.id;
    setMeshOperation(operation.operation);
    setMeshFeedback(null);
    try {
      const result = await api.doctor.optimizeMesh(assetId, operation);
      const size = Array.isArray(result.details.after_m) ? (result.details.after_m as number[]) : null;
      const text = result.changed
        ? {
          scale_to_spec: size
            ? `Scaled to ${size[0].toFixed(2)} × ${size[1].toFixed(2)} × ${size[2].toFixed(2)} m (W × D × H) as a new version.`
            : "Scaled to the spec size as a new version.",
          retopology: "Retopology saved as a new version. Bake maps to restore the surface materials.",
          bake: "Baked maps saved as a new version.",
          resize_textures: "Resized textures saved as a new version.",
          texture_with_flux: typeof result.details.visible_uv_fraction === "number"
            ? `FLUX base color saved as a new version. Cameras covered ${Math.round(result.details.visible_uv_fraction * 100)}% of the UV surface.`
            : "FLUX base color saved as a new version.",
        }[operation.operation]
        : operation.operation === "scale_to_spec"
          ? "The model already matches the spec size."
          : "The textures already fit the size limit.";
      setMeshFeedback({ assetId, text });
      if (useProjectStore.getState().currentProject?.id === currentProject.id) {
        if (useAssetStore.getState().selectedAsset?.id === assetId) setHealthReport(result.health);
        await loadAssets(currentProject.id);
      }
    } catch (error) {
      setMeshFeedback({ assetId, text: error instanceof Error ? error.message : String(error), error: true });
    } finally {
      setMeshOperation(null);
    }
  };

  const handleBuildCollision = async (method: CollisionMethod, maxHulls?: number) => {
    if (!activePreviewAsset || doctorBusy) return;
    const assetId = activePreviewAsset.id;
    setIsBuildingCollision(true);
    setMeshFeedback(null);
    try {
      const info = await api.doctor.generateCollision(assetId, method, maxHulls);
      const note = typeof info.details.note === "string" ? ` ${info.details.note}.` : "";
      setMeshFeedback({ assetId, text: `Collision built for v${info.version_number}: ${info.hulls} convex hull${info.hulls === 1 ? "" : "s"}.${note}` });
      setShowCollision(true);
      setCollisionRevision((revision) => revision + 1);
    } catch (error) {
      setMeshFeedback({ assetId, text: error instanceof Error ? error.message : String(error), error: true });
    } finally {
      setIsBuildingCollision(false);
    }
  };

  const handleRemoveCollision = async () => {
    if (!activePreviewAsset || doctorBusy) return;
    const assetId = activePreviewAsset.id;
    try {
      await api.doctor.deleteCollision(assetId);
      setCollisionRevision((revision) => revision + 1);
    } catch (error) {
      setMeshFeedback({ assetId, text: error instanceof Error ? error.message : String(error), error: true });
    }
  };

  const handleDecimate = async () => {
    if (!activePreviewAsset) return;
    setIsDecimating(true);
    try {
      const res = await api.doctor.decimateAsset(activePreviewAsset.id, decimateRatio);
      setDecimateResult(res);
      const data = await api.assets.getModelData({ assetId: activePreviewAsset.id });
      if (data) setActiveModel(data);
      await loadAssetVersions(activePreviewAsset.id);
      if (currentProject?.id === useProjectStore.getState().currentProject?.id && currentProject) {
        await loadAssets(currentProject.id);
      }
    } catch (err: any) {
      alert(`Decimation failed: ${err.message || err}`);
    } finally {
      setIsDecimating(false);
    }
  };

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

  const handleCreateVariation = async () => {
    if (!activePreviewAsset || !variationPrompt.trim()) return;
    setIsGeneratingVersion(true);
    setFeedbackMessage(null);
    try {
      const job = await api.assets.createVariation(
        activePreviewAsset.id,
        variationPrompt,
        variationSeed,
        "geometry"
      );
      setFeedbackMessage(`Variation job created: ${job.id.slice(0, 8)}… (${job.status})`);
      await loadAssetVersions(activePreviewAsset.id);
    } catch (err: any) {
      setFeedbackMessage(`Variation failed: ${err.message || err}`);
    } finally {
      setIsGeneratingVersion(false);
    }
  };

  const handleGenerateVersion = async () => {
    if (!activePreviewAsset || !currentProject || !validGeometrySeed) return;
    if (approvedReferenceCount === 0) {
      setFeedbackMessage("Approve a reference image to generate a 3D model.");
      return;
    }
    setIsGeneratingVersion(true);
    setFeedbackMessage(null);
    try {
      const job = await generateAsset({
        assetId: activePreviewAsset.id,
        projectId: currentProject.id,
        imagesBase64: [],
        seed: variationSeed,
        surfaceReference: clayAssetId === activePreviewAsset.id ? 'flux_white_clay' : 'rgb',
      });
      setFeedbackMessage(`Generation queued (${job.id.slice(0, 8)}…). Model appears when finished.`);
    } catch (err: any) {
      setFeedbackMessage(`Failed: ${err.message || err}`);
    } finally {
      setIsGeneratingVersion(false);
    }
  };

  const activeAssetJob = useMemo(
    () => jobs.find((j) => j.asset_id === activePreviewAsset?.id && j.job_type === "Generate3D"),
    [jobs, activePreviewAsset?.id]
  );
  const anyJobActive = jobs.some((j) => !TERMINAL_JOB_STATUSES.includes(j.status));
  const completedReferenceJobs = useMemo(() => {
    const completed = new Map<string, string>();
    for (const job of jobs) {
      if (job.asset_id && job.job_type === "GenerateReference" && job.status === "Ready") {
        completed.set(job.asset_id, `${completed.get(job.asset_id) ?? ""}/${job.id}`);
      }
    }
    return completed;
  }, [jobs]);

  useEffect(() => {
    if (currentProject) loadJobs(currentProject.id);
  }, [currentProject, loadJobs]);

  useEffect(() => {
    if (!currentProject || !anyJobActive) return;
    let polling = false;
    const timer = setInterval(async () => {
      if (document.hidden || polling) return;
      polling = true;
      try {
        await Promise.all([loadJobs(currentProject.id), loadAssets(currentProject.id)]);
      } finally {
        polling = false;
      }
    }, 3000);
    return () => clearInterval(timer);
  }, [currentProject, anyJobActive, loadJobs, loadAssets]);

  const finishedJobId =
    activeAssetJob && TERMINAL_JOB_STATUSES.includes(activeAssetJob.status) ? activeAssetJob.id : null;
  useEffect(() => {
    if (!finishedJobId || !activeAssetJob || !activePreviewAsset) return;
    if (activeAssetJob.status === "Ready" && currentProject) {
      // Refresh the version id once. The existing version effect fetches its GLB and reports.
      void loadAssets(currentProject.id);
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
    const request = ++specRequest.current;
    const assetId = activePreviewAsset?.id;
    setSpec(null);
    setSpecVersion(0);
    setSpecError(null);
    setIsEditingSpec(false);
    setIsSavingSpec(false);
    setIsWritingSpec(false);
    setSpecLoadedFor(null);
    if (!assetId) return;
    Promise.all([api.assets.getSpec(assetId), api.assets.listSpecRevisions(assetId)])
      .then(([saved, revisions]) => {
        if (specRequest.current !== request) return;
        setSpec(saved);
        setSpecVersion(revisions.at(-1)?.version ?? (saved ? 1 : 0));
        setSpecLoadedFor(assetId);
      })
      .catch((error) => {
        if (specRequest.current === request) setSpecError(String(error));
      });
    return () => { specRequest.current = request + 1; };
  }, [activePreviewAsset?.id]);

  useEffect(() => {
    setHealthReport(null);
    if (!activePreviewAsset?.id) return;
    let cancelled = false;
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
    const request = specRequest.current;
    setIsWritingSpec(true);
    setSpecError(null);
    try {
      const written = await api.planner.generateAssetSpec({
        projectId: currentProject.id,
        assetId: activePreviewAsset.id,
        title: activePreviewAsset.name,
        category: activePreviewAsset.category,
      });
      if (specRequest.current === request) {
        setSpec(written);
        setSpecVersion((v) => v + 1);
      }
      await loadAssets(currentProject.id);
    } catch (err: any) {
      if (specRequest.current === request) setSpecError(err.message || String(err));
    } finally {
      if (specRequest.current === request) setIsWritingSpec(false);
    }
  };

  const handleSaveSpec = async (input: ManualAssetSpec) => {
    if (!activePreviewAsset || !currentProject) return;
    const request = specRequest.current;
    setIsSavingSpec(true);
    setSpecError(null);
    try {
      const saved = await api.assets.saveManualSpec(activePreviewAsset.id, input);
      if (specRequest.current === request) {
        setSpec(saved.spec);
        setSpecVersion(saved.version);
        setIsEditingSpec(false);
      }
      await loadAssets(currentProject.id);
    } catch (error) {
      if (specRequest.current === request) {
        setSpecError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (specRequest.current === request) setIsSavingSpec(false);
    }
  };

  return (
    <div className="flex h-full overflow-hidden text-marble">
      {/* Main Content Area */}
      <div className="@container flex min-w-0 flex-1 flex-col overflow-hidden">
        <PageHeader
          title="Asset Studio"
          meta={
            <span className="rounded-md bg-white/[0.06] px-2 py-0.5 font-mono text-[11px] text-marble-dim">
              {filteredAssets.length} / {assets.length}
            </span>
          }
          actions={
            <>
              <Button
                variant="secondary"
                size="sm"
                onClick={handleScanProjectAssets}
                disabled={isScanning}
                title="Scan the game project for .glb, .gltf, .fbx and .obj models"
              >
                <FolderSearch className={`h-3.5 w-3.5 ${isScanning ? "animate-spin" : ""}`} />
                {isScanning ? "Scanning…" : "Import"}
              </Button>
              <Button variant="secondary" size="sm" onClick={handleCreateAsset} disabled={!currentProject}>
                <FolderPlus className="h-3.5 w-3.5" />
                New asset
              </Button>
              <Button variant="primary" size="sm" onClick={handleOpenPlan} disabled={!currentProject}>
                <Sparkles className="h-3.5 w-3.5" />
                Plan from GDD
              </Button>
            </>
          }
        />

        {/* Compact unified filter bar */}
        <div className="shrink-0 space-y-2.5 border-b border-white/[0.07] bg-obsidian px-6 py-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {CATEGORIES.map((c) => {
              const active = activeCategory === c.id;
              const count = assets.filter((a) => matchesCategory(a, c.id)).length;
              return (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => setActiveCategory(c.id)}
                  className={cn(
                    "rounded-md border px-2.5 py-1 text-xs transition-colors",
                    active
                      ? "border-gold/45 bg-gold/10 font-medium text-gold-light"
                      : "border-white/[0.08] bg-obsidian-light text-marble-dim hover:border-white/20 hover:text-marble"
                  )}
                >
                  {c.label} <span className="ml-0.5 font-mono text-[11px] opacity-70">{count}</span>
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex flex-1 flex-wrap items-center gap-2">
              <div className="w-52">
                <Input
                  isSearch
                  placeholder="Filter by name or style…"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="h-8 text-xs"
                />
              </div>
              <select
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
                aria-label="Filter by status"
                className="field h-8 w-36 py-0 text-xs"
              >
                <option value="all">All statuses</option>
                {["Planned", "SpecReady", "Generating", "Processing", "Review", "Approved", "Exported"].map((st) => (
                  <option key={st} value={st}>{statusLabel(st)}</option>
                ))}
              </select>
              <select
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value as "recent" | "name")}
                aria-label="Sort assets"
                className="field h-8 w-36 py-0 text-xs"
              >
                <option value="recent">Recently updated</option>
                <option value="name">Name A–Z</option>
              </select>
            </div>

            <div className="flex rounded-md border border-white/10 bg-obsidian-light p-0.5">
              <button
                type="button"
                onClick={() => setViewMode("grid")}
                className={cn(
                  "rounded p-1.5 transition-colors",
                  viewMode === "grid" ? "bg-white/[0.1] text-marble" : "text-stone hover:text-marble"
                )}
                title="Grid view"
                aria-label="Grid view"
              >
                <Grid className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setViewMode("kanban")}
                className={cn(
                  "rounded p-1.5 transition-colors",
                  viewMode === "kanban" ? "bg-white/[0.1] text-marble" : "text-stone hover:text-marble"
                )}
                title="Pipeline board"
                aria-label="Pipeline board"
              >
                <Columns3 className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {scanMessage && (
            <div className="flex items-center justify-between rounded-md border border-gold/30 bg-gold/10 px-3 py-2 text-xs text-gold-light">
              <span>{scanMessage}</span>
              <button type="button" onClick={() => setScanMessage(null)} className="text-marble-dim hover:text-marble">
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>

        {/* Asset Grid or Kanban */}
        {viewMode === "grid" ? (
          <div className="flex-1 overflow-y-auto p-6">
            {filteredAssets.length === 0 ? (
              <EmptyState
                icon={<Box className="h-5 w-5" />}
                title={assets.length ? "No asset matches these filters" : "The registry is empty"}
                hint={
                  assets.length
                    ? "Clear the search or pick another category."
                    : "Plan assets from your GDD, create one manually, or import existing 3D files."
                }
                action={
                  !assets.length && currentProject ? (
                    <Button size="sm" onClick={handleOpenPlan}>
                      <Sparkles className="h-3.5 w-3.5" /> Plan from GDD
                    </Button>
                  ) : undefined
                }
              />
            ) : (
              <div className="grid grid-cols-1 gap-3.5 @min-[400px]:grid-cols-2 @min-[655px]:grid-cols-3 @min-[920px]:grid-cols-4">
                {filteredAssets.map((asset) => {
                  const isSelected = activePreviewAsset?.id === asset.id;
                  return (
                    <button
                      key={asset.id}
                      type="button"
                      onClick={() => setSelectedAsset(asset as any)}
                      className={cn(
                        "group relative overflow-hidden rounded-lg border bg-obsidian-light text-left transition-colors",
                        isSelected
                          ? "border-gold/70 ring-1 ring-gold/25"
                          : "border-white/[0.08] hover:border-white/20"
                      )}
                    >
                      <AssetCardPreview
                        asset={asset}
                        referenceRevision={`${referenceChanges[asset.id] ?? 0}${completedReferenceJobs.get(asset.id) ?? ""}`}
                      />
                      <div className="absolute left-2 top-2">
                        <Badge variant={asset.status} className="bg-obsidian/85 backdrop-blur-xs">
                          {statusLabel(asset.status)}
                        </Badge>
                      </div>
                      {isSelected && (
                        <div className="absolute right-2 top-2 grid h-5 w-5 place-items-center rounded-full bg-gold text-obsidian">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                        </div>
                      )}
                      <div className="space-y-1 p-3">
                        <div className="truncate text-sm font-medium text-marble">{asset.name}</div>
                        <div className="flex items-center justify-between gap-2 text-[11px] text-stone">
                          <span className="truncate">{asset.category} · {asset.asset_type}</span>
                          {asset.reusable && <span className="shrink-0 text-gold-light">Reusable</span>}
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        ) : (
          <div className="flex-1 overflow-x-auto overflow-y-hidden p-6">
            <div className="flex h-full min-w-max gap-3.5 pb-2">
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
                    className={`panel flex h-full w-68 flex-col border-t-2 ${col.color} p-3`}
                  >
                    <div className="mb-3 flex items-center justify-between border-b border-white/[0.06] px-1 pb-2.5">
                      <span className="text-xs font-medium text-marble">{col.label}</span>
                      <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[11px] text-marble-dim">
                        {colAssets.length}
                      </span>
                    </div>

                    <div className="flex-1 space-y-2.5 overflow-y-auto pr-0.5">
                      {colAssets.length === 0 ? (
                        <div className="flex h-24 items-center justify-center rounded-md border border-dashed border-white/[0.08] text-xs text-stone">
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
                              className={cn(
                                "cursor-grab rounded-md border bg-obsidian p-3 transition-colors active:cursor-grabbing",
                                isSelected ? "border-gold/70 bg-obsidian-lighter" : "border-white/[0.08] hover:border-white/20"
                              )}
                            >
                              <div className="mb-2 flex items-start justify-between gap-2">
                                <h4 className="line-clamp-2 text-xs font-medium text-marble">{asset.name}</h4>
                                <span className="shrink-0 font-mono text-[10px] text-stone">
                                  #{asset.id.slice(0, 4)}
                                </span>
                              </div>

                              <div className="mt-2.5 flex items-center justify-between border-t border-white/[0.06] pt-2">
                                <Chip
                                  type={
                                    asset.category === "Environment"
                                      ? "environment"
                                      : asset.category === "Characters"
                                        ? "character"
                                        : "ui"
                                  }
                                  className="text-[10px]"
                                >
                                  {asset.category}
                                </Chip>
                                <div className="flex items-center gap-0.5">
                                  {colIdx > 0 && (
                                    <button
                                      type="button"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        handleMoveStage(asset, false);
                                      }}
                                      title="Move back"
                                      className="rounded p-1 text-stone transition-colors hover:bg-white/[0.06] hover:text-marble"
                                    >
                                      <ChevronLeft className="h-3.5 w-3.5" />
                                    </button>
                                  )}
                                  {colIdx < kanbanColumns.length - 1 && (
                                    <button
                                      type="button"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        handleMoveStage(asset, true);
                                      }}
                                      title="Advance stage"
                                      className="rounded p-1 text-stone transition-colors hover:bg-white/[0.06] hover:text-marble"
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

      {/* Right Asset Preview & Inspector */}
      <AssetPreviewSidebar>
        <AssetPreviewViewport>
          <LazyModelViewer3D
            modelData={activeModel}
            overlayData={showCollision ? collisionModel : null}
            assetName={activePreviewAsset?.name}
            className="h-full w-full"
            emptyMessage={
              activePreviewAsset
                ? "No model yet — generate from a reference image below"
                : "No asset selected"
            }
          />
        </AssetPreviewViewport>

        <div className="space-y-3 border-b border-white/[0.07] p-4">
          <div className="flex items-center justify-between gap-2">
            <h2 className="truncate text-base font-semibold text-marble">
              {activePreviewAsset?.name || "No asset selected"}
            </h2>
            {activePreviewAsset && (
              <Badge variant={activePreviewAsset.status}>{statusLabel(activePreviewAsset.status)}</Badge>
            )}
          </div>
          <div className="flex gap-2">
            <Button
              variant="primary"
              size="sm"
              onClick={() => openExport(false)}
              disabled={!activePreviewAsset || doctorBusy || !canExport}
              title={exportHint}
              className="flex-1"
            >
              <Share2 className="h-3.5 w-3.5" />
              Export
            </Button>
            <Button
              variant="secondary"
              size="sm"
              onClick={() => setActiveSidebarTab("versions")}
              disabled={!activePreviewAsset}
              className="flex-1"
            >
              <GitBranch className="h-3.5 w-3.5" />
              History ({versions.length})
            </Button>
          </div>
        </div>

        <Tabs tabs={sidebarTabs} activeTab={activeSidebarTab} onTabChange={setActiveSidebarTab} className="px-3" />

        <div className="flex-1 space-y-5 p-4">
          {/* TAB 1: GENERATE */}
          {activeSidebarTab === "generate" && (
            <div className="space-y-4">
              <div className="space-y-2 rounded-md border border-white/[0.07] bg-obsidian p-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-medium text-marble">
                    Specification
                    {specReady && specVersion > 0 && (
                      <span className="ml-1.5 font-mono text-[11px] font-normal text-stone">rev {specVersion}</span>
                    )}
                  </span>
                  {specReady && !isEditingSpec && (
                    <div className="flex flex-wrap items-center gap-3">
                      <button
                        type="button"
                        onClick={() => { setSpecError(null); setIsEditingSpec(true); }}
                        disabled={isWritingSpec}
                        className="text-xs text-gold-light hover:underline disabled:opacity-50"
                      >
                        {spec ? "Edit manually" : "Write manually"}
                      </button>
                      <button
                        type="button"
                        onClick={handleWriteSpec}
                        disabled={isWritingSpec}
                        className="text-xs text-gold-light hover:underline disabled:opacity-50"
                      >
                        {isWritingSpec ? "Writing…" : spec ? "Rewrite with AI" : "Write with AI"}
                      </button>
                    </div>
                  )}
                </div>
                {!specReady ? (
                  activePreviewAsset && !specError && <p className="text-xs text-stone">Loading specification…</p>
                ) : isEditingSpec ? (
                  <AssetSpecForm
                    spec={spec}
                    saving={isSavingSpec}
                    onSave={handleSaveSpec}
                    onCancel={() => { setSpecError(null); setIsEditingSpec(false); }}
                  />
                ) : spec ? (
                  <div className="space-y-1 text-xs">
                    <p className="whitespace-pre-wrap leading-relaxed text-marble/90">{spec.description}</p>
                    {spec.visual.style && <p className="text-marble-dim">Style: {spec.visual.style}</p>}
                    <p className="font-mono text-[11px] text-stone">
                      ≤ {spec.geometry.max_triangles?.toLocaleString() ?? "?"} tris · {spec.textures.resolution}px
                      {spec.dimensions &&
                        ` · ${[spec.dimensions.height_m, spec.dimensions.width_m, spec.dimensions.depth_m]
                          .map((v) => (v ? v.toFixed(2) : "?"))
                          .join(" × ")} m`}
                    </p>
                  </div>
                ) : (
                  <p className="text-xs text-stone">No specification yet.</p>
                )}
                {specError && <p role="alert" className="break-words font-mono text-xs text-crimson-light">{specError}</p>}
              </div>

              {activePreviewAsset && (
                <ReferencePanel
                  key={activePreviewAsset.id}
                  asset={activePreviewAsset}
                  jobs={jobs}
                  onChanged={() => {
                    if (!currentProject) return;
                    const assetId = activePreviewAsset.id;
                    setReferenceChanges((changes) => ({ ...changes, [assetId]: (changes[assetId] ?? 0) + 1 }));
                    loadJobs(currentProject.id);
                    loadAssets(currentProject.id);
                  }}
                  onApprovedCountChange={recordReferenceApproval}
                />
              )}

              <label className="flex items-center justify-between gap-2 text-xs text-marble-dim">
                Референс рельефа
                <select
                  className="field h-8 max-w-[70%] py-0 text-xs"
                  value={activePreviewAsset && clayAssetId === activePreviewAsset.id ? 'flux_white_clay' : 'rgb'}
                  onChange={(event) => setClayAssetId(event.target.value === 'flux_white_clay' ? activePreviewAsset?.id ?? null : null)}
                  disabled={!activePreviewAsset || isGeneratingVersion || !!(activeAssetJob && !TERMINAL_JOB_STATUSES.includes(activeAssetJob.status))}
                >
                  <option value="rgb">RGB</option>
                  <option value="flux_white_clay">Белая глина через FLUX</option>
                </select>
              </label>
              <div className="flex items-center justify-between gap-2">
                <label htmlFor="geometry-seed" className="text-xs text-marble-dim">Seed (optional)</label>
                <input
                  id="geometry-seed"
                  type="number"
                  min={0}
                  max={4294967295}
                  placeholder="Random"
                  value={variationSeed ?? ''}
                  aria-invalid={!validGeometrySeed}
                  onChange={(e) => setVariationSeed(e.target.value === '' ? undefined : e.target.valueAsNumber)}
                  className="field h-8 w-28 py-0 font-mono text-xs"
                />
              </div>

              {!validGeometrySeed && <p role="alert" className="text-xs text-crimson-light">Seed должен быть целым числом от 0 до 4 294 967 295.</p>}
              {activeAssetJob && !TERMINAL_JOB_STATUSES.includes(activeAssetJob.status) && (
                <div className="space-y-2 rounded-md border border-gold/30 bg-obsidian p-3">
                  <div className="flex justify-between font-mono text-xs">
                    <span className="text-gold-light">{activeAssetJob.status}</span>
                    <span className="text-marble-dim">{Math.round(activeAssetJob.progress * 100)}%</span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-obsidian-lighter">
                    <div
                      className="h-full bg-gold transition-all"
                      style={{ width: `${Math.round(activeAssetJob.progress * 100)}%` }}
                    />
                  </div>
                  <button
                    type="button"
                    onClick={handleCancelGeneration}
                    className="text-xs text-crimson-light hover:underline"
                  >
                    Cancel generation
                  </button>
                </div>
              )}

              <Button
                variant="primary"
                onClick={handleGenerateVersion}
                disabled={
                  isGeneratingVersion ||
                  !validGeometrySeed ||
                  !activePreviewAsset ||
                  approvedReferenceCount === 0 ||
                  (activeAssetJob !== undefined && !TERMINAL_JOB_STATUSES.includes(activeAssetJob.status))
                }
                className="w-full"
              >
                <Sparkles className={`h-4 w-4 ${isGeneratingVersion ? 'animate-spin' : ''}`} />
                {isGeneratingVersion
                  ? 'Queuing…'
                  : versions.length > 0 ? 'Generate new 3D version' : 'Generate 3D model'}
              </Button>
              {feedbackMessage && (
                <p className="text-center font-mono text-xs text-gold-light">{feedbackMessage}</p>
              )}
            </div>
          )}

          {/* TAB 2: DOCTOR & LODS */}
          {activeSidebarTab === "doctor" && (
            <div className="space-y-5">
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="h-4 w-4 text-gold" />
                    <h3 className="text-xs font-semibold text-marble">Health doctor</h3>
                  </div>
                  <div className="flex gap-1.5">
                    <Button
                      variant="ghost"
                      size="sm"
                      disabled={isInspecting || doctorBusy || !activePreviewAsset}
                      onClick={() => activePreviewAsset && handleInspect(activePreviewAsset.id)}
                      className="h-7 px-2 text-xs"
                    >
                      <RefreshCw className={`h-3 w-3 ${isInspecting ? 'animate-spin' : ''}`} />
                      Inspect
                    </Button>
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={isInspecting || doctorBusy || !activePreviewAsset}
                      onClick={() => activePreviewAsset && handleRepair(activePreviewAsset.id)}
                      className="h-7 px-2.5 text-xs"
                    >
                      <Wrench className={`h-3 w-3 ${isRepairing ? 'animate-spin' : ''}`} />
                      Repair
                    </Button>
                  </div>
                </div>

                <HealthReportCard report={healthReport} />
              </div>

              <div className="space-y-3 border-t border-white/[0.07] pt-4">
                <div className="flex items-center justify-between">
                  <h4 className="flex items-center gap-1.5 text-xs font-semibold text-marble">
                    <Scissors className="h-3.5 w-3.5 text-stone" />
                    Mesh decimation
                  </h4>
                  <span className="font-mono text-xs text-gold-light">{Math.round(decimateRatio * 100)}%</span>
                </div>

                <div className="space-y-1.5">
                  <input
                    type="range"
                    min="0.1"
                    max="0.9"
                    step="0.05"
                    value={decimateRatio}
                    onChange={(e) => setDecimateRatio(parseFloat(e.target.value))}
                    className="w-full accent-gold"
                  />
                  <div className="flex justify-between font-mono text-[10px] text-stone">
                    <span>10%</span>
                    <span>50%</span>
                    <span>90%</span>
                  </div>
                </div>

                <Button
                  variant="secondary"
                  size="sm"
                  onClick={handleDecimate}
                  disabled={isInspecting || doctorBusy || !activePreviewAsset}
                  className="w-full"
                >
                  <Scissors className={`h-3.5 w-3.5 ${isDecimating ? 'animate-spin' : ''}`} />
                  {isDecimating ? 'Decimating…' : 'Apply mesh decimation'}
                </Button>

                {decimateResult && (
                  <div className="space-y-1 rounded-md border border-white/[0.07] bg-obsidian p-2.5 font-mono text-[11px]">
                    <div className="flex justify-between text-marble-dim">
                      <span>Original faces</span>
                      <span className="text-marble">{decimateResult.original_faces ?? 0}</span>
                    </div>
                    <div className="flex justify-between text-gold-light">
                      <span>Decimated faces</span>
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

              {activePreviewAsset?.current_version_id && <MeshPaintPanel
                key={activePreviewAsset.current_version_id}
                assetId={activePreviewAsset.id} versionId={activePreviewAsset.current_version_id}
                disabled={isInspecting || doctorBusy}
                onPublished={() => {
                  if (currentProject) void loadAssets(currentProject.id);
                  void loadAssetVersions(activePreviewAsset.id);
                }}
              />}
              <MeshOptimizationPanel
                key={activePreviewAsset?.id}
                disabled={isInspecting || doctorBusy || !activePreviewAsset?.current_version_id}
                running={meshOperation}
                versions={versions.filter((version) => version.asset_id === activePreviewAsset?.id)}
                currentVersionId={activePreviewAsset?.current_version_id}
                spec={spec}
                onRun={handleMeshOptimization}
              />
              {meshFeedback && meshFeedback.assetId === activePreviewAsset?.id && (
                <p role={meshFeedback.error ? "alert" : "status"}
                  className={cn("break-words text-xs", meshFeedback.error ? "text-crimson-light" : "text-laurel")}>
                  {meshFeedback.text}
                </p>
              )}

              <CollisionPanel
                disabled={isInspecting || doctorBusy || !activePreviewAsset?.current_version_id}
                running={isBuildingCollision}
                collision={collision}
                showInViewer={showCollision}
                onShowInViewer={setShowCollision}
                onBuild={handleBuildCollision}
                onRemove={handleRemoveCollision}
              />

              <div className="space-y-3 border-t border-white/[0.07] pt-4">
                <h4 className="flex items-center gap-1.5 text-xs font-semibold text-marble">
                  <Layers className="h-3.5 w-3.5 text-stone" />
                  Levels of detail (LODs)
                </h4>

                <Button
                  variant="secondary"
                  size="sm"
                  onClick={handleGenerateLods}
                  disabled={isInspecting || doctorBusy || !activePreviewAsset}
                  className="w-full"
                >
                  <Layers className={`h-3.5 w-3.5 ${isGeneratingLods ? 'animate-spin' : ''}`} />
                  {isGeneratingLods ? 'Generating LODs…' : lodResult ? 'Regenerate LODs' : 'Generate LODs'}
                </Button>

                {lodResult && hasCurrentLods && (
                  <div className="space-y-1.5">
                    <span className="text-[11px] text-stone">Preview LOD in viewer:</span>
                    <div className="grid grid-cols-4 gap-1.5">
                      {lodResult.lods.map((lod) => (
                        <button
                          key={lod.level}
                          type="button"
                          disabled={doctorBusy}
                          onClick={() => {
                            setSelectedLodLevel(lod.level);
                            if (lod.file_path) {
                              api.assets.getModelData({ filePath: lod.file_path }).then((data) => {
                                if (data) setActiveModel(data);
                              }).catch(console.warn);
                            }
                          }}
                          className={cn(
                            "rounded-md border p-1.5 text-center font-mono text-[10px] transition-colors",
                            selectedLodLevel === lod.level
                              ? "border-gold/60 bg-gold/10 font-semibold text-gold-light"
                              : "border-white/[0.08] bg-obsidian text-marble-dim hover:text-marble"
                          )}
                        >
                          <div>LOD {lod.level}</div>
                          <div className="text-[9px] text-stone">{lod.actual_faces}f</div>
                        </button>
                      ))}
                    </div>
                    <Button variant="secondary" size="sm" disabled={doctorBusy || !canExport} title={exportHint}
                      onClick={() => openExport(true)} className="w-full">
                      <Download className="h-3.5 w-3.5" />
                      Export LOD bundle
                    </Button>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* TAB 3: VERSIONS & PROVENANCE */}
          {activeSidebarTab === "versions" && (
            <div className="space-y-4">
              <div className="space-y-2.5 rounded-md border border-white/[0.07] bg-obsidian p-3.5">
                <h4 className="flex items-center gap-1.5 text-xs font-medium text-marble">
                  <GitBranch className="h-3.5 w-3.5 text-gold" />
                  Create model variation
                </h4>
                <textarea
                  rows={2}
                  value={variationPrompt}
                  onChange={(e) => setVariationPrompt(e.target.value)}
                  placeholder="Describe variation differences…"
                  className="field resize-none text-xs"
                />
                <div className="flex items-center justify-between gap-2">
                  <input
                    type="number"
                    placeholder="Seed"
                    value={variationSeed ?? ''}
                    onChange={(e) => setVariationSeed(e.target.value ? parseInt(e.target.value) : undefined)}
                    className="field h-8 w-24 py-0 font-mono text-xs"
                  />
                  <Button
                    size="sm"
                    variant="primary"
                    onClick={handleCreateVariation}
                    disabled={isGeneratingVersion || !variationPrompt.trim()}
                    className="h-8 text-xs"
                  >
                    <Sparkles className="h-3.5 w-3.5" />
                    Fork variation
                  </Button>
                </div>
              </div>

              <div className="space-y-2">
                <h4 className="text-xs font-medium text-marble-dim">
                  Version history ({versions.length})
                </h4>

                {isLoadingVersions ? (
                  <p className="py-4 text-center text-xs text-stone">Loading versions…</p>
                ) : versions.length === 0 ? (
                  <div className="rounded-md border border-white/[0.07] bg-obsidian p-3 text-center text-xs text-stone">
                    No versions tracked yet.
                  </div>
                ) : (
                  [...versions].reverse().map((ver) => {
                    const isCurrent = activePreviewAsset?.current_version_id === ver.version_id;
                    const steps = ver.provenance?.processing_pipeline ?? [];
                    return (
                      <div
                        key={ver.version_id}
                        className={cn(
                          "space-y-1.5 rounded-md border bg-obsidian p-3 font-mono text-xs",
                          isCurrent ? "border-gold/50" : "border-white/[0.07]"
                        )}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="flex items-center gap-2">
                            <span className="font-semibold text-gold-light">v{ver.version_number}</span>
                            <span className="text-[10px] text-marble-dim">{ver.source}</span>
                            {isCurrent && (
                              <span className="rounded border border-gold/40 bg-gold/10 px-1.5 text-[10px] text-gold-light">
                                current
                              </span>
                            )}
                          </span>
                          {ver.health_score != null && (
                            <span
                              title="Asset Doctor score"
                              className={`text-[10px] ${ver.health_score >= 80 ? "text-laurel" : ver.health_score >= 50 ? "text-gold-light" : "text-crimson-light"}`}
                            >
                              health {ver.health_score}
                            </span>
                          )}
                        </div>
                        <div className="text-[10px] text-stone">
                          {ver.provenance?.model || (ver.worker ? ver.worker.toUpperCase() : "external file")}
                          {ver.provenance?.generation_parameters?.surface_reference === "flux_white_clay" && " · Белая глина через FLUX"}
                          {ver.seed != null && ` · seed ${ver.seed}`}
                          {ver.provenance && ver.provenance.asset_spec_version > 0 && ` · spec rev ${ver.provenance.asset_spec_version}`}
                        </div>
                        {steps.length > 0 && (
                          <ol className="list-inside list-decimal space-y-0.5 text-[10px] text-marble-dim">
                            {steps.map((step, i) => (
                              <li key={i} className="truncate" title={step}>{step}</li>
                            ))}
                          </ol>
                        )}
                        {!isCurrent && (
                          <button
                            type="button"
                            disabled={doctorBusy}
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
                            className="font-sans text-xs text-gold-light hover:underline disabled:opacity-50"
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
      </AssetPreviewSidebar>

      {/* Plan from GDD Modal */}
      {isPlanOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
          onMouseDown={(e) => e.target === e.currentTarget && setIsPlanOpen(false)}
        >
          <div className="panel relative flex max-h-[85vh] w-full max-w-2xl flex-col space-y-4 p-6 shadow-2xl">
            <div className="flex items-center justify-between border-b border-white/[0.08] pb-3">
              <div className="flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-gold" />
                <h3 className="text-base font-semibold text-marble">Asset plan from GDD</h3>
              </div>
              <button
                type="button"
                onClick={() => setIsPlanOpen(false)}
                className="rounded p-1 text-marble-dim hover:bg-white/[0.06] hover:text-marble"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex-1 space-y-2 overflow-y-auto text-xs">
              {isPlanning && <p className="text-marble-dim">Analyzing the Living GDD…</p>}
              {planError && <p className="break-words font-mono text-crimson-light">{planError}</p>}
              {!isPlanning && !planError && planItems.length === 0 && (
                <p className="text-marble-dim">No new assets proposed — the registry already covers the design.</p>
              )}
              {planItems.map((item, i) => (
                <label
                  key={i}
                  className="flex cursor-pointer items-start gap-3 rounded-md border border-white/[0.08] bg-obsidian p-3 transition-colors hover:border-white/20"
                >
                  <input
                    type="checkbox"
                    className="mt-0.5 accent-gold"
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
                      <span className="font-medium text-marble">{item.name}</span>
                      <span className="text-stone">
                        {item.asset_type} · {item.category} · {item.priority}
                      </span>
                    </div>
                    <p className="text-marble-dim">{item.reason}</p>
                    {item.suggested_style && <p className="text-stone">{item.suggested_style}</p>}
                  </div>
                </label>
              ))}
            </div>

            <div className="flex justify-end gap-2.5 border-t border-white/[0.08] pt-3">
              <Button variant="secondary" onClick={() => setIsPlanOpen(false)}>
                Close
              </Button>
              <Button
                variant="primary"
                onClick={handleApplyPlan}
                disabled={isPlanning || isApplyingPlan || planSelected.size === 0}
              >
                {isApplyingPlan ? "Adding…" : `Add ${planSelected.size} to registry`}
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* Export to Engine Modal */}
      {isExportModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) {
              setIsExportModalOpen(false);
              setExportResult(null);
            }
          }}
        >
          <div className="panel relative w-full max-w-lg space-y-5 p-6 shadow-2xl">
            <div className="flex items-center justify-between border-b border-white/[0.08] pb-3">
              <div className="flex items-center gap-2">
                <Share2 className="h-4 w-4 text-gold" />
                <h3 className="text-base font-semibold text-marble">
                  Export asset: {activePreviewAsset?.name}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => {
                  setIsExportModalOpen(false);
                  setExportResult(null);
                }}
                className="rounded p-1 text-marble-dim hover:bg-white/[0.06] hover:text-marble"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="space-y-4 text-xs">
              <div className="space-y-1.5">
                <label className="font-medium text-marble-dim">Target game engine</label>
                <div className="grid grid-cols-4 gap-2">
                  {(['Godot', 'Unity', 'Unreal', 'Custom'] as GameEngine[]).map((eng) => (
                    <button
                      key={eng}
                      type="button"
                      onClick={() => setEngineFormat(eng)}
                      className={cn(
                        "rounded-md border px-3 py-2 text-center font-medium transition-colors",
                        exportEngine === eng
                          ? "border-gold/60 bg-gold/10 text-gold-light"
                          : "border-white/10 bg-obsidian text-marble-dim hover:text-marble"
                      )}
                    >
                      {eng}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="flex items-center gap-2 text-marble">
                  <input type="checkbox" className="accent-gold" checked={exportLods}
                    disabled={!hasCurrentLods || isExporting}
                    onChange={(event) => {
                      setExportLods(event.target.checked);
                      if (event.target.checked && exportFormat !== "glb" && exportFormat !== "fbx") {
                        setEngineFormat(exportEngine);
                      }
                    }} />
                  Include current version's LODs
                </label>
                {!hasCurrentLods && <p className="text-[11px] text-stone">Generate this version's LODs in Doctor first.</p>}
              </div>

              <div className="space-y-1.5">
                <label className="font-medium text-marble-dim">Asset format</label>
                <div className="flex gap-4">
                  {(exportLods ? ['glb', 'fbx'] : ['glb', 'gltf', 'fbx', 'obj']).map((fmt) => (
                    <label key={fmt} className="flex cursor-pointer items-center gap-2 text-marble">
                      <input
                        type="radio"
                        name="exportFormat"
                        checked={exportFormat === fmt}
                        onChange={() => setExportFormat(fmt)}
                        className="accent-gold"
                      />
                      <span className="font-mono uppercase">{fmt}</span>
                    </label>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="font-medium text-marble-dim">Destination directory</label>
                <input
                  type="text"
                  placeholder="Default project export folder…"
                  value={exportDestDir}
                  onChange={(e) => setExportDestDir(e.target.value)}
                  className="field font-mono text-xs"
                />
              </div>

              {exportResult && (
                <div className="space-y-1.5 rounded-md border border-laurel/30 bg-laurel/10 p-3">
                  <div className="flex items-center gap-1.5 font-medium text-laurel" role="status">
                    <CheckCircle2 className="h-4 w-4" />
                    {exportResult.exported_lods?.length
                      ? `Exported ${exportResult.exported_lods.length} levels for ${exportResult.engine}`
                      : `Exported for ${exportResult.engine}`}
                  </div>
                  <div className="space-y-0.5 text-[11px] text-marble-dim">
                    <div>Destination: <span className="font-mono text-marble">{exportResult.destination_dir || 'Default'}</span></div>
                    <div>Files: <span className="font-mono text-marble-dim">{exportResult.exported_files?.join(', ') || 'None'}</span></div>
                    {exportResult.collision && (
                      <div>
                        Collision: <span className="text-marble">{exportResult.collision.hulls} hull{exportResult.collision.hulls === 1 ? "" : "s"}</span>
                        {" "}<span className="font-mono text-marble-dim">
                          {exportResult.collision.embedded_in
                            ? `in ${exportResult.collision.embedded_in} as ${exportResult.collision.naming}`
                            : `${exportResult.collision.file} · ${exportResult.collision.naming}`}
                        </span>
                      </div>
                    )}
                    {Boolean(exportResult.exported_textures?.length) && (
                      <div>PBR texture files: <span className="font-mono text-marble-dim">{exportResult.exported_textures?.length}</span></div>
                    )}
                    {exportResult.metadata_created && exportResult.metadata_created.length > 0 && (
                      <div>Metadata: <span className="font-mono text-gold-light">{exportResult.metadata_created.join(', ')}</span></div>
                    )}
                  </div>
                </div>
              )}
            </div>

            <div className="flex justify-end gap-2.5 border-t border-white/[0.08] pt-3">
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
                size="sm"
                disabled={isExporting || doctorBusy || (exportLods && !hasCurrentLods)}
                onClick={handleExportAsset}
              >
                <Download className="h-3.5 w-3.5" />
                {isExporting ? 'Exporting…' : exportLods ? 'Export LOD bundle' : 'Export asset'}
              </Button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
