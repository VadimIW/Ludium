import { useEffect, useMemo, useState } from 'react';
import { Card } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { useGenerationStore } from '@/stores/generation';
import { useProjectStore } from '@/stores/project';
import { useAssetStore } from '@/stores/asset';
import {
  Sparkles,
  Server,
  RefreshCw,
  Clock,
  CheckCircle2,
  AlertCircle,
  Eye,
  Box,
  Upload,
  Wand2,
  X,
} from 'lucide-react';
import { LazyModelViewer3D } from '@/components/LazyModelViewer3D';
import { PageHeader, SectionHeading } from '@/components/roman/ornaments';
import {
  api,
  TERMINAL_JOB_STATUSES,
  type AssetCategory,
  type AssetType,
  type CompiledPrompts,
} from '@/lib/api';

const NEW_ASSET = '__new__';

const TYPE_FOR_CATEGORY: Record<string, AssetType> = {
  Props: 'Prop',
  Weapons: 'Weapon',
  Characters: 'Character',
  Environment: 'Environment',
  Buildings: 'Building',
  Vehicles: 'Vehicle',
};

export default function Generations() {
  const currentProject = useProjectStore((s) => s.currentProject);
  const { assets, loadAssets, createAsset } = useAssetStore();
  const { jobs, geometryHealth, isLoading, checkWorkers, loadJobs, generateAsset, cancelJob } =
    useGenerationStore();

  const [genMode, setGenMode] = useState<'image-to-3d' | 'reference-2d'>('image-to-3d');
  const [isGenerating, setIsGenerating] = useState(false);
  const [genMessage, setGenMessage] = useState<string | null>(null);
  const [previewAssetId, setPreviewAssetId] = useState<string | null>(null);
  const [previewModel, setPreviewModel] = useState<ArrayBuffer | null>(null);
  const [geometryEndpoint, setGeometryEndpoint] = useState<string>(
    () => localStorage.getItem('ludium_geometry_url') || 'http://127.0.0.1:8001'
  );

  const [uploadedImageBase64, setUploadedImageBase64] = useState<string | null>(null);
  const [uploadedImageName, setUploadedImageName] = useState<string | null>(null);
  const [imageSeed, setImageSeed] = useState<number | undefined>(undefined);
  const [isDragging, setIsDragging] = useState(false);
  const [targetAssetId, setTargetAssetId] = useState<string>(NEW_ASSET);
  const [newAssetName, setNewAssetName] = useState('');
  const [newAssetCategory, setNewAssetCategory] = useState<AssetCategory>('Props');

  const [conceptDescription, setConceptDescription] = useState('');
  const [conceptCategory, setConceptCategory] = useState('Props');
  const [compiledPrompts, setCompiledPrompts] = useState<CompiledPrompts | null>(null);
  const [isCompiling, setIsCompiling] = useState(false);

  const assetNames = useMemo(() => new Map(assets.map((a) => [a.id, a.name])), [assets]);
  const anyJobActive = jobs.some((j) => !TERMINAL_JOB_STATUSES.includes(j.status));

  useEffect(() => {
    api.settings
      .getAll()
      .then((s) => {
        if (s.geometry_url) setGeometryEndpoint(s.geometry_url);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    checkWorkers();
    if (currentProject) {
      loadJobs(currentProject.id);
      loadAssets(currentProject.id);
    }
  }, [currentProject, checkWorkers, loadJobs, loadAssets]);

  useEffect(() => {
    if (!currentProject || !anyJobActive) return;
    const timer = setInterval(() => {
      if (document.hidden) return;
      loadJobs(currentProject.id);
      loadAssets(currentProject.id);
      checkWorkers();
    }, 3000);
    return () => clearInterval(timer);
  }, [currentProject, anyJobActive, loadJobs, loadAssets, checkWorkers]);

  useEffect(() => {
    let cancelled = false;
    if (previewAssetId) {
      api.assets
        .getModelData({ assetId: previewAssetId })
        .then((data) => {
          if (!cancelled) setPreviewModel(data);
        })
        .catch(() => {
          if (!cancelled) setPreviewModel(null);
        });
    } else {
      setPreviewModel(null);
    }
    return () => {
      cancelled = true;
    };
  }, [previewAssetId]);

  const handleImageFile = (file: File) => {
    if (!file.type.startsWith('image/')) {
      setGenMessage('Please choose an image file (PNG, JPG, WEBP).');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      setUploadedImageBase64(reader.result as string);
      setUploadedImageName(file.name);
      if (!newAssetName) {
        setNewAssetName(file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' '));
      }
    };
    reader.readAsDataURL(file);
  };

  const handleGenerate = async () => {
    if (!uploadedImageBase64 || !currentProject) return;
    setIsGenerating(true);
    setGenMessage(null);
    try {
      let assetId = targetAssetId;
      if (assetId === NEW_ASSET) {
        const name = newAssetName.trim();
        if (!name) {
          setGenMessage('Give the new asset a name.');
          return;
        }
        const asset = await createAsset(
          currentProject.id,
          name,
          TYPE_FOR_CATEGORY[newAssetCategory] ?? 'Prop',
          newAssetCategory
        );
        assetId = asset.id;
        setTargetAssetId(asset.id);
      }
      const job = await generateAsset({
        assetId,
        projectId: currentProject.id,
        imagesBase64: [uploadedImageBase64],
        filenames: [uploadedImageName || 'reference.png'],
        seed: imageSeed,
      });
      setGenMessage(`Queued job ${job.id.slice(0, 8)}…. The model saves to the asset automatically when done.`);
    } catch (err: any) {
      setGenMessage(`Failed: ${err.message || err}`);
    } finally {
      setIsGenerating(false);
    }
  };

  const handleCompileReference = async () => {
    if (!conceptDescription.trim() || !currentProject) return;
    setIsCompiling(true);
    try {
      const spec = await api.planner.generateAssetSpec({
        projectId: currentProject.id,
        title: conceptDescription,
        category: conceptCategory,
      });
      const compiled = await api.planner.compileAssetPrompt({ projectId: currentProject.id, spec });
      setCompiledPrompts(compiled);
    } catch (err: any) {
      setGenMessage(`Prompt compilation failed: ${err.message || err}`);
    } finally {
      setIsCompiling(false);
    }
  };

  const handleCancel = async (jobId: string) => {
    if (!currentProject) return;
    try {
      await cancelJob(jobId, currentProject.id);
    } catch (err: any) {
      setGenMessage(`Cancel failed: ${err.message || err}`);
    }
  };

  return (
    <div className="flex flex-1 flex-col overflow-y-auto">
      <PageHeader
        sticky
        title="Generations"
        subtitle="Turn approved reference images into versioned, inspected 3D geometry."
        meta={anyJobActive ? <Badge variant="generating">Running</Badge> : undefined}
        actions={
          <Button
            variant="secondary"
            size="sm"
            onClick={() => {
              checkWorkers();
              if (currentProject) loadJobs(currentProject.id);
            }}
            disabled={isLoading}
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? 'animate-spin' : ''}`} />
            Refresh
          </Button>
        }
      />

      <div className="mx-auto w-full max-w-5xl space-y-6 p-6">
        {/* Single compact worker status bar */}
        <div className="panel flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-xs">
          <div className="flex flex-wrap items-center gap-3">
            <Server className="h-4 w-4 text-stone" />
            <span className="font-medium text-marble">Geometry worker</span>
            <Badge variant={geometryHealth ? 'online' : 'failed'}>
              {geometryHealth ? 'Online' : 'Offline'}
            </Badge>
            <span className="font-mono text-[11px] text-stone">{geometryEndpoint}</span>
          </div>

          {geometryHealth ? (
            <div className="flex flex-wrap items-center gap-4 text-marble-dim">
              <span>{geometryHealth.gpu_available ? 'NVIDIA GPU ready' : 'No GPU detected'}</span>
              <span className="font-mono text-[11px] text-marble">
                VRAM {Math.round(geometryHealth.vram_used_mb)} / {Math.round(geometryHealth.vram_total_mb)} MB
              </span>
            </div>
          ) : (
            <span className="text-marble-dim">
              Start with{' '}
              <code className="rounded bg-obsidian px-1.5 py-0.5 font-mono text-[11px] text-marble">
                docker compose -f docker/docker-compose.yml up -d direct3d
              </code>
            </span>
          )}
        </div>

        {/* Generation panel */}
        <Card className="space-y-5 p-5">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.07] pb-3.5">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-marble">
              <Sparkles className="h-4 w-4 text-gold" />
              New generation
            </h2>

            <div className="flex items-center gap-1 rounded-md border border-white/[0.08] bg-obsidian p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setGenMode('image-to-3d')}
                className={`flex items-center gap-1.5 rounded px-3 py-1 transition-colors ${
                  genMode === 'image-to-3d'
                    ? 'bg-white/[0.1] font-medium text-marble'
                    : 'text-marble-dim hover:text-marble'
                }`}
              >
                <Upload className="h-3 w-3" />
                Image-to-3D
              </button>
              <button
                type="button"
                onClick={() => setGenMode('reference-2d')}
                className={`flex items-center gap-1.5 rounded px-3 py-1 transition-colors ${
                  genMode === 'reference-2d'
                    ? 'bg-white/[0.1] font-medium text-marble'
                    : 'text-marble-dim hover:text-marble'
                }`}
              >
                <Wand2 className="h-3 w-3" />
                Reference prompt
              </button>
            </div>
          </div>

          {genMode === 'image-to-3d' && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center gap-2.5 text-xs">
                <span className="font-medium text-marble-dim">Target asset:</span>
                <select
                  value={targetAssetId}
                  onChange={(e) => setTargetAssetId(e.target.value)}
                  className="field h-9 w-auto py-0 text-xs"
                >
                  <option value={NEW_ASSET}>+ New asset</option>
                  {assets.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.name} ({a.status})
                    </option>
                  ))}
                </select>
                {targetAssetId === NEW_ASSET && (
                  <>
                    <Input
                      value={newAssetName}
                      onChange={(e) => setNewAssetName(e.target.value)}
                      placeholder="Asset name"
                      className="h-9 w-52 text-xs"
                    />
                    <select
                      value={newAssetCategory}
                      onChange={(e) => setNewAssetCategory(e.target.value as AssetCategory)}
                      className="field h-9 w-auto py-0 text-xs"
                    >
                      {Object.keys(TYPE_FOR_CATEGORY).map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </>
                )}
              </div>

              {uploadedImageBase64 ? (
                <div className="flex items-center justify-between gap-4 rounded-md border border-gold/40 bg-obsidian p-3.5">
                  <div className="flex items-center gap-3">
                    <img
                      src={uploadedImageBase64}
                      alt="Upload preview"
                      className="h-14 w-14 rounded border border-white/10 object-cover"
                    />
                    <span className="text-sm font-medium text-marble">{uploadedImageName || 'image.png'}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setUploadedImageBase64(null);
                      setUploadedImageName(null);
                    }}
                    className="rounded p-1 text-marble-dim transition-colors hover:text-crimson-light"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              ) : (
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setIsDragging(false);
                    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                      handleImageFile(e.dataTransfer.files[0]);
                    }
                  }}
                  className={`cursor-pointer rounded-md border border-dashed p-7 text-center transition-colors ${
                    isDragging
                      ? 'border-gold bg-gold/10'
                      : 'border-white/15 bg-obsidian hover:border-white/30'
                  }`}
                >
                  <input
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    onChange={(e) => {
                      if (e.target.files && e.target.files[0]) {
                        handleImageFile(e.target.files[0]);
                      }
                    }}
                    className="hidden"
                    id="image-dropzone-input"
                  />
                  <label htmlFor="image-dropzone-input" className="block cursor-pointer space-y-1.5">
                    <Upload className="mx-auto h-6 w-6 text-stone" />
                    <p className="text-sm font-medium text-marble">
                      Drop a reference image here, or <span className="text-gold-light underline">browse files</span>
                    </p>
                    <p className="text-xs text-stone">
                      PNG, JPG, WEBP · single object on a clean background works best
                    </p>
                  </label>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                <div className="flex items-center gap-2">
                  <span className="text-xs text-marble-dim">Seed (optional):</span>
                  <input
                    type="number"
                    placeholder="Random"
                    value={imageSeed ?? ''}
                    onChange={(e) => setImageSeed(e.target.value ? parseInt(e.target.value) : undefined)}
                    className="field h-9 w-28 py-0 font-mono text-xs"
                  />
                </div>

                <Button
                  variant="primary"
                  onClick={handleGenerate}
                  disabled={isGenerating || !uploadedImageBase64 || !currentProject}
                >
                  <Sparkles className="h-4 w-4" />
                  {isGenerating ? 'Queuing…' : 'Generate 3D'}
                </Button>
              </div>
            </div>
          )}

          {genMode === 'reference-2d' && (
            <div className="space-y-4">
              <p className="text-xs text-marble-dim">
                Compile a style-aware reference prompt from your project guide, render it with the image worker, then use it for geometry generation.
              </p>
              <div className="space-y-1.5">
                <label className="text-xs font-medium text-marble-dim">Concept description</label>
                <textarea
                  rows={2}
                  value={conceptDescription}
                  onChange={(e) => setConceptDescription(e.target.value)}
                  placeholder="e.g. Oak barrel with iron bands, slightly worn"
                  className="field resize-none text-xs leading-relaxed"
                />
              </div>

              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className="text-xs text-marble-dim">Category:</span>
                  <select
                    value={conceptCategory}
                    onChange={(e) => setConceptCategory(e.target.value)}
                    className="field h-9 w-auto py-0 text-xs"
                  >
                    {Object.keys(TYPE_FOR_CATEGORY).map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </div>

                <Button
                  variant="secondary"
                  size="sm"
                  onClick={handleCompileReference}
                  disabled={isCompiling || !conceptDescription.trim()}
                >
                  <Wand2 className="h-3.5 w-3.5" />
                  {isCompiling ? 'Compiling…' : 'Compile prompts'}
                </Button>
              </div>

              {compiledPrompts && (
                <div className="space-y-2.5 border-t border-white/[0.07] pt-3">
                  <div className="space-y-1 rounded-md border border-white/[0.07] bg-obsidian p-3">
                    <span className="text-xs font-medium text-purple">Reference image prompt</span>
                    <p className="font-mono text-xs text-marble">{compiledPrompts.reference_image_prompt}</p>
                  </div>
                  <div className="space-y-1 rounded-md border border-white/[0.07] bg-obsidian p-3">
                    <span className="text-xs font-medium text-stone">Negative prompt</span>
                    <p className="font-mono text-xs text-marble-dim">{compiledPrompts.negative_prompt}</p>
                  </div>
                </div>
              )}
            </div>
          )}

          {genMessage && <p className="font-mono text-xs text-gold-light">{genMessage}</p>}
        </Card>

        {/* 3D preview of a finished asset */}
        {previewAssetId && (
          <Card className="space-y-3 p-5">
            <div className="flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-marble">
                <Box className="h-4 w-4 text-gold" />
                {assetNames.get(previewAssetId) ?? 'Asset'} — current version
              </h2>
              <Button variant="ghost" size="sm" onClick={() => setPreviewAssetId(null)}>
                Close preview
              </Button>
            </div>
            <div className="h-80 w-full overflow-hidden rounded-md border border-white/[0.08] bg-obsidian">
              <LazyModelViewer3D
                modelData={previewModel}
                assetName={assetNames.get(previewAssetId)}
                className="h-full w-full"
              />
            </div>
          </Card>
        )}

        {/* Jobs Queue */}
        <div className="space-y-3">
          <SectionHeading
            title={`Queue & history (${jobs.length})`}
            icon={<Clock className="h-4 w-4" />}
          />

          {jobs.length === 0 ? (
            <div className="panel p-8 text-center">
              <p className="text-sm font-medium text-marble">No generation jobs yet</p>
              <p className="mt-1 text-xs text-stone">
                Upload a reference image above or generate directly from Asset Studio.
              </p>
            </div>
          ) : (
            <div className="space-y-2.5">
              {jobs.map((job) => {
                const active = !TERMINAL_JOB_STATUSES.includes(job.status);
                return (
                  <Card key={job.id} className="space-y-2 p-4">
                    <div className="flex items-center justify-between gap-3">
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-sm font-medium text-marble">
                            {(job.asset_id && assetNames.get(job.asset_id)) || 'Unknown asset'}
                          </span>
                          <span className="font-mono text-[10px] text-stone">{job.id.slice(0, 8)}</span>
                          <Badge variant={job.status.toLowerCase()}>{job.status}</Badge>
                        </div>
                        <div className="text-xs text-stone">
                          {job.job_type} · <span className="font-mono text-marble-dim">{Math.round(job.progress * 100)}%</span>
                          {' · '}
                          {new Date(job.created_at).toLocaleString()}
                        </div>
                      </div>

                      <div className="flex shrink-0 items-center gap-2.5">
                        {job.status === 'Ready' && job.asset_id && (
                          <>
                            <Button
                              variant="secondary"
                              size="sm"
                              onClick={() =>
                                setPreviewAssetId(previewAssetId === job.asset_id ? null : job.asset_id!)
                              }
                            >
                              <Eye className="h-3.5 w-3.5" />
                              {previewAssetId === job.asset_id ? 'Hide 3D' : 'Preview 3D'}
                            </Button>
                            <CheckCircle2 className="h-4 w-4 text-laurel" />
                          </>
                        )}
                        {job.status === 'Failed' && <AlertCircle className="h-4 w-4 text-crimson-light" />}
                        {active && (
                          <Button variant="ghost" size="sm" onClick={() => handleCancel(job.id)}>
                            <X className="h-3.5 w-3.5" />
                            Cancel
                          </Button>
                        )}
                      </div>
                    </div>
                    {active && (
                      <div className="h-1.5 overflow-hidden rounded-full bg-obsidian">
                        <div
                          className="h-full bg-gold transition-all"
                          style={{ width: `${Math.round(job.progress * 100)}%` }}
                        />
                      </div>
                    )}
                    {job.error && job.status !== 'Ready' && (
                      <p className="break-words font-mono text-xs text-crimson-light">{job.error}</p>
                    )}
                  </Card>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
