import { useEffect, useMemo, useState } from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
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
import {
  api,
  TERMINAL_JOB_STATUSES,
  type AssetCategory,
  type AssetType,
  type CompiledPrompts,
} from '@/lib/api';

const NEW_ASSET = '__new__';

/** Asset type implied by a category when creating an asset from this page */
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
  const { jobs, trellisHealth, isLoading, checkWorkers, loadJobs, generateAsset, cancelJob } =
    useGenerationStore();

  const [genMode, setGenMode] = useState<'image-to-3d' | 'reference-2d'>('image-to-3d');
  const [isGenerating, setIsGenerating] = useState(false);
  const [genMessage, setGenMessage] = useState<string | null>(null);
  const [previewAssetId, setPreviewAssetId] = useState<string | null>(null);
  const [previewModel, setPreviewModel] = useState<ArrayBuffer | null>(null);

  // Image-to-3D state
  const [uploadedImageBase64, setUploadedImageBase64] = useState<string | null>(null);
  const [uploadedImageName, setUploadedImageName] = useState<string | null>(null);
  const [imageSeed, setImageSeed] = useState<number | undefined>(undefined);
  const [isDragging, setIsDragging] = useState(false);
  const [targetAssetId, setTargetAssetId] = useState<string>(NEW_ASSET);
  const [newAssetName, setNewAssetName] = useState('');
  const [newAssetCategory, setNewAssetCategory] = useState<AssetCategory>('Props');

  // Prompt compiler state
  const [conceptDescription, setConceptDescription] = useState('');
  const [conceptCategory, setConceptCategory] = useState('Props');
  const [compiledPrompts, setCompiledPrompts] = useState<CompiledPrompts | null>(null);
  const [isCompiling, setIsCompiling] = useState(false);

  const assetNames = useMemo(() => new Map(assets.map((a) => [a.id, a.name])), [assets]);
  const anyJobActive = jobs.some((j) => !TERMINAL_JOB_STATUSES.includes(j.status));

  useEffect(() => {
    checkWorkers();
    if (currentProject) {
      loadJobs(currentProject.id);
      loadAssets(currentProject.id);
    }
  }, [currentProject, checkWorkers, loadJobs, loadAssets]);

  // The backend runs generations; just follow their progress while any is active
  useEffect(() => {
    if (!currentProject || !anyJobActive) return;
    const timer = setInterval(() => {
      if (document.hidden) return; // minimized / hidden window: refresh once visible again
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
      setGenMessage(
        `Queued as job ${job.id.slice(0, 8)}…. The model is saved to the asset automatically when it finishes.`
      );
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
      // An unsaved spec (no asset id) carries the art style and budgets into the prompt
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
    <div className="flex-1 overflow-auto p-8 space-y-8 bg-obsidian text-marble">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="font-display text-3xl font-bold text-gold tracking-wider">
            AI GENERATION DOCK
          </h1>
          <p className="text-sm text-marble-dim mt-1">
            Local TRELLIS image-to-3D worker (Docker, port 8001)
          </p>
        </div>
        <Button
          variant="secondary"
          size="sm"
          onClick={() => {
            checkWorkers();
            if (currentProject) loadJobs(currentProject.id);
          }}
          disabled={isLoading}
        >
          <RefreshCw className={`h-4 w-4 mr-2 ${isLoading ? 'animate-spin' : ''}`} />
          Refresh Status
        </Button>
      </div>

      {/* Worker health */}
      <Card className="bg-obsidian-lighter border-bronze/30">
        <CardHeader className="flex flex-row items-center justify-between pb-2">
          <div className="flex items-center gap-3">
            <Server className="h-5 w-5 text-gold" />
            <div>
              <CardTitle className="text-base text-marble">TRELLIS Worker</CardTitle>
              <span className="text-xs text-marble-dim font-mono">http://localhost:8001</span>
            </div>
          </div>
          <Badge variant={trellisHealth ? 'online' : 'failed'}>
            {trellisHealth ? 'ONLINE' : 'OFFLINE'}
          </Badge>
        </CardHeader>
        <CardContent className="pt-2 text-xs space-y-2">
          {trellisHealth ? (
            <>
              <div className="flex justify-between text-marble-dim">
                <span>Model in VRAM:</span>
                <span className="text-marble font-medium">
                  {trellisHealth.model_loaded ? 'Yes (generation running)' : 'No (loaded per job)'}
                </span>
              </div>
              <div className="flex justify-between text-marble-dim">
                <span>GPU:</span>
                <span className="text-marble font-medium">
                  {trellisHealth.gpu_available ? 'NVIDIA GPU available' : 'No GPU visible to the worker'}
                </span>
              </div>
              <div className="flex justify-between text-marble-dim">
                <span>Device VRAM in use:</span>
                <span className="text-marble font-medium">
                  {`${Math.round(trellisHealth.vram_used_mb)} MB / ${Math.round(trellisHealth.vram_total_mb)} MB`}
                </span>
              </div>
            </>
          ) : (
            <p className="text-marble-dim">
              Not reachable. Start it with{' '}
              <code className="font-mono text-marble">docker compose -f docker/docker-compose.yml up -d trellis</code>
            </p>
          )}
        </CardContent>
      </Card>

      {/* Generation panel */}
      <Card className="bg-obsidian-lighter border-bronze/30 p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-bronze/20 pb-3">
          <h2 className="text-lg font-display font-semibold text-gold flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-gold" />
            Generation Pipeline Dock
          </h2>

          <div className="flex items-center gap-1.5 p-1 bg-obsidian rounded border border-bronze/30 text-xs">
            <button
              onClick={() => setGenMode('image-to-3d')}
              className={`px-3 py-1 rounded transition-colors flex items-center gap-1.5 ${
                genMode === 'image-to-3d'
                  ? 'bg-gold text-obsidian font-semibold'
                  : 'text-marble-dim hover:text-marble'
              }`}
            >
              <Upload className="w-3 h-3" />
              Image-to-3D
            </button>
            <button
              onClick={() => setGenMode('reference-2d')}
              className={`px-3 py-1 rounded transition-colors flex items-center gap-1.5 ${
                genMode === 'reference-2d'
                  ? 'bg-gold text-obsidian font-semibold'
                  : 'text-marble-dim hover:text-marble'
              }`}
            >
              <Wand2 className="w-3 h-3" />
              Reference Prompt
            </button>
          </div>
        </div>

        {genMode === 'image-to-3d' && (
          <div className="space-y-4">
            {/* Target asset */}
            <div className="flex flex-wrap items-center gap-3 text-xs">
              <span className="text-marble-dim uppercase font-semibold">Target asset:</span>
              <select
                value={targetAssetId}
                onChange={(e) => setTargetAssetId(e.target.value)}
                className="bg-obsidian border border-bronze/30 rounded px-2 py-1 text-xs text-marble"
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
                    className="w-56 h-7 bg-obsidian border-bronze/30 text-xs"
                  />
                  <select
                    value={newAssetCategory}
                    onChange={(e) => setNewAssetCategory(e.target.value as AssetCategory)}
                    className="bg-obsidian border border-bronze/30 rounded px-2 py-1 text-xs text-marble"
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

            <label className="text-xs font-semibold uppercase text-marble-dim">Reference image</label>
            {uploadedImageBase64 ? (
              <div className="p-4 rounded-lg bg-obsidian border border-gold/40 flex items-center justify-between gap-4">
                <div className="flex items-center gap-3">
                  <img
                    src={uploadedImageBase64}
                    alt="Upload preview"
                    className="w-16 h-16 object-cover rounded border border-bronze/40"
                  />
                  <span className="text-sm font-semibold text-marble">{uploadedImageName || 'image.png'}</span>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setUploadedImageBase64(null);
                    setUploadedImageName(null);
                  }}
                  className="p-1 rounded text-marble-dim hover:text-crimson transition-colors"
                >
                  <X className="w-5 h-5" />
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
                className={`p-8 border-2 border-dashed rounded-lg text-center cursor-pointer transition-colors ${
                  isDragging ? 'border-gold bg-gold/10' : 'border-bronze/30 hover:border-gold/50 bg-obsidian/40'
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
                <label htmlFor="image-dropzone-input" className="cursor-pointer block space-y-2">
                  <Upload className="w-8 h-8 text-gold mx-auto" />
                  <p className="text-sm font-medium text-marble">
                    Drop a reference image here, or <span className="text-gold underline">browse files</span>
                  </p>
                  <p className="text-xs text-marble-dim">
                    PNG, JPG, WEBP. One object, plain background works best.
                  </p>
                </label>
              </div>
            )}

            <div className="flex items-center justify-between pt-2">
              <div className="flex items-center gap-2">
                <span className="text-xs text-marble-dim">Seed (optional):</span>
                <input
                  type="number"
                  placeholder="Random"
                  value={imageSeed ?? ''}
                  onChange={(e) => setImageSeed(e.target.value ? parseInt(e.target.value) : undefined)}
                  className="w-24 px-2 py-1 bg-obsidian border border-bronze/30 rounded text-xs text-marble font-mono"
                />
              </div>

              <Button
                variant="primary"
                onClick={handleGenerate}
                disabled={isGenerating || !uploadedImageBase64 || !currentProject}
                className="gap-2"
              >
                <Sparkles className="w-4 h-4" />
                {isGenerating ? 'Queuing...' : 'Generate 3D with TRELLIS'}
              </Button>
            </div>
          </div>
        )}

        {genMode === 'reference-2d' && (
          <div className="space-y-4">
            <p className="text-xs text-marble-dim">
              Ludium does not generate reference images yet. Compile a prompt here, create the image
              with your image generator of choice, then use it in Image-to-3D.
            </p>
            <div className="space-y-1.5">
              <label className="text-xs font-semibold uppercase text-marble-dim">Concept Description</label>
              <textarea
                rows={2}
                value={conceptDescription}
                onChange={(e) => setConceptDescription(e.target.value)}
                placeholder="e.g. Oak barrel with iron bands, slightly worn"
                className="w-full px-3 py-2 bg-obsidian border border-bronze/30 rounded text-xs text-marble focus:outline-none focus:border-gold resize-none"
              />
            </div>

            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="text-xs text-marble-dim">Category:</span>
                <select
                  value={conceptCategory}
                  onChange={(e) => setConceptCategory(e.target.value)}
                  className="bg-obsidian border border-bronze/30 rounded px-2 py-1 text-xs text-marble"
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
                className="border-gold/40 text-gold hover:bg-gold/10"
              >
                <Wand2 className="w-3.5 h-3.5 mr-1" />
                {isCompiling ? 'Compiling Prompts...' : 'Compile Prompts'}
              </Button>
            </div>

            {compiledPrompts && (
              <div className="space-y-3 pt-3 border-t border-bronze/20">
                <div className="p-3 rounded bg-obsidian border border-bronze/20 space-y-1.5">
                  <span className="text-xs font-bold text-purple">Reference Image Prompt</span>
                  <p className="text-xs text-marble font-mono">{compiledPrompts.reference_image_prompt}</p>
                </div>
                <div className="p-3 rounded bg-obsidian border border-bronze/20 space-y-1.5">
                  <span className="text-xs font-bold text-stone">Negative Prompt</span>
                  <p className="text-xs text-stone font-mono">{compiledPrompts.negative_prompt}</p>
                </div>
              </div>
            )}
          </div>
        )}

        {genMessage && <p className="text-xs text-gold/90 font-mono">{genMessage}</p>}
      </Card>

      {/* 3D preview of a finished asset */}
      {previewAssetId && (
        <Card className="bg-obsidian-lighter border-bronze/40 p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-display font-semibold text-gold flex items-center gap-2">
              <Box className="h-5 w-5 text-gold" />
              {assetNames.get(previewAssetId) ?? 'Asset'}: current version
            </h2>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setPreviewAssetId(null)}
              className="text-xs text-stone hover:text-marble"
            >
              Close Preview
            </Button>
          </div>
          <div className="w-full h-80 rounded-lg overflow-hidden border border-bronze/20 bg-obsidian">
            <LazyModelViewer3D
              modelData={previewModel}
              assetName={assetNames.get(previewAssetId)}
              className="w-full h-full"
            />
          </div>
        </Card>
      )}

      {/* Jobs */}
      <div className="space-y-4">
        <h2 className="text-lg font-display font-semibold text-gold flex items-center gap-2">
          <Clock className="h-5 w-5 text-stone" />
          Generation Queue &amp; History
        </h2>

        {jobs.length === 0 ? (
          <div className="rounded-lg border border-bronze/20 bg-obsidian-lighter/40 p-8 text-center text-marble-dim">
            <p className="text-sm">No generation jobs yet.</p>
            <p className="text-xs text-stone mt-1">
              Generate from a reference image above or from the Asset Studio.
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {jobs.map((job) => {
              const active = !TERMINAL_JOB_STATUSES.includes(job.status);
              return (
                <Card key={job.id} className="bg-obsidian-lighter border-bronze/20 p-4 space-y-2">
                  <div className="flex items-center justify-between">
                    <div className="space-y-1">
                      <div className="flex items-center gap-2">
                        <span className="text-sm text-marble font-semibold">
                          {(job.asset_id && assetNames.get(job.asset_id)) || 'Unknown asset'}
                        </span>
                        <span className="font-mono text-[10px] text-stone">{job.id.slice(0, 8)}</span>
                        <Badge variant={job.status.toLowerCase() as any}>{job.status.toUpperCase()}</Badge>
                      </div>
                      <div className="text-xs text-marble-dim">
                        {job.job_type} | <span className="text-gold font-mono">{Math.round(job.progress * 100)}%</span>
                        {' | '}
                        {new Date(job.created_at).toLocaleString()}
                      </div>
                    </div>

                    <div className="flex items-center gap-3">
                      {job.status === 'Ready' && job.asset_id && (
                        <>
                          <Button
                            variant="secondary"
                            size="sm"
                            onClick={() =>
                              setPreviewAssetId(previewAssetId === job.asset_id ? null : job.asset_id!)
                            }
                            className="text-xs py-1 px-3 border-bronze/40 text-marble hover:text-gold"
                          >
                            <Eye className="h-3.5 w-3.5 mr-1" />
                            {previewAssetId === job.asset_id ? 'Hide 3D' : 'Preview 3D'}
                          </Button>
                          <CheckCircle2 className="h-5 w-5 text-laurel" />
                        </>
                      )}
                      {job.status === 'Failed' && <AlertCircle className="h-5 w-5 text-crimson" />}
                      {active && (
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => handleCancel(job.id)}
                          className="text-xs text-stone hover:text-crimson"
                        >
                          <X className="h-3.5 w-3.5 mr-1" />
                          Cancel
                        </Button>
                      )}
                    </div>
                  </div>
                  {active && (
                    <div className="h-1.5 bg-obsidian rounded overflow-hidden">
                      <div
                        className="h-full bg-gold transition-all"
                        style={{ width: `${Math.round(job.progress * 100)}%` }}
                      />
                    </div>
                  )}
                  {job.error && job.status !== 'Ready' && (
                    <p className="text-xs text-crimson font-mono break-words">{job.error}</p>
                  )}
                </Card>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
