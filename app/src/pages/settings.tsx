import { useState, useEffect } from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';
import { Tabs } from '@/components/ui/tabs';
import { PageHeader } from '@/components/roman/ornaments';
import { WorkerEndpointSettings } from '@/components/WorkerEndpointSettings';
import { useProjectStore } from '@/stores/project';
import { useGenerationStore } from '@/stores/generation';
import {
  Folder,
  Server,
  Bot,
  Wrench,
  CheckCircle2,
  Save,
  RefreshCw,
  Zap,
  Activity,
  ArrowLeftRight,
} from 'lucide-react';
import {
  api,
  type GameEngine,
  type ProjectStage,
  type RuntimeHealthReport,
  type GpuStatusResponse,
} from '@/lib/api';

const SETTINGS_TABS = [
  { id: 'project', label: 'Project' },
  { id: 'llm', label: 'AI & LLM' },
  { id: 'generation', label: 'Generation Workers' },
  { id: 'blender', label: 'Blender & Doctor' },
];

const GEOMETRY_ENDPOINT = 'http://127.0.0.1:8001';
const IMAGE_ENDPOINT = 'http://127.0.0.1:8005';
// Earlier versions stored the SDXL worker's default port on every save.
const LEGACY_IMAGE_ENDPOINTS = ['http://127.0.0.1:8003', 'http://localhost:8003'];

function storedImageEndpoint() {
  const stored = localStorage.getItem('ludium_image_gen_url');
  if (stored === null) return IMAGE_ENDPOINT;
  return LEGACY_IMAGE_ENDPOINTS.includes(stored.trim().replace(/\/+$/, '')) ? IMAGE_ENDPOINT : stored;
}

function defaultLlmEndpoint(provider: string) {
  if (provider === 'llamacpp') return 'http://127.0.0.1:8080/v1';
  if (provider === 'openai') return 'https://api.openai.com/v1';
  return 'http://127.0.0.1:11434';
}

function savedWorkerAddresses(serialized: string | undefined, current: string) {
  let addresses: string[] = [];
  try {
    const parsed: unknown = JSON.parse(serialized ?? '[]');
    if (Array.isArray(parsed)) addresses = parsed.filter((url): url is string => typeof url === 'string');
  } catch {
    // Older settings or a malformed history still have the active address.
  }
  return [...new Set([current, ...addresses].map((url) => url.trim().replace(/\/+$/, '')).filter(Boolean))];
}

type ModelCatalog = {
  provider: string;
  endpoint: string;
  apiKey: string;
  models?: string[];
  error?: string;
};

export default function Settings() {
  const { currentProject, updateProject } = useProjectStore();
  const checkWorkers = useGenerationStore((state) => state.checkWorkers);

  const [activeTab, setActiveTab] = useState('project');
  const [isSaving, setIsSaving] = useState(false);
  const [saveSuccess, setSaveSuccess] = useState(false);

  const [projectName, setProjectName] = useState('');
  const [projectDesc, setProjectDesc] = useState('');
  const [engine, setEngine] = useState<GameEngine>('Godot');
  const [stage, setStage] = useState<ProjectStage>('Prototype');
  const [projectPath, setProjectPath] = useState('');
  const [assetsPath, setAssetsPath] = useState('');

  const [llmProvider, setLlmProvider] = useState(() => localStorage.getItem('ludium_llm_provider') || 'ollama');
  const [llmEndpoint, setLlmEndpoint] = useState(() => localStorage.getItem('ludium_llm_endpoint') ?? '');
  const [llmModel, setLlmModel] = useState(() => localStorage.getItem('ludium_llm_model') || 'qwen3.5:9b');
  const [llmApiKey, setLlmApiKey] = useState(() => localStorage.getItem('ludium_llm_key') || '');
  const [catalog, setCatalog] = useState<ModelCatalog>();
  const [llmThink, setLlmThink] = useState('false');
  const [assistantTools, setAssistantTools] = useState(true);
  const [llmContextSize, setLlmContextSize] = useState('');
  const [aiProfile, setAiProfile] = useState<'Balanced' | 'Lite' | 'Quality'>('Balanced');

  const [healthReport, setHealthReport] = useState<RuntimeHealthReport | null>(null);
  const [isRunningDiagnostic, setIsRunningDiagnostic] = useState(false);
  const [gpuStatus, setGpuStatus] = useState<GpuStatusResponse | null>(null);
  const [swapMessage, setSwapMessage] = useState<string | null>(null);

  const [geometryUrl, setGeometryUrl] = useState(
    () => localStorage.getItem('ludium_geometry_url') ?? localStorage.getItem('ludium_trellis_url') ?? GEOMETRY_ENDPOINT,
  );
  const [imageGenUrl, setImageGenUrl] = useState(storedImageEndpoint);
  const [multiViewUrl, setMultiViewUrl] = useState('');
  const [geometryAddresses, setGeometryAddresses] = useState<string[]>([]);
  const [imageAddresses, setImageAddresses] = useState<string[]>([]);
  const [vramLimit, setVramLimit] = useState(() => localStorage.getItem('ludium_vram_limit') || '16');

  const [blenderPath, setBlenderPath] = useState(
    () => localStorage.getItem('ludium_blender_path') || 'C:\\Program Files\\Blender Foundation\\Blender 4.2\\blender.exe'
  );
  const [autoRepair, setAutoRepair] = useState(
    () => localStorage.getItem('ludium_auto_repair') !== 'false'
  );
  const [lodRatios, setLodRatios] = useState('1, 0.5, 0.25, 0.1');

  useEffect(() => {
    if (currentProject) {
      setProjectName(currentProject.name || '');
      setProjectDesc(currentProject.description || '');
      setEngine(currentProject.engine || 'Godot');
      setStage(currentProject.stage || 'Prototype');
      setProjectPath(currentProject.project_path || '');
      setAssetsPath(currentProject.assets_path || '');
    }
  }, [currentProject]);

  useEffect(() => {
    api.runtime.getGpuStatus().then(setGpuStatus).catch(console.error);

    api.settings.getAll().then((saved) => {
      if (saved.blender_path) setBlenderPath(saved.blender_path);
      if (saved.vram_limit_mb) setVramLimit(saved.vram_limit_mb);
      if (saved.llm_think) setLlmThink(saved.llm_think);
      if (saved.assistant_tools) setAssistantTools(saved.assistant_tools !== 'false');
      if (saved.llm_context_size) setLlmContextSize(saved.llm_context_size);
      if (saved.llm_provider) setLlmProvider(saved.llm_provider);
      if (saved.llm_model) setLlmModel(saved.llm_model);
      if (saved.llm_base_url !== undefined) setLlmEndpoint(saved.llm_base_url);
      if (saved.llm_api_key) setLlmApiKey(saved.llm_api_key);
      if (saved.geometry_url !== undefined) setGeometryUrl(saved.geometry_url);
      if (saved.image_gen_url !== undefined) setImageGenUrl(saved.image_gen_url);
      if (saved.multi_view_url !== undefined) setMultiViewUrl(saved.multi_view_url);
      setGeometryAddresses(savedWorkerAddresses(saved.geometry_addresses, saved.geometry_url || GEOMETRY_ENDPOINT));
      setImageAddresses(savedWorkerAddresses(saved.image_gen_addresses, saved.image_gen_url || IMAGE_ENDPOINT));
      if (saved.auto_repair) setAutoRepair(saved.auto_repair !== 'false');
      if (saved.lod_ratios) setLodRatios(saved.lod_ratios);
    }).catch(console.warn);
  }, []);

  const modelEndpoint = llmEndpoint.trim() || defaultLlmEndpoint(llmProvider);
  const catalogKey = llmProvider === 'ollama' ? '' : llmApiKey.trim();
  const currentCatalog = catalog?.provider === llmProvider && catalog.endpoint === modelEndpoint
    && catalog.apiKey === catalogKey ? catalog : undefined;
  const fetchingModels = !!currentCatalog && !currentCatalog.models && !currentCatalog.error;

  const handleFetchModels = async () => {
    const request = { provider: llmProvider, endpoint: modelEndpoint, apiKey: catalogKey };
    setCatalog(request);
    try {
      const models = await api.settings.listLlmModels(request.provider, request.endpoint, request.apiKey || undefined);
      setCatalog((previous) => previous === request ? { ...request, models } : previous);
    } catch (error) {
      setCatalog((previous) => previous === request ? { ...request, error: String(error) } : previous);
    }
  };

  const handleRunDiagnostic = async () => {
    setIsRunningDiagnostic(true);
    try {
      const report = await api.runtime.getHealth();
      setHealthReport(report);
      const gpu = await api.runtime.getGpuStatus();
      setGpuStatus(gpu);
    } catch (err: any) {
      alert(`Diagnostic failed: ${err.message || err}`);
    } finally {
      setIsRunningDiagnostic(false);
    }
  };

  const handleSwapModel = async (target: 'llm' | 'image' | 'geometry') => {
    try {
      setSwapMessage(`Swapping model to ${target.toUpperCase()}...`);
      const res = await api.runtime.swapModel(target);
      setSwapMessage(res);
      const gpu = await api.runtime.getGpuStatus();
      setGpuStatus(gpu);
      setTimeout(() => setSwapMessage(null), 4000);
    } catch (err: any) {
      setSwapMessage(`Swap error: ${err.message || err}`);
    }
  };

  const handleApplyProfile = (type: 'Balanced' | 'Lite' | 'Quality') => {
    setAiProfile(type);
    if (type === 'Balanced') {
      setLlmModel('qwen3.5:9b');
      setVramLimit('16');
    } else if (type === 'Lite') {
      setLlmModel('qwen2.5:3b');
      setVramLimit('8');
    } else {
      setLlmModel('qwen2.5:32b');
      setVramLimit('24');
    }
  };

  const handleSave = async () => {
    setIsSaving(true);
    setSaveSuccess(false);
    try {
      if (currentProject) {
        await updateProject(currentProject.id, {
          name: projectName,
          description: projectDesc,
          engine,
          stage,
          projectPath,
          assetsPath,
        });
      }

      const nextGeometryAddresses = savedWorkerAddresses(JSON.stringify(geometryAddresses), geometryUrl || GEOMETRY_ENDPOINT);
      const nextImageAddresses = savedWorkerAddresses(JSON.stringify(imageAddresses), imageGenUrl || IMAGE_ENDPOINT);
      await api.settings.saveAll({
        blender_path: blenderPath,
        vram_limit_mb: vramLimit,
        llm_think: llmThink,
        assistant_tools: String(assistantTools),
        llm_context_size: llmContextSize,
        llm_provider: llmProvider,
        llm_model: llmModel,
        llm_base_url: llmEndpoint,
        llm_api_key: llmApiKey,
        geometry_url: geometryUrl.trim(),
        image_gen_url: imageGenUrl.trim(),
        multi_view_url: multiViewUrl.trim(),
        geometry_addresses: JSON.stringify(nextGeometryAddresses),
        image_gen_addresses: JSON.stringify(nextImageAddresses),
        default_export_engine: engine,
        auto_repair: String(autoRepair),
        lod_ratios: lodRatios,
      });

      localStorage.setItem('ludium_llm_provider', llmProvider);
      localStorage.setItem('ludium_llm_endpoint', llmEndpoint);
      localStorage.setItem('ludium_llm_model', llmModel);
      localStorage.setItem('ludium_llm_key', llmApiKey);
      localStorage.setItem('ludium_geometry_url', geometryUrl);
      localStorage.setItem('ludium_image_gen_url', imageGenUrl);
      localStorage.setItem('ludium_vram_limit', vramLimit);
      localStorage.setItem('ludium_blender_path', blenderPath);
      localStorage.setItem('ludium_auto_repair', String(autoRepair));

      setGeometryAddresses(nextGeometryAddresses);
      setImageAddresses(nextImageAddresses);
      void checkWorkers();
      setSaveSuccess(true);
      setTimeout(() => setSaveSuccess(false), 3000);
    } catch (err: any) {
      alert(`Failed to save settings: ${err.message || err}`);
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <div className="flex flex-1 flex-col overflow-y-auto">
      <div className="sticky top-0 z-10 bg-obsidian/95 backdrop-blur-sm">
        <PageHeader
          title="Settings"
          subtitle="Project configuration, LLM provider, 3D workers, and Blender Asset Doctor."
          actions={
            <>
              {saveSuccess && (
                <span className="flex items-center gap-1.5 text-xs font-medium text-laurel">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  Saved
                </span>
              )}
              <Button variant="primary" size="sm" onClick={handleSave} disabled={isSaving}>
                <Save className="h-3.5 w-3.5" />
                {isSaving ? 'Saving…' : 'Save changes'}
              </Button>
            </>
          }
          className="border-b-0"
        />
        <Tabs tabs={SETTINGS_TABS} activeTab={activeTab} onTabChange={setActiveTab} className="px-6" />
      </div>

      <div className="mx-auto w-full max-w-4xl space-y-6 p-6">
        {/* Tab: Project Settings */}
        {activeTab === 'project' && (
          <Card>
            <CardHeader className="border-b border-white/[0.06] pb-3.5">
              <CardTitle className="flex items-center gap-2">
                <Folder className="h-4 w-4 text-gold" />
                Project identity &amp; target engine
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4 pt-5">
              <div className="space-y-1.5">
                <label className="text-xs font-medium text-marble-dim">Project title</label>
                <Input
                  value={projectName}
                  onChange={(e) => setProjectName(e.target.value)}
                  placeholder="e.g. Imperial Conquest"
                />
              </div>

              <div className="space-y-1.5">
                <label className="text-xs font-medium text-marble-dim">Description</label>
                <textarea
                  value={projectDesc}
                  onChange={(e) => setProjectDesc(e.target.value)}
                  rows={3}
                  placeholder="Briefly describe the game universe…"
                  className="field resize-none leading-relaxed"
                />
              </div>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-marble-dim">Target engine</label>
                  <select
                    value={engine}
                    onChange={(e) => setEngine(e.target.value as GameEngine)}
                    className="field h-9"
                  >
                    <option value="Godot">Godot 4.x (glTF / GLB native)</option>
                    <option value="Unreal">Unreal Engine 5 (Nanite / FBX)</option>
                    <option value="Unity">Unity 6 / URP / HDRP</option>
                    <option value="Custom">Custom Game Engine</option>
                  </select>
                </div>

                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-marble-dim">Project stage</label>
                  <select
                    value={stage}
                    onChange={(e) => setStage(e.target.value as ProjectStage)}
                    className="field h-9"
                  >
                    <option value="Prototype">Prototype (Rapid Mockups)</option>
                    <option value="MVP">MVP (Core Loop &amp; Key Assets)</option>
                    <option value="VerticalSlice">Vertical Slice (Shippable Quality)</option>
                    <option value="Production">Production (Scale &amp; Full Polish)</option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-marble-dim">Engine project path</label>
                  <Input
                    value={projectPath}
                    onChange={(e) => setProjectPath(e.target.value)}
                    placeholder="e.g. C:/Projects/MyGame"
                    className="font-mono text-xs"
                  />
                </div>

                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-marble-dim">Export assets path</label>
                  <Input
                    value={assetsPath}
                    onChange={(e) => setAssetsPath(e.target.value)}
                    placeholder="e.g. C:/Projects/MyGame/assets/3d"
                    className="font-mono text-xs"
                  />
                </div>
              </div>
            </CardContent>
          </Card>
        )}

        {/* Tab: LLM Settings & Hardware */}
        {activeTab === 'llm' && (
          <div className="space-y-5">
            <Card>
              <CardHeader className="border-b border-white/[0.06] pb-3.5">
                <CardTitle className="flex items-center gap-2">
                  <Bot className="h-4 w-4 text-gold" />
                  Language model connection
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-4 pt-5">
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  <div className="space-y-1.5">
                    <label className="text-xs font-medium text-marble-dim">LLM provider</label>
                    <select
                      value={llmProvider}
                      onChange={(e) => {
                        if (llmEndpoint.trim() === defaultLlmEndpoint(llmProvider)
                          || (llmProvider === 'ollama' && llmEndpoint.trim() === 'http://localhost:11434')) {
                          setLlmEndpoint('');
                        }
                        setLlmProvider(e.target.value);
                      }}
                      className="field h-9"
                    >
                      <option value="ollama">Ollama</option>
                      <option value="llamacpp">llama.cpp</option>
                      <option value="openai">OpenAI-compatible</option>
                    </select>
                  </div>

                  <div className="space-y-1.5">
                    <label htmlFor="llm-model" className="text-xs font-medium text-marble-dim">Model name</label>
                    <Input
                      id="llm-model"
                      value={llmModel}
                      onChange={(e) => setLlmModel(e.target.value)}
                      placeholder="qwen3.5:9b"
                    />
                  </div>
                </div>

                <div className="space-y-1.5">
                  <label htmlFor="llm-endpoint" className="text-xs font-medium text-marble-dim">Endpoint URL</label>
                  <Input
                    id="llm-endpoint"
                    value={llmEndpoint}
                    onChange={(e) => setLlmEndpoint(e.target.value)}
                    placeholder={defaultLlmEndpoint(llmProvider)}
                    className="font-mono text-xs"
                  />
                  <p className="text-[11px] text-stone">
                    {llmProvider === 'ollama'
                      ? 'Host address and published port of your Ollama server.'
                      : 'API base URL of your server, including its API prefix if required.'}
                  </p>
                </div>

                {llmProvider !== 'ollama' && (
                  <div className="space-y-1.5">
                    <label htmlFor="llm-api-key" className="text-xs font-medium text-marble-dim">API key (if required)</label>
                    <Input
                      id="llm-api-key"
                      type="password"
                      value={llmApiKey}
                      onChange={(e) => setLlmApiKey(e.target.value)}
                      className="font-mono text-xs"
                    />
                  </div>
                )}

                <div className="flex flex-wrap items-center gap-2">
                  <Button type="button" variant="secondary" size="sm" onClick={handleFetchModels} disabled={fetchingModels}>
                    <RefreshCw className={`h-3.5 w-3.5 ${fetchingModels ? 'animate-spin' : ''}`} />
                    {fetchingModels ? 'Fetching…' : 'Fetch models'}
                  </Button>
                  {!!currentCatalog?.models?.length && (
                    <select
                      aria-label="Available models"
                      className="field h-8 min-w-0 flex-1 py-0 font-mono text-xs"
                      value={currentCatalog.models.includes(llmModel) ? llmModel : ''}
                      onChange={(e) => setLlmModel(e.target.value)}
                    >
                      <option value="" disabled>Choose an available model</option>
                      {currentCatalog.models.map((model) => <option key={model} value={model}>{model}</option>)}
                    </select>
                  )}
                </div>
                {currentCatalog?.models?.length === 0 && (
                  <p role="status" className="text-xs text-marble-dim">The server reported no models.</p>
                )}
                {currentCatalog?.error && (
                  <p role="alert" className="break-words text-xs text-crimson-light">{currentCatalog.error}</p>
                )}

                <div className="flex items-start gap-2.5 pt-1">
                  <input
                    type="checkbox"
                    id="assistant-tools"
                    checked={assistantTools}
                    onChange={(e) => setAssistantTools(e.target.checked)}
                    className="mt-0.5 h-4 w-4 rounded accent-gold"
                  />
                  <label htmlFor="assistant-tools" className="text-xs leading-relaxed text-marble-dim">
                    <span className="font-medium text-marble">Allow assistant tool calling</span> — create/list assets,
                    write specs, start reference/3D jobs, inspect models, and record decisions. Disable for models without tool support.
                  </label>
                </div>

                {llmProvider === 'ollama' && (
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    <div className="space-y-1.5">
                      <label className="text-xs font-medium text-marble-dim">Reasoning (thinking)</label>
                      <select
                        value={llmThink}
                        onChange={(e) => setLlmThink(e.target.value)}
                        className="field h-9"
                      >
                        <option value="false">Off — fast answers (recommended)</option>
                        <option value="true">On — slower, reasons before replying</option>
                      </select>
                    </div>
                    <div className="space-y-1.5">
                      <label className="text-xs font-medium text-marble-dim">Context size (tokens)</label>
                      <Input
                        type="number"
                        value={llmContextSize}
                        onChange={(e) => setLlmContextSize(e.target.value)}
                        placeholder="262144 (AI profile default)"
                        className="font-mono text-xs"
                      />
                    </div>
                  </div>
                )}
              </CardContent>
            </Card>

            {/* AI Profiles & GPU */}
            <Card>
              <CardHeader className="flex flex-row items-center justify-between border-b border-white/[0.06] pb-3.5">
                <CardTitle className="flex items-center gap-2">
                  <Zap className="h-4 w-4 text-gold" />
                  Runtime profiles &amp; GPU memory
                </CardTitle>
                <Badge variant="online">{aiProfile}</Badge>
              </CardHeader>
              <CardContent className="space-y-4 pt-5">
                <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                  {[
                    { id: 'Balanced' as const, name: 'Balanced (RTX 4080)', model: 'Qwen3.5-9B Q4_K_M', spec: '262k ctx · Q8 KV · 16 GB' },
                    { id: 'Lite' as const, name: 'Lite', model: 'Qwen2.5-3B Q4', spec: '32k ctx · Q4 KV · 8 GB' },
                    { id: 'Quality' as const, name: 'Quality', model: 'Qwen2.5-32B Q4_K_M', spec: '262k ctx · Q8 KV · 24 GB+' },
                  ].map((prof) => (
                    <button
                      key={prof.id}
                      type="button"
                      onClick={() => handleApplyProfile(prof.id)}
                      className={`rounded-md border p-3.5 text-left transition-colors ${
                        aiProfile === prof.id
                          ? 'border-gold/60 bg-gold/10'
                          : 'border-white/[0.08] bg-obsidian hover:border-white/20'
                      }`}
                    >
                      <div className={`text-sm font-medium ${aiProfile === prof.id ? 'text-gold-light' : 'text-marble'}`}>
                        {prof.name}
                      </div>
                      <div className="mt-0.5 text-xs text-marble-dim">{prof.model}</div>
                      <div className="mt-2 font-mono text-[11px] text-stone">{prof.spec}</div>
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-white/[0.07] bg-obsidian p-3.5">
                  <div>
                    <div className="text-xs font-medium text-marble">
                      GPU scheduler: <span className="font-mono text-gold-light">{gpuStatus?.state || 'Idle'}</span>
                    </div>
                    <div className="mt-0.5 text-xs text-stone">
                      Free VRAM: {gpuStatus?.metrics.free_mb || 0} / {gpuStatus?.metrics.total_mb || 16384} MB
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <Button size="sm" variant="secondary" onClick={() => handleSwapModel('llm')}>
                      <Bot className="h-3.5 w-3.5" />
                      Load LLM
                    </Button>
                    <Button size="sm" variant="secondary" onClick={() => handleSwapModel('image')}>
                      <ArrowLeftRight className="h-3.5 w-3.5" />
                      Switch to Images
                    </Button>
                    <Button size="sm" variant="secondary" onClick={() => handleSwapModel('geometry')}>
                      <ArrowLeftRight className="h-3.5 w-3.5" />
                      Switch to 3D
                    </Button>
                  </div>
                </div>
                {swapMessage && <p className="font-mono text-xs text-gold-light">{swapMessage}</p>}
              </CardContent>
            </Card>

            {/* Runtime Health Check */}
            <Card>
              <CardHeader className="flex flex-row items-center justify-between border-b border-white/[0.06] pb-3.5">
                <CardTitle className="flex items-center gap-2">
                  <Activity className="h-4 w-4 text-gold" />
                  Runtime health diagnostic
                </CardTitle>
                <Button size="sm" variant="secondary" onClick={handleRunDiagnostic} disabled={isRunningDiagnostic}>
                  <RefreshCw className={`h-3.5 w-3.5 ${isRunningDiagnostic ? 'animate-spin' : ''}`} />
                  {isRunningDiagnostic ? 'Running…' : 'Run 8-step check'}
                </Button>
              </CardHeader>
              <CardContent className="pt-4">
                {healthReport ? (
                  <div className="space-y-3">
                    <div className="flex items-center justify-between border-b border-white/[0.06] pb-2.5 text-xs">
                      <span className="font-medium text-marble">
                        Status:{' '}
                        {healthReport.overall_healthy ? (
                          <span className="text-laurel">All systems ready</span>
                        ) : (
                          <span className="text-amber">Warnings detected</span>
                        )}
                      </span>
                      <span className="font-mono text-stone">
                        {healthReport.hardware.gpu_name} ({healthReport.hardware.total_vram_mb} MB)
                      </span>
                    </div>
                    <div className="grid grid-cols-1 gap-2 font-mono text-xs md:grid-cols-2">
                      {healthReport.steps.map((s, idx) => (
                        <div
                          key={idx}
                          className={`flex items-center justify-between gap-2 rounded-md border p-2.5 ${
                            s.is_healthy
                              ? 'border-laurel/25 bg-laurel/5'
                              : 'border-amber/25 bg-amber/5'
                          }`}
                        >
                          <div className="min-w-0">
                            <div className="truncate font-medium text-marble">{s.step_name}</div>
                            <div className="truncate text-[11px] text-stone">{s.details}</div>
                          </div>
                          <Badge variant={s.is_healthy ? 'online' : 'draft'}>
                            {s.is_healthy ? 'Pass' : 'Warn'}
                          </Badge>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-stone">
                    Run diagnostics to check configured AI services and GPU visibility.
                  </p>
                )}
              </CardContent>
            </Card>
          </div>
        )}

        {/* Tab: Generation Workers */}
        {activeTab === 'generation' && (
          <Card>
            <CardHeader className="border-b border-white/[0.06] pb-3.5">
              <CardTitle className="flex items-center gap-2">
                <Server className="h-4 w-4 text-gold" />
                Generation worker connections
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4 pt-5">
              <p className="text-xs text-marble-dim">
                Enter the HTTP address of a compatible worker. Saved addresses apply to new generation jobs.
              </p>
              <WorkerEndpointSettings
                worker="geometry"
                label="3D geometry worker"
                endpoint={geometryUrl}
                defaultEndpoint={GEOMETRY_ENDPOINT}
                savedEndpoints={geometryAddresses}
                onChange={setGeometryUrl}
              />
              <WorkerEndpointSettings
                worker="image_gen"
                label="Reference image worker"
                endpoint={imageGenUrl}
                defaultEndpoint={IMAGE_ENDPOINT}
                savedEndpoints={imageAddresses}
                onChange={setImageGenUrl}
              />
              <WorkerEndpointSettings
                worker="multi_view"
                label="Six-view image worker override"
                endpoint={multiViewUrl}
                defaultEndpoint={imageGenUrl.trim() || IMAGE_ENDPOINT}
                savedEndpoints={[]}
                onChange={setMultiViewUrl}
              />
              <div className="space-y-1.5 pt-1">
                <label className="text-xs font-medium text-marble-dim">Maximum GPU VRAM allocation (GB)</label>
                <div className="flex items-center gap-3">
                  <Input
                    type="number"
                    value={vramLimit}
                    onChange={(e) => setVramLimit(e.target.value)}
                    min={8}
                    max={64}
                    className="w-28 font-mono"
                  />
                  <span className="text-xs text-stone">
                    Used for VRAM admission checks (e.g. RTX 4080: 16).
                  </span>
                </div>
              </div>
            </CardContent>
          </Card>
        )}

        {/* Tab: Blender & Mesh Doctor */}
        {activeTab === 'blender' && (
          <Card>
            <CardHeader className="border-b border-white/[0.06] pb-3.5">
              <CardTitle className="flex items-center gap-2">
                <Wrench className="h-4 w-4 text-gold" />
                Asset Doctor &amp; Blender headless pipeline
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4 pt-5">
              <div className="space-y-1.5">
                <label className="text-xs font-medium text-marble-dim">Blender executable path</label>
                <Input
                  value={blenderPath}
                  onChange={(e) => setBlenderPath(e.target.value)}
                  placeholder="C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"
                  className="font-mono text-xs"
                />
                <p className="text-[11px] text-stone">
                  Invoked headlessly (`blender --background --python`) for mesh inspection, decimation, and LODs.
                </p>
              </div>

              <div className="flex items-start gap-2.5 pt-1">
                <input
                  type="checkbox"
                  id="auto-repair"
                  checked={autoRepair}
                  onChange={(e) => setAutoRepair(e.target.checked)}
                  className="mt-0.5 h-4 w-4 rounded accent-gold"
                />
                <label htmlFor="auto-repair" className="text-xs leading-relaxed text-marble-dim">
                  <span className="font-medium text-marble">Auto-repair generated models</span> — merge duplicate
                  vertices, dissolve degenerate faces, and recalculate normals as a new version while keeping the raw output one version back.
                </label>
              </div>

              <div className="space-y-1.5">
                <label htmlFor="lod-ratios" className="text-xs font-medium text-marble-dim">
                  LOD ratios (LOD0, LOD1, …)
                </label>
                <Input
                  id="lod-ratios"
                  value={lodRatios}
                  onChange={(e) => setLodRatios(e.target.value)}
                  placeholder="1, 0.5, 0.25, 0.1"
                  className="max-w-xs font-mono text-xs"
                />
                <p className="text-[11px] text-stone">
                  Share of faces kept per level, starting at 1 and decreasing.
                </p>
              </div>
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  );
}
