import { useState, useEffect } from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';
import { Tabs } from '@/components/ui/tabs';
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
  { id: 'project', label: 'PROJECT' },
  { id: 'llm', label: 'AI & LLM (QWEN 262K)' },
  { id: 'generation', label: '3D WORKERS (TRELLIS)' },
  { id: 'blender', label: 'BLENDER & DOCTOR' },
];

export default function Settings() {
  const { currentProject, updateProject } = useProjectStore();
  const { trellisHealth, checkWorkers } = useGenerationStore();

  const [activeTab, setActiveTab] = useState('project');
  const [isSaving, setIsSaving] = useState(false);
  const [saveSuccess, setSaveSuccess] = useState(false);

  // Project Settings State
  const [projectName, setProjectName] = useState('');
  const [projectDesc, setProjectDesc] = useState('');
  const [engine, setEngine] = useState<GameEngine>('Godot');
  const [stage, setStage] = useState<ProjectStage>('Prototype');
  const [projectPath, setProjectPath] = useState('');
  const [assetsPath, setAssetsPath] = useState('');

  // LLM Settings State
  const [llmProvider, setLlmProvider] = useState(() => localStorage.getItem('ludium_llm_provider') || 'ollama');
  const [llmEndpoint, setLlmEndpoint] = useState(() => localStorage.getItem('ludium_llm_endpoint') || 'http://localhost:11434');
  const [llmModel, setLlmModel] = useState(() => localStorage.getItem('ludium_llm_model') || 'qwen3.5:9b');
  const [llmApiKey, setLlmApiKey] = useState(() => localStorage.getItem('ludium_llm_key') || '');
  const [llmThink, setLlmThink] = useState('false');
  // The assistant may call Ludium tools unless this is "false"
  const [assistantTools, setAssistantTools] = useState(true);
  const [llmContextSize, setLlmContextSize] = useState('');
  const [aiProfile, setAiProfile] = useState<'Balanced' | 'Lite' | 'Quality'>('Balanced');

  // Diagnostics & GPU State
  const [healthReport, setHealthReport] = useState<RuntimeHealthReport | null>(null);
  const [isRunningDiagnostic, setIsRunningDiagnostic] = useState(false);
  const [gpuStatus, setGpuStatus] = useState<GpuStatusResponse | null>(null);
  const [swapMessage, setSwapMessage] = useState<string | null>(null);

  // 3D Worker Settings State
  const [trellisUrl, setTrellisUrl] = useState(() => localStorage.getItem('ludium_trellis_url') || 'http://localhost:8001');
  const [imageGenUrl, setImageGenUrl] = useState(() => localStorage.getItem('ludium_image_gen_url') || 'http://127.0.0.1:8003');
  const [imageGenOnline, setImageGenOnline] = useState<boolean | null>(null);
  const checkImageWorker = () =>
    api.ai
      .checkWorkerHealth('image_gen')
      .then(() => setImageGenOnline(true))
      .catch(() => setImageGenOnline(false));
  const [vramLimit, setVramLimit] = useState(() => localStorage.getItem('ludium_vram_limit') || '16');

  // Blender / Doctor Settings State
  const [blenderPath, setBlenderPath] = useState(
    () => localStorage.getItem('ludium_blender_path') || 'C:\\Program Files\\Blender Foundation\\Blender 4.2\\blender.exe'
  );
  // The backend repairs generated models unless auto_repair is "false"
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
    checkWorkers();
    checkImageWorker();
    api.runtime.getGpuStatus().then(setGpuStatus).catch(console.error);

    // Load persisted settings from SQLite settings repository
    api.settings.getAll().then((saved) => {
      if (saved.blender_path) setBlenderPath(saved.blender_path);
      if (saved.vram_limit_mb) setVramLimit(saved.vram_limit_mb);
      if (saved.llm_think) setLlmThink(saved.llm_think);
      if (saved.assistant_tools) setAssistantTools(saved.assistant_tools !== 'false');
      if (saved.llm_context_size) setLlmContextSize(saved.llm_context_size);
      if (saved.llm_provider) setLlmProvider(saved.llm_provider);
      if (saved.llm_model) setLlmModel(saved.llm_model);
      if (saved.llm_base_url) setLlmEndpoint(saved.llm_base_url);
      if (saved.llm_api_key) setLlmApiKey(saved.llm_api_key);
      if (saved.trellis_url) setTrellisUrl(saved.trellis_url);
      if (saved.image_gen_url) setImageGenUrl(saved.image_gen_url);
      if (saved.auto_repair) setAutoRepair(saved.auto_repair !== 'false');
      if (saved.lod_ratios) setLodRatios(saved.lod_ratios);
    }).catch(console.warn);
  }, [checkWorkers]);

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

  const handleSwapModel = async (target: 'llm' | 'trellis') => {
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

      // Persist to SQLite app_settings bridge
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
        trellis_url: trellisUrl,
        image_gen_url: imageGenUrl,
        default_export_engine: engine,
        auto_repair: String(autoRepair),
        lod_ratios: lodRatios,
      });

      // Also persist to localStorage for browser fallback
      localStorage.setItem('ludium_llm_provider', llmProvider);
      localStorage.setItem('ludium_llm_endpoint', llmEndpoint);
      localStorage.setItem('ludium_llm_model', llmModel);
      localStorage.setItem('ludium_llm_key', llmApiKey);
      localStorage.setItem('ludium_trellis_url', trellisUrl);
      localStorage.setItem('ludium_image_gen_url', imageGenUrl);
      localStorage.setItem('ludium_vram_limit', vramLimit);
      localStorage.setItem('ludium_blender_path', blenderPath);
      localStorage.setItem('ludium_auto_repair', String(autoRepair));

      setSaveSuccess(true);
      setTimeout(() => setSaveSuccess(false), 3000);
    } catch (err: any) {
      alert(`Failed to save settings: ${err.message || err}`);
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <div className="flex-1 overflow-y-auto p-8 space-y-8 bg-obsidian text-marble">
      {/* Page Header */}
      <div className="flex items-center justify-between border-b border-bronze/20 pb-6">
        <div>
          <div className="flex items-center gap-3">
            <h1 className="font-display text-3xl font-bold text-gold tracking-wider">
              SETTINGS &amp; CONFIGURATION
            </h1>
            <Badge variant="draft">RTX 4080 RUNTIME</Badge>
          </div>
          <p className="text-sm text-marble-dim mt-1">
            Local Ollama LLM (Qwen3.5-9B 262k), Microsoft TRELLIS lazy worker, and GPU Task Scheduler.
          </p>
        </div>
        <div className="flex items-center gap-3">
          {saveSuccess && (
            <div className="flex items-center gap-1 text-sm text-laurel font-medium">
              <CheckCircle2 className="h-4 w-4" />
              Settings saved!
            </div>
          )}
          <Button variant="primary" onClick={handleSave} disabled={isSaving}>
            <Save className="h-4 w-4 mr-2" />
            {isSaving ? 'Saving...' : 'Save Changes'}
          </Button>
        </div>
      </div>

      {/* Tabs */}
      <Tabs tabs={SETTINGS_TABS} activeTab={activeTab} onTabChange={setActiveTab} />

      {/* Tab: Project Settings */}
      {activeTab === 'project' && (
        <div className="space-y-6 max-w-4xl">
          <Card className="bg-obsidian-lighter border-bronze/30">
            <CardHeader>
              <CardTitle className="text-base text-gold flex items-center gap-2">
                <Folder className="h-5 w-5" />
                Project Identity &amp; Target Engine
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-2">
                <label className="text-xs font-semibold text-marble-dim uppercase">Project Title</label>
                <Input
                  value={projectName}
                  onChange={(e) => setProjectName(e.target.value)}
                  placeholder="e.g. Imperial Conquest"
                  className="bg-obsidian border-bronze/30 text-marble"
                />
              </div>

              <div className="space-y-2">
                <label className="text-xs font-semibold text-marble-dim uppercase">Project Description &amp; Lore Hook</label>
                <textarea
                  value={projectDesc}
                  onChange={(e) => setProjectDesc(e.target.value)}
                  rows={3}
                  placeholder="Briefly describe the game universe..."
                  className="w-full bg-obsidian border border-bronze/30 rounded-md p-3 text-sm focus:outline-none focus:border-gold resize-none text-marble"
                />
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="space-y-2">
                  <label className="text-xs font-semibold text-marble-dim uppercase">Target Engine</label>
                  <select
                    value={engine}
                    onChange={(e) => setEngine(e.target.value as GameEngine)}
                    className="w-full bg-obsidian border border-bronze/30 rounded-md p-2.5 text-sm focus:outline-none focus:border-gold text-marble"
                  >
                    <option value="Godot">Godot 4.x (glTF / GLB native)</option>
                    <option value="Unreal">Unreal Engine 5 (Nanite / FBX)</option>
                    <option value="Unity">Unity 6 / URP / HDRP</option>
                    <option value="Custom">Custom Game Engine</option>
                  </select>
                </div>

                <div className="space-y-2">
                  <label className="text-xs font-semibold text-marble-dim uppercase">Project Stage</label>
                  <select
                    value={stage}
                    onChange={(e) => setStage(e.target.value as ProjectStage)}
                    className="w-full bg-obsidian border border-bronze/30 rounded-md p-2.5 text-sm focus:outline-none focus:border-gold text-marble"
                  >
                    <option value="Prototype">Prototype (Rapid Mockups)</option>
                    <option value="MVP">MVP (Core Loop &amp; Key Assets)</option>
                    <option value="VerticalSlice">Vertical Slice (Shippable Quality)</option>
                    <option value="Production">Production (Scale &amp; Full Polish)</option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
                <div className="space-y-2">
                  <label className="text-xs font-semibold text-marble-dim uppercase">Engine Project Path</label>
                  <Input
                    value={projectPath}
                    onChange={(e) => setProjectPath(e.target.value)}
                    placeholder="e.g. C:/Projects/MyGame"
                    className="bg-obsidian border-bronze/30 text-marble font-mono text-xs"
                  />
                </div>

                <div className="space-y-2">
                  <label className="text-xs font-semibold text-marble-dim uppercase">Export Assets Path</label>
                  <Input
                    value={assetsPath}
                    onChange={(e) => setAssetsPath(e.target.value)}
                    placeholder="e.g. C:/Projects/MyGame/assets/3d"
                    className="bg-obsidian border-bronze/30 text-marble font-mono text-xs"
                  />
                </div>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Tab: LLM Settings & Hardware */}
      {activeTab === 'llm' && (
        <div className="space-y-6 max-w-4xl">
          {/* AI Profiles */}
          <Card className="bg-obsidian-lighter border-bronze/30">
            <CardHeader className="flex flex-row items-center justify-between pb-2">
              <CardTitle className="text-base text-gold flex items-center gap-2">
                <Zap className="h-5 w-5" />
                AI Runtime Profiles (GPU Memory Management)
              </CardTitle>
              <Badge variant="online">{aiProfile.toUpperCase()} ACTIVE</Badge>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                <button
                  type="button"
                  onClick={() => handleApplyProfile('Balanced')}
                  className={`p-4 rounded-lg border text-left transition-colors ${
                    aiProfile === 'Balanced'
                      ? 'border-gold bg-gold/10'
                      : 'border-bronze/20 bg-obsidian hover:border-gold/40'
                  }`}
                >
                  <div className="font-semibold text-sm text-gold">Balanced (RTX 4080)</div>
                  <div className="text-xs text-marble-dim mt-1">Qwen3.5-9B Q4_K_M</div>
                  <div className="text-[11px] text-stone mt-2 font-mono">
                    262 144 ctx · Q8 KV · 1 LLM gen · exclusive GPU swap
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => handleApplyProfile('Lite')}
                  className={`p-4 rounded-lg border text-left transition-colors ${
                    aiProfile === 'Lite'
                      ? 'border-gold bg-gold/10'
                      : 'border-bronze/20 bg-obsidian hover:border-gold/40'
                  }`}
                >
                  <div className="font-semibold text-sm text-marble">Lite Profile</div>
                  <div className="text-xs text-marble-dim mt-1">Qwen2.5-3B Q4</div>
                  <div className="text-[11px] text-stone mt-2 font-mono">
                    32k ctx · Q4 KV · 8 GB VRAM budget
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => handleApplyProfile('Quality')}
                  className={`p-4 rounded-lg border text-left transition-colors ${
                    aiProfile === 'Quality'
                      ? 'border-gold bg-gold/10'
                      : 'border-bronze/20 bg-obsidian hover:border-gold/40'
                  }`}
                >
                  <div className="font-semibold text-sm text-marble">Quality Profile</div>
                  <div className="text-xs text-marble-dim mt-1">Qwen2.5-32B Q4_K_M</div>
                  <div className="text-[11px] text-stone mt-2 font-mono">
                    262k ctx · Q8 KV · 24GB+ VRAM required
                  </div>
                </button>
              </div>

              {/* VRAM State & Model Swapping */}
              <div className="p-4 rounded bg-obsidian border border-bronze/20 flex flex-wrap items-center justify-between gap-4">
                <div>
                  <div className="text-xs font-semibold text-marble uppercase">
                    Current GPU Scheduler State: <span className="text-gold font-mono">{gpuStatus?.state || 'Idle'}</span>
                  </div>
                  <div className="text-xs text-marble-dim mt-1">
                    Free VRAM: {gpuStatus?.metrics.free_mb || 0} MB / {gpuStatus?.metrics.total_mb || 16384} MB
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => handleSwapModel('llm')}
                  >
                    <Bot className="h-3.5 w-3.5 mr-1" />
                    Load LLM (Qwen)
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => handleSwapModel('trellis')}
                  >
                    <ArrowLeftRight className="h-3.5 w-3.5 mr-1" />
                    Swap to TRELLIS 3D
                  </Button>
                </div>
              </div>
              {swapMessage && (
                <p className="text-xs text-gold font-mono animate-pulse">{swapMessage}</p>
              )}
            </CardContent>
          </Card>

          {/* 8-Step Runtime Health Check */}
          <Card className="bg-obsidian-lighter border-bronze/30">
            <CardHeader className="flex flex-row items-center justify-between pb-2">
              <CardTitle className="text-base text-gold flex items-center gap-2">
                <Activity className="h-5 w-5" />
                Runtime Health Diagnostic (8-Step Pre-Flight)
              </CardTitle>
              <Button
                size="sm"
                variant="primary"
                onClick={handleRunDiagnostic}
                disabled={isRunningDiagnostic}
              >
                <RefreshCw className={`h-3.5 w-3.5 mr-1 ${isRunningDiagnostic ? 'animate-spin' : ''}`} />
                {isRunningDiagnostic ? 'Running Diagnostic...' : 'Run 8-Step Diagnostic'}
              </Button>
            </CardHeader>
            <CardContent className="space-y-3">
              {healthReport ? (
                <div className="space-y-2">
                  <div className="flex items-center justify-between pb-2 border-b border-bronze/20">
                    <span className="text-sm font-semibold text-marble">
                      System Status: {healthReport.overall_healthy ? (
                        <span className="text-laurel">All Systems Ready</span>
                      ) : (
                        <span className="text-ember">Warnings Detected</span>
                      )}
                    </span>
                    <span className="text-xs text-marble-dim font-mono">
                      GPU: {healthReport.hardware.gpu_name} ({healthReport.hardware.total_vram_mb} MB)
                    </span>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs font-mono">
                    {healthReport.steps.map((s, idx) => (
                      <div
                        key={idx}
                        className={`p-2 rounded border flex items-center justify-between ${
                          s.is_healthy
                            ? 'border-laurel/30 bg-laurel/5 text-marble'
                            : 'border-ember/30 bg-ember/5 text-marble-dim'
                        }`}
                      >
                        <div>
                          <div className="font-semibold text-marble">{s.step_name}</div>
                          <div className="text-[11px] text-stone">{s.details}</div>
                        </div>
                        <Badge variant={s.is_healthy ? 'online' : 'draft'}>
                          {s.is_healthy ? 'PASS' : 'WARN'}
                        </Badge>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <p className="text-xs text-marble-dim">
                  Click 'Run 8-Step Diagnostic' to verify NVIDIA GPU, Docker passthrough, Ollama 262k context, TRELLIS supervisor, and inference pipeline.
                </p>
              )}
            </CardContent>
          </Card>

          {/* Provider Details */}
          <Card className="bg-obsidian-lighter border-bronze/30">
            <CardHeader>
              <CardTitle className="text-base text-gold flex items-center gap-2">
                <Bot className="h-5 w-5" />
                Ollama Endpoint &amp; Model Configuration
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="space-y-2">
                  <label className="text-xs font-semibold text-marble-dim uppercase">LLM Provider</label>
                  <select
                    value={llmProvider}
                    onChange={(e) => setLlmProvider(e.target.value)}
                    className="w-full bg-obsidian border border-bronze/30 rounded-md p-2.5 text-sm focus:outline-none focus:border-gold text-marble"
                  >
                    <option value="ollama">OllamaProvider (Local Docker Container)</option>
                    <option value="llamacpp">LlamaCppProvider (Local API)</option>
                    <option value="openai">CloudProvider (OpenAI Compatible)</option>
                  </select>
                </div>

                <div className="space-y-2">
                  <label className="text-xs font-semibold text-marble-dim uppercase">Model Name</label>
                  <Input
                    value={llmModel}
                    onChange={(e) => setLlmModel(e.target.value)}
                    placeholder="qwen3.5:9b"
                    className="bg-obsidian border-bronze/30 text-marble"
                  />
                </div>
              </div>

              <div className="space-y-2">
                <label className="text-xs font-semibold text-marble-dim uppercase">Ollama Endpoint URL</label>
                <Input
                  value={llmEndpoint}
                  onChange={(e) => setLlmEndpoint(e.target.value)}
                  placeholder="http://localhost:11434"
                  className="bg-obsidian border-bronze/30 text-marble font-mono text-xs"
                />
                <p className="text-[11px] text-marble-dim">
                  {llmProvider === 'ollama'
                    ? 'Ludium talks to Ollama over HTTP and unloads the model from VRAM before each 3D generation. For the 262k context, run Ollama with OLLAMA_KV_CACHE_TYPE=q8_0 and OLLAMA_FLASH_ATTENTION=1.'
                    : 'OpenAI-compatible endpoint, e.g. http://127.0.0.1:8080/v1 for a llama.cpp server.'}
                </p>
              </div>

              <div className="flex items-start gap-3">
                <input
                  type="checkbox"
                  id="assistant-tools"
                  checked={assistantTools}
                  onChange={(e) => setAssistantTools(e.target.checked)}
                  className="mt-0.5 h-4 w-4 rounded bg-obsidian border-bronze/40 text-gold focus:ring-gold"
                />
                <label htmlFor="assistant-tools" className="text-sm text-marble">
                  Let the AI assistant act in the project: list and create assets, write specs, start reference and 3D
                  generation when you ask, inspect models and record decisions. Needs a model with tool calling
                  (e.g. Qwen 3.5); turn off for models without it.
                </label>
              </div>

              {llmProvider === 'ollama' && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="space-y-2">
                    <label className="text-xs font-semibold text-marble-dim uppercase">Reasoning (thinking)</label>
                    <select
                      value={llmThink}
                      onChange={(e) => setLlmThink(e.target.value)}
                      className="w-full bg-obsidian border border-bronze/30 rounded-md p-2.5 text-sm focus:outline-none focus:border-gold text-marble"
                    >
                      <option value="false">Off: fast answers (recommended)</option>
                      <option value="true">On: slower, the model reasons first</option>
                    </select>
                  </div>
                  <div className="space-y-2">
                    <label className="text-xs font-semibold text-marble-dim uppercase">Context size (tokens)</label>
                    <Input
                      type="number"
                      value={llmContextSize}
                      onChange={(e) => setLlmContextSize(e.target.value)}
                      placeholder="262144 (AI profile default)"
                      className="bg-obsidian border-bronze/30 text-marble font-mono text-xs"
                    />
                  </div>
                </div>
              )}

              {llmProvider !== 'ollama' && (
                <div className="space-y-2">
                  <label className="text-xs font-semibold text-marble-dim uppercase">API Key (if required)</label>
                  <Input
                    type="password"
                    value={llmApiKey}
                    onChange={(e) => setLlmApiKey(e.target.value)}
                    placeholder="Enter API key for cloud provider"
                    className="bg-obsidian border-bronze/30 text-marble font-mono text-xs"
                  />
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      )}

      {/* Tab: 3D Workers (TRELLIS) */}
      {activeTab === 'generation' && (
        <div className="space-y-6 max-w-4xl">
          <Card className="bg-obsidian-lighter border-bronze/30">
            <CardHeader className="flex flex-row items-center justify-between pb-2">
              <CardTitle className="text-base text-gold flex items-center gap-2">
                <Server className="h-5 w-5" />
                Microsoft TRELLIS Worker (Official Image-Conditioned Pipeline)
              </CardTitle>
              <Button variant="secondary" size="sm" onClick={() => checkWorkers()}>
                <RefreshCw className="h-3.5 w-3.5 mr-1" />
                Test TRELLIS Status
              </Button>
            </CardHeader>
            <CardContent className="space-y-4 pt-2">
              <div className="p-4 rounded-lg bg-obsidian border border-bronze/20 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-marble text-sm">TRELLIS Supervisor Endpoint</span>
                  <Badge variant={trellisHealth ? 'online' : 'failed'}>
                    {trellisHealth ? 'SUPERVISOR ONLINE' : 'OFFLINE'}
                  </Badge>
                </div>
                <Input
                  value={trellisUrl}
                  onChange={(e) => setTrellisUrl(e.target.value)}
                  placeholder="http://127.0.0.1:8001"
                  className="bg-obsidian-lighter border-bronze/30 text-xs font-mono"
                />
                <div className="text-xs text-marble-dim space-y-1">
                  <p>• <strong>Source Distribution:</strong> `microsoft/TRELLIS` (pinned commit SHA)</p>
                  <p>• <strong>Model Weights:</strong> `microsoft/TRELLIS-image-large` (~1.2B params, persistent volume `/models`)</p>
                  <p>• <strong>Lazy Loading:</strong> Model weights loaded on-demand only during generation</p>
                  <p>• <strong>Isolated Process:</strong> Generation runs in isolated subprocess and exits immediately to release CUDA context</p>
                  <p>• <strong>Network:</strong> Bound locally to `127.0.0.1:8001` (never exposed public)</p>
                </div>
              </div>

              <div className="p-4 rounded-lg bg-obsidian border border-bronze/20 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-marble text-sm">Reference Image Worker Endpoint</span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={checkImageWorker}
                      className="text-[11px] text-gold hover:underline"
                    >
                      Test
                    </button>
                    <Badge variant={imageGenOnline ? 'online' : 'failed'}>
                      {imageGenOnline === null ? 'CHECKING' : imageGenOnline ? 'ONLINE' : 'OFFLINE'}
                    </Badge>
                  </div>
                </div>
                <Input
                  value={imageGenUrl}
                  onChange={(e) => setImageGenUrl(e.target.value)}
                  placeholder="http://127.0.0.1:8003"
                  className="bg-obsidian-lighter border-bronze/30 text-xs font-mono"
                />
                <div className="text-xs text-marble-dim space-y-1">
                  <p>• <strong>Model:</strong> Stable Diffusion XL base 1.0 by default (`IMAGE_MODEL_ID`); the exact commit is recorded with every reference</p>
                  <p>• <strong>Use:</strong> candidate references from the asset spec and Art Style Guide; approve one, then generate 3D</p>
                  <p>• <strong>GPU:</strong> loaded per job in its own process, never at the same time as the LLM or TRELLIS</p>
                  <p>• <strong>Optional:</strong> without it, upload your own reference images</p>
                </div>
              </div>

              <div className="space-y-2 pt-2">
                <label className="text-xs font-semibold text-marble-dim uppercase">Maximum GPU VRAM Allocation (GB)</label>
                <div className="flex items-center gap-4">
                  <Input
                    type="number"
                    value={vramLimit}
                    onChange={(e) => setVramLimit(e.target.value)}
                    min={8}
                    max={64}
                    className="w-32 bg-obsidian border-bronze/30 text-marble"
                  />
                  <span className="text-xs text-marble-dim">
                    Total GPU memory used for VRAM admission checks (RTX 4080: 16).
                  </span>
                </div>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Tab: Blender & Mesh Doctor */}
      {activeTab === 'blender' && (
        <div className="space-y-6 max-w-4xl">
          <Card className="bg-obsidian-lighter border-bronze/30">
            <CardHeader>
              <CardTitle className="text-base text-gold flex items-center gap-2">
                <Wrench className="h-5 w-5" />
                Asset Doctor &amp; Blender Headless Pipeline
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-2">
                <label className="text-xs font-semibold text-marble-dim uppercase">Blender Executable Path</label>
                <Input
                  value={blenderPath}
                  onChange={(e) => setBlenderPath(e.target.value)}
                  placeholder="C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"
                  className="bg-obsidian border-bronze/30 text-marble font-mono text-xs"
                />
                <p className="text-[11px] text-marble-dim">
                  Invoked headlessly (`blender --background --python`) for mesh inspection, LOD decimation, and texture baking.
                </p>
              </div>

              <div className="space-y-3 pt-2">
                <p className="text-sm text-marble-dim">
                  Every generated model is inspected by the Asset Doctor; the score is recorded in its provenance.
                </p>

                <div className="flex items-center gap-3">
                  <input
                    type="checkbox"
                    id="auto-repair"
                    checked={autoRepair}
                    onChange={(e) => setAutoRepair(e.target.checked)}
                    className="h-4 w-4 rounded bg-obsidian border-bronze/40 text-gold focus:ring-gold"
                  />
                  <label htmlFor="auto-repair" className="text-sm text-marble">
                    Auto-repair generated models (merge duplicate vertices, dissolve degenerate faces, recalculate normals).
                    The repaired mesh is saved as a new version; the raw output stays one version back.
                  </label>
                </div>

                <div className="space-y-1.5">
                  <label htmlFor="lod-ratios" className="text-xs font-semibold text-marble-dim uppercase">
                    LOD ratios (LOD0, LOD1, …)
                  </label>
                  <Input
                    id="lod-ratios"
                    value={lodRatios}
                    onChange={(e) => setLodRatios(e.target.value)}
                    placeholder="1, 0.5, 0.25, 0.1"
                    className="bg-obsidian-lighter border-bronze/30 text-xs font-mono max-w-xs"
                  />
                  <p className="text-xs text-marble-dim">
                    Share of faces kept per level; starts at 1 and decreases. Used by Generate LODs.
                  </p>
                </div>
              </div>
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
