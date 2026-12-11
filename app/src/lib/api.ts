// Ludium API Client: Tauri IPC with Browser Mock Fallback

export type GameEngine = 'Godot' | 'Unreal' | 'Unity' | 'Custom';
export type ProjectStage = 'Prototype' | 'MVP' | 'VerticalSlice' | 'Production';

export type AssetType =
  | 'Model3D'
  | 'Character'
  | 'Environment'
  | 'Prop'
  | 'Weapon'
  | 'Vehicle'
  | 'Building'
  | 'Sprite2D'
  | 'Texture'
  | 'Material'
  | 'Icon'
  | 'UIElement'
  | 'Animation'
  | 'VFX'
  | 'Audio'
  | 'Music';

export type AssetCategory =
  | 'Characters'
  | 'Weapons'
  | 'Environment'
  | 'Props'
  | 'Vehicles'
  | 'Architecture'
  | 'Buildings'
  | 'Textures'
  | 'Audio'
  | 'UI'
  | 'VFX'
  | 'Effects';

export type AssetStatus =
  | 'Planned'
  | 'NeedsSpec'
  | 'SpecReady'
  | 'ReadyToGenerate'
  | 'Generating'
  | 'Generated'
  | 'Processing'
  | 'Review'
  | 'Approved'
  | 'Exported';

export interface Project {
  id: string;
  name: string;
  description: string;
  stage: ProjectStage;
  engine: GameEngine;
  project_path?: string;
  assets_path?: string;
  created_at: string;
  updated_at: string;
}

export interface GddSection {
  id: string;
  gdd_id: string;
  parent_id?: string;
  title: string;
  content: string;
  status: 'Draft' | 'InProgress' | 'Review' | 'Approved';
  order: number;
}

export interface GameDesignDocument {
  id: string;
  project_id: string;
  title: string;
  tagline?: string;
  description?: string;
  genre?: string;
  style?: string;
  sections: GddSection[];
}

export interface Asset {
  id: string;
  project_id: string;
  name: string;
  asset_type: AssetType;
  category: AssetCategory;
  status: AssetStatus;
  source: string;
  reusable: boolean;
  style: string;
  current_version_id?: string;
  created_at: string;
  updated_at: string;
}

export interface ArtStyleGuide {
  id: string;
  project_id: string;
  style_description: string;
  geometry: string;
  textures: string;
  characters: string;
  environment: string;
  avoid: string;
  reference_image_ids: string[];
  updated_at: string;
}

export interface AssetPlanItem {
  name: string;
  asset_type: AssetType;
  category: AssetCategory;
  reason: string;
  priority: string;
  suggested_style: string;
}

export interface ReuseSuggestion {
  proposed_asset: string;
  existing_asset_id: string;
  existing_asset_name: string;
  reuse_strategy: string;
  rationale: string;
}

export interface CompiledPrompts {
  geometry_prompt: string;
  sf3d_prompt: string;
  reference_image_prompt: string;
  negative_prompt: string;
}

export interface Job {
  id: string;
  project_id: string;
  asset_id?: string;
  job_type: string;
  status: string;
  progress: number;
  error?: string;
  created_at: string;
  started_at?: string;
  completed_at?: string;
  /** Job id on the geometry worker, once submitted */
  worker_job_id?: string;
  /** Last liveness report of the process running the job */
  heartbeat_at?: string;
}

/** Mirrors ludium_core::domain::asset_spec::AssetSpec (the asset's source of truth) */
export interface AssetSpec {
  id: string;
  asset_id: string;
  description: string;
  visual: { style: string; references: string[] };
  geometry: { target: 'GameReady' | 'HighPoly' | 'LowPoly'; max_triangles?: number; manifold_preferred: boolean };
  dimensions?: { height_m?: number; width_m?: number; depth_m?: number };
  textures: { resolution: number; pbr: boolean };
  engine_targets: GameEngine[];
  preferred_generation_mode: 'TextTo3D' | 'ImageTo3D' | 'MultiImageTo3D' | 'Variation';
  reference_image_ids: string[];
}

export interface ManualAssetSpec {
  description: string;
  style: string;
  max_triangles?: number;
  texture_resolution?: number;
  dimensions?: AssetSpec['dimensions'];
}

export type ReferenceStatus = 'Candidate' | 'Approved' | 'Rejected';
export type ReferenceDecision = 'approve' | 'reject' | 'delete';

/** Mirrors ludium_core::domain::reference::AssetReference: a 2D image a 3D model is made from */
export const REFERENCE_VIEWS = ['front', 'back', 'left', 'right', 'top', 'bottom'] as const;
export type ReferenceView = typeof REFERENCE_VIEWS[number];

export interface AssetReference {
  id: string;
  asset_id: string;
  project_id: string;
  file_path: string;
  source: 'Generated' | 'Uploaded';
  status: ReferenceStatus;
  prompt: string;
  negative_prompt: string;
  seed?: number | null;
  model: string;
  model_version: string;
  job_id?: string | null;
  view?: ReferenceView | null;
  created_at: string;
}

export interface ReferencePrompts {
  prompt: string;
  negative_prompt: string;
}

/** Job statuses after which a job never changes */
export const TERMINAL_JOB_STATUSES = ['Ready', 'Failed', 'Cancelled'];

export interface WorkerModelStatus {
  model_name: string;
  model_revision: string | null;
  model_downloaded: boolean | null;
  gpu_available: boolean | null;
}

export interface WorkerHealth {
  status: string;
  model_loaded: boolean;
  gpu_available: boolean;
  vram_total_mb: number;
  vram_used_mb: number;
}

export interface WorkerJobResponse {
  job_id: string;
  status: string;
  progress: number;
  error?: string;
  result_url?: string;
  /** Seed the worker actually used, even when none was requested */
  seed?: number;
}

/** NotChecked: the check could not run (needs Blender, or no spec); not scored */
export type HealthStatus = 'Ok' | 'Fixed' | 'Warning' | 'Fail' | 'NotChecked';

export interface HealthCheck {
  status: HealthStatus;
  details: string;
}

export interface AssetHealthReport {
  id: string;
  asset_id: string;
  version_id: string;
  overall_score: number;
  geometry: HealthCheck;
  normals: HealthCheck;
  uv: HealthCheck;
  materials: HealthCheck;
  /** Unapplied rotation/scale, pivot, size against the spec */
  transform?: HealthCheck;
  /** Triangles against the spec's budget */
  polycount?: HealthCheck;
  /** The measurements behind the checks (counts, size, UV figures, textures) */
  metrics?: Record<string, unknown> | null;
  created_at: string;
}

export interface ExportAssetResult {
  asset_id: string;
  source_file: string;
  destination_dir: string;
  exported_files: string[];
  engine: string;
  metadata_created: string[];
  exported_lods?: { level: number; ratio: number; face_count: number; vertex_count: number; file: string }[];
  exported_textures?: string[];
  /** Collision hulls exported with the model */
  collision?: ExportedCollision | null;
}

export type CollisionMethod = 'decomposed' | 'convex' | 'box';

/** Convex collision hulls stored for one asset version */
export interface CollisionInfo {
  asset_id: string;
  version_id: string;
  version_number: number;
  file_path: string;
  /** Method used; a flat or nearly convex model can fall back to a box or one hull */
  method: CollisionMethod;
  requested_method: CollisionMethod;
  hulls: number;
  hull_vertices: number[];
  created_at: string;
  details: Record<string, unknown>;
}

export interface ExportedCollision {
  hulls: number;
  method: CollisionMethod;
  /** File holding the hulls next to the render mesh (Unreal, Godot) */
  embedded_in?: string;
  /** Separate collision file (Unity, Custom, OBJ) */
  file?: string;
  naming: string;
}

export type ScaleAxis = 'height' | 'width' | 'depth';

export type MeshOptimization =
  | { operation: 'scale_to_spec'; axis?: ScaleAxis }
  | { operation: 'retopology'; target_triangles?: number }
  | { operation: 'bake'; source_version_id?: string; resolution?: number }
  | { operation: 'resize_textures'; max_size?: number }
  | {
      operation: 'texture_with_flux';
      prompt?: string;
      seed?: number;
      resolution?: 512 | 1024;
      reference_id?: string;
    };

export interface MeshOptimizationResult {
  operation: MeshOptimization['operation'];
  version_id: string;
  file_path: string;
  changed: boolean;
  health: AssetHealthReport;
  details: Record<string, unknown>;
}

export interface DecimateResult {
  original_faces: number;
  target_faces: number;
  decimated_faces: number;
  reduction_ratio: number;
  output_path: string;
  /** New current version holding the decimated mesh */
  version_id?: string | null;
}

/** A stored level of detail of an asset version (level 0 = full mesh) */
export interface AssetLod {
  id: string;
  version_id: string;
  level: number;
  file_path: string;
  ratio: number;
  face_count: number;
  vertex_count: number;
  created_at: string;
}

export interface LodInfo {
  level: number;
  target_ratio: number;
  actual_faces: number;
  file_path: string;
}

export interface LodGenerationResult {
  asset_id: string;
  lods: LodInfo[];
  /** Version the LODs were generated from and stored for */
  version_id?: string | null;
}

/** Mirrors ludium_core::domain::asset_version::Provenance */
export interface Provenance {
  generator: string;
  model: string;
  model_version: string;
  seed?: number | null;
  prompt: string;
  asset_spec_version: number;
  reference_images: string[];
  generation_parameters: Record<string, unknown>;
  processing_pipeline: string[];
  created_at: string;
}

export interface AssetVersionWithProvenance {
  version_id: string;
  asset_id: string;
  version_number: number;
  file_path?: string;
  vertex_count?: number | null;
  triangle_count?: number | null;
  created_at: string;
  prompt?: string | null;
  seed?: number | null;
  worker?: string | null;
  /** Generated | Regenerated | Optimized | ManualFix */
  source?: string;
  provenance?: Provenance | null;
  /** Score of the version's latest Asset Doctor inspection */
  health_score?: number | null;
}

/** A saved version of an asset's specification */
export interface AssetSpecRevision {
  asset_id: string;
  version: number;
  spec: AssetSpec;
  created_at: string;
}

export interface DesignGap {
  id: string;
  gdd_id: string;
  title?: string;
  category?: string;
  severity: 'Critical' | 'Warning' | 'Info' | 'High' | 'Medium' | 'Low';
  description: string;
  suggested_fix?: string;
}

export interface GddAuditReport {
  gdd_id?: string;
  overall_score: number;
  summary: string;
  gaps: DesignGap[];
  orphan_entities: string[];
  balance_insights: string[];
  recommendations?: string[];
}

export type MessageRole = 'User' | 'Assistant' | 'System';

export interface ConversationMessage {
  id: string;
  project_id: string;
  role: MessageRole;
  content: string;
  metadata?: any;
  created_at: string;
}

export interface GddProposal {
  section_title: string;
  content: string;
  status?: string;
  reason: string;
}

/** A tool the built-in assistant ran during a chat turn */
export interface ToolRun {
  tool: string;
  arguments?: Record<string, unknown>;
  success: boolean;
  /** One line for the user, e.g. "Created asset 'Barrel'" */
  summary: string;
  result?: unknown;
}

export interface ChatAiResponse {
  user_message: ConversationMessage;
  assistant_message: ConversationMessage;
  proposals: GddProposal[];
  provider_used: string;
  tool_runs?: ToolRun[];
}

/**
 * Proposals and tool runs of an assistant message. Current messages store
 * `{ proposals, tool_runs }`; older ones store a bare proposals array.
 */
export function messageExtras(metadata: unknown): { proposals: GddProposal[]; toolRuns: ToolRun[] } {
  if (Array.isArray(metadata)) return { proposals: metadata as GddProposal[], toolRuns: [] };
  if (metadata && typeof metadata === 'object') {
    const m = metadata as { proposals?: GddProposal[]; tool_runs?: ToolRun[] };
    return { proposals: m.proposals ?? [], toolRuns: m.tool_runs ?? [] };
  }
  return { proposals: [], toolRuns: [] };
}

/** A design decision kept in project memory (fed to the assistant in every conversation) */
export interface Decision {
  id: string;
  project_id: string;
  title: string;
  rationale: string;
  alternatives: string[];
  impact?: string | null;
  created_at: string;
}

export interface VramMetrics {
  total_mb: number;
  used_mb: number;
  free_mb: number;
  queried_at: string;
  is_hardware_reported: boolean;
}

export interface AiProfile {
  profile_type: 'Lite' | 'Balanced' | 'Quality';
  name: string;
  model_id: string;
  quantization: string;
  context_size: number;
  kv_cache_type: string;
  flash_attention: boolean;
  max_parallel_generations: number;
  exclusive_gpu_tasks: boolean;
  safety_reserve_mb: number;
}

export interface GpuStatusResponse {
  state: string;
  metrics: VramMetrics;
  active_profile: AiProfile;
}

export interface HealthStepResult {
  step_name: string;
  is_healthy: boolean;
  details: string;
}

export interface HardwareInfo {
  gpu_name: string;
  total_vram_mb: number;
  system_ram_mb: number;
  cpu_cores: number;
  is_cuda_available: boolean;
  is_docker_available: boolean;
  is_wsl2_environment: boolean;
}

export interface RuntimeHealthReport {
  overall_healthy: boolean;
  steps: HealthStepResult[];
  hardware: HardwareInfo;
  active_profile: AiProfile;
  checked_at: string;
}

export interface AiMemoryUsage {
  total_limit: number;
  total_used: number;
  project_tokens: number;
  code_tokens: number;
  conversation_tokens: number;
  retrieved_tokens: number;
  errors_tokens: number;
  output_reserve: number;
}

export type PaintRole = "front" | "right" | "back" | "left" | "top" | "bottom";
export type PaintAction = "prepare" | "latest" | "get" | "style" | "accept" | "exclude" | "preview" | "publish" | "cancel";
export interface PaintCommand {
  action: PaintAction;
  asset_id: string;
  version_id: string;
  session_id?: string;
  view?: PaintRole;
  prompt?: string;
  seed?: number;
  atlas_size?: number;
  frame_sha256?: string;
  preview_sha256?: string;
}
export interface PaintView {
  id: PaintRole;
  style_status: "unpainted" | "painting" | "candidate" | "accepted" | "rejected" | "excluded";
  styled?: string | null;
  styled_sha256?: string;
  reason?: string | null;
  seed?: number;
  attempts: { id: string; seed: number; status: string; review?: string }[];
}
export interface PaintDraft {
  id: string;
  asset_id: string;
  mesh_version_id: string;
  status: "review" | "preview" | "publishing" | "published" | "cancelled";
  prompt: string;
  views: PaintView[];
  report: null | {
    projected_fraction: number;
    conflict_fraction: number;
    filled_texels: number;
    occupied_texels: number;
    view_contributions: Record<PaintRole, number>;
    textured_glb_sha256: string;
  };
}
export const isTauri = (): boolean => {
  return typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window;
};

/**
 * Calls a Tauri command. Inside the desktop app, backend errors are always surfaced to the
 * caller; the mock `fallback` is used only in plain-browser development mode (`vite dev`).
 */
async function callIpc<T>(
  cmd: string,
  args?: Record<string, unknown>,
  fallback?: () => Promise<T> | T
): Promise<T> {
  if (isTauri()) {
    const { invoke } = await import('@tauri-apps/api/core');
    try {
      return await invoke<T>(cmd, args);
    } catch (err) {
      console.error(`[Tauri IPC] command '${cmd}' failed:`, err);
      // Commands reject with plain strings; normalize so callers can use err.message
      throw err instanceof Error ? err : new Error(String(err));
    }
  } else {
    if (fallback) return await fallback();
    throw new Error(
      `Tauri IPC is unavailable in standard browser mode for command: ${cmd}`
    );
  }
}

// ---------------- Mock In-Memory / LocalStorage State ----------------

const STORAGE_KEYS = {
  PROJECTS: 'ludium_mock_projects',
  CURRENT_PROJECT: 'ludium_mock_current_project',
  GDDS: 'ludium_mock_gdds',
  ASSETS: 'ludium_mock_assets',
  JOBS: 'ludium_mock_jobs',
  STYLE: 'ludium_mock_style',
  SETTINGS: 'ludium_mock_settings',
  VERSIONS: 'ludium_mock_versions',
  REFERENCES: 'ludium_mock_references',
  DECISIONS: 'ludium_mock_decisions',
};

/** Placeholder candidate for browser mode (no image worker there) */
function mockReferenceSvg(label: string, hue: number): string {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256"><rect width="256" height="256" fill="#f4f1ea"/><circle cx="128" cy="120" r="70" fill="hsl(${hue},45%,45%)"/><text x="128" y="230" font-family="sans-serif" font-size="18" text-anchor="middle" fill="#333">${label}</text></svg>`;
  return `data:image/svg+xml;base64,${btoa(svg)}`;
}

function mockReferences(): AssetReference[] {
  return getStored<AssetReference[]>(STORAGE_KEYS.REFERENCES, []);
}

function saveMockReference(update: AssetReference): void {
  setStored(
    STORAGE_KEYS.REFERENCES,
    mockReferences().map((r) => (r.id === update.id ? update : r))
  );
}

function getStored<T>(key: string, defaultVal: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : defaultVal;
  } catch {
    return defaultVal;
  }
}

function setStored<T>(key: string, val: T): void {
  try {
    localStorage.setItem(key, JSON.stringify(val));
  } catch (error) {
    console.warn("Could not save browser preview data", key, error);
  }
}

const DEFAULT_PROJECT_ID = '00000000-0000-0000-0000-000000000001';

const INITIAL_PROJECTS: Project[] = [
  {
    id: DEFAULT_PROJECT_ID,
    name: 'Imperial Conquest',
    description: 'A grimdark fantasy world featuring sprawling landscapes and deep lore.',
    stage: 'Prototype',
    engine: 'Godot',
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  },
];

const INITIAL_GDD: GameDesignDocument = {
  id: '00000000-0000-0000-0000-000000000002',
  project_id: DEFAULT_PROJECT_ID,
  title: 'Imperial Conquest',
  tagline: 'Lead the legion, rewrite destiny.',
  description: 'AI-assisted grand strategy with tactical real-time combat in ancient high-fantasy.',
  genre: 'Action RPG / Strategy',
  style: 'Roman Imperial / Classical Grimdark',
  sections: [
    {
      id: 'sec-1',
      gdd_id: '00000000-0000-0000-0000-000000000002',
      title: 'Core Gameplay Loop',
      content: 'Explore uncharted lands, gather artifacts, forge alliances, and conquer rivals in tactical battles.',
      status: 'InProgress',
      order: 1,
    },
    {
      id: 'sec-2',
      gdd_id: '00000000-0000-0000-0000-000000000002',
      title: 'World & Setting',
      content: 'An ancient high-fantasy empire on the brink of mystical ascension and praetorian rebellion.',
      status: 'Draft',
      order: 2,
    },
    {
      id: 'sec-3',
      gdd_id: '00000000-0000-0000-0000-000000000002',
      title: 'Characters & Factions',
      content: 'Imperial Legions, Praetorian Guard, Outland Nomads, and Arcane Scholars.',
      status: 'Draft',
      order: 3,
    },
  ],
};

const INITIAL_ASSETS: Asset[] = [
  {
    id: 'asset-1',
    project_id: DEFAULT_PROJECT_ID,
    name: 'Imperial Pillar',
    asset_type: 'Prop',
    category: 'Architecture',
    status: 'Approved',
    source: 'AiPlanned',
    reusable: true,
    style: 'Roman Classical',
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  },
  {
    id: 'asset-2',
    project_id: DEFAULT_PROJECT_ID,
    name: 'Legionary Shield',
    asset_type: 'Weapon',
    category: 'Weapons',
    status: 'Review',
    source: 'AiPlanned',
    reusable: false,
    style: 'Roman Classical',
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  },
  {
    id: 'asset-3',
    project_id: DEFAULT_PROJECT_ID,
    name: 'Centurion Helmet',
    asset_type: 'Character',
    category: 'Characters',
    status: 'Generated',
    source: 'AiPlanned',
    reusable: true,
    style: 'Roman Classical',
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  },
];

// ---------------- API Methods ----------------

export const api = {
  projects: {
    list: async (): Promise<Project[]> => {
      return callIpc<Project[]>('list_projects', undefined, () => {
        const list = getStored<Project[]>(STORAGE_KEYS.PROJECTS, INITIAL_PROJECTS);
        return list;
      });
    },

    get: async (id: string): Promise<Project | null> => {
      return callIpc<Project | null>('get_project', { id }, () => {
        const list = getStored<Project[]>(STORAGE_KEYS.PROJECTS, INITIAL_PROJECTS);
        return list.find((p) => p.id === id) || null;
      });
    },

    create: async (params: {
      name: string;
      description: string;
      engine?: GameEngine;
      stage?: ProjectStage;
    }): Promise<Project> => {
      return callIpc<Project>('create_project', params, () => {
        const list = getStored<Project[]>(STORAGE_KEYS.PROJECTS, INITIAL_PROJECTS);
        const newProj: Project = {
          id: crypto.randomUUID?.() || `proj-${Date.now()}`,
          name: params.name,
          description: params.description,
          engine: params.engine || 'Godot',
          stage: params.stage || 'Prototype',
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
        };
        const updated = [...list, newProj];
        setStored(STORAGE_KEYS.PROJECTS, updated);
        setStored(STORAGE_KEYS.CURRENT_PROJECT, newProj.id);
        return newProj;
      });
    },

    update: async (
      id: string,
      params: {
        name?: string;
        description?: string;
        stage?: ProjectStage;
        engine?: GameEngine;
        projectPath?: string;
        assetsPath?: string;
      }
    ): Promise<Project> => {
      return callIpc<Project>('update_project', { id, ...params }, () => {
        const list = getStored<Project[]>(STORAGE_KEYS.PROJECTS, INITIAL_PROJECTS);
        const idx = list.findIndex((p) => p.id === id);
        if (idx >= 0) {
          list[idx] = {
            ...list[idx],
            ...params,
            updated_at: new Date().toISOString(),
          };
          setStored(STORAGE_KEYS.PROJECTS, list);
          return list[idx];
        }
        throw new Error(`Project ${id} not found`);
      });
    },

    setCurrent: async (id: string): Promise<void> => {
      return callIpc<void>('set_current_project', { id }, () => {
        setStored(STORAGE_KEYS.CURRENT_PROJECT, id);
      });
    },

    getCurrentId: async (): Promise<string | null> => {
      return callIpc<string | null>('get_current_project_id', undefined, () => {
        return getStored<string>(STORAGE_KEYS.CURRENT_PROJECT, DEFAULT_PROJECT_ID);
      });
    },
  },

  gdd: {
    get: async (projectId: string): Promise<GameDesignDocument | null> => {
      return callIpc<GameDesignDocument | null>('get_design', { projectId }, () => {
        const map = getStored<Record<string, GameDesignDocument>>(STORAGE_KEYS.GDDS, {
          [DEFAULT_PROJECT_ID]: INITIAL_GDD,
        });
        return map[projectId] || INITIAL_GDD;
      });
    },

    save: async (gdd: GameDesignDocument): Promise<void> => {
      return callIpc<void>('save_design', { gdd }, () => {
        const map = getStored<Record<string, GameDesignDocument>>(STORAGE_KEYS.GDDS, {});
        map[gdd.project_id] = gdd;
        setStored(STORAGE_KEYS.GDDS, map);
      });
    },

    createDefault: async (projectId: string, title: string): Promise<GameDesignDocument> => {
      return callIpc<GameDesignDocument>('create_default_gdd', { projectId, title }, () => {
        const defaultDoc = { ...INITIAL_GDD, id: crypto.randomUUID?.() || `gdd-${Date.now()}`, project_id: projectId, title };
        const map = getStored<Record<string, GameDesignDocument>>(STORAGE_KEYS.GDDS, {});
        map[projectId] = defaultDoc;
        setStored(STORAGE_KEYS.GDDS, map);
        return defaultDoc;
      });
    },

    updateSection: async (params: {
      projectId: string;
      sectionId: string;
      title?: string;
      content?: string;
      status?: string;
    }): Promise<GddSection> => {
      return callIpc<GddSection>('update_design', params, () => {
        const map = getStored<Record<string, GameDesignDocument>>(STORAGE_KEYS.GDDS, {
          [DEFAULT_PROJECT_ID]: INITIAL_GDD,
        });
        const gdd = map[params.projectId] || INITIAL_GDD;
        const sec = gdd.sections.find((s) => s.id === params.sectionId);
        if (sec) {
          if (params.title) sec.title = params.title;
          if (params.content) sec.content = params.content;
          if (params.status) sec.status = params.status as any;
          setStored(STORAGE_KEYS.GDDS, map);
          return sec;
        }
        throw new Error(`Section ${params.sectionId} not found`);
      });
    },

    /** Gaps stored by the last critique (no new LLM run) */
    listGaps: async (projectId: string): Promise<DesignGap[]> => {
      return callIpc<DesignGap[]>('list_design_gaps', { projectId }, () => []);
    },

    audit: async (projectId?: string): Promise<GddAuditReport> => {
      return callIpc<GddAuditReport>('audit_gdd', { projectId }, () => ({
        overall_score: 82,
        summary: 'GDD has strong narrative foundation, but requires deeper economic mechanics and asset coverage.',
        gaps: [
          {
            id: 'gap-1',
            gdd_id: 'default',
            title: 'Late Game Gold Sink Depletion',
            category: 'Economy',
            severity: 'Critical',
            description: 'No gold sink or resource sinks identified for late game progression.',
            suggested_fix: 'Define tax collectors, guild upkeep costs, or weapon degradation repair costs.',
          },
          {
            id: 'gap-2',
            gdd_id: 'default',
            title: 'Heavy Armor Stamina Curve Gap',
            category: 'Combat',
            severity: 'Warning',
            description: 'Combat stamina depletion rate is unspecified for heavy armor.',
            suggested_fix: 'Add stamina cost scaling table based on armor weight class.',
          },
          {
            id: 'gap-3',
            gdd_id: 'default',
            title: 'Shallow Talent Tree Passives',
            category: 'Progression',
            severity: 'Info',
            description: 'Progression and talent trees have minimal placeholder text.',
            suggested_fix: 'Elaborate on tier 1-3 class passive traits and attribute thresholds.',
          },
        ],
        orphan_entities: ['Roman Legionary Auxilia', 'Imperial War Chariot', 'Ballista Siege Engine'],
        balance_insights: [
          'High damage weapons lack sufficient recovery frames or stamina penalties.',
          'Early player economy inflates quickly without repair sink mechanics.',
        ],
      }));
    },
  },

  assets: {
    list: async (projectId: string): Promise<Asset[]> => {
      return callIpc<Asset[]>('list_assets', { projectId }, () => {
        const list = getStored<Asset[]>(STORAGE_KEYS.ASSETS, INITIAL_ASSETS);
        return list.filter((a) => a.project_id === projectId || projectId === DEFAULT_PROJECT_ID);
      });
    },

    get: async (id: string): Promise<Asset | null> => {
      return callIpc<Asset | null>('get_asset', { id }, () => {
        const list = getStored<Asset[]>(STORAGE_KEYS.ASSETS, INITIAL_ASSETS);
        return list.find((a) => a.id === id) || null;
      });
    },

    create: async (params: {
      projectId: string;
      name: string;
      assetType?: string;
      category?: string;
    }): Promise<Asset> => {
      return callIpc<Asset>('create_asset', params, () => {
        const list = getStored<Asset[]>(STORAGE_KEYS.ASSETS, INITIAL_ASSETS);
        const newAsset: Asset = {
          id: crypto.randomUUID?.() || `asset-${Date.now()}`,
          project_id: params.projectId,
          name: params.name,
          asset_type: (params.assetType as AssetType) || 'Prop',
          category: (params.category as AssetCategory) || 'Props',
          status: 'Planned',
          source: 'AiPlanned',
          reusable: false,
          style: 'Default',
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
        };
        setStored(STORAGE_KEYS.ASSETS, [newAsset, ...list]);
        return newAsset;
      });
    },

    delete: async (id: string): Promise<void> => {
      return callIpc<void>('delete_asset', { id }, () => {
        const list = getStored<Asset[]>(STORAGE_KEYS.ASSETS, INITIAL_ASSETS);
        setStored(STORAGE_KEYS.ASSETS, list.filter((a) => a.id !== id));
      });
    },

    update: async (id: string, fields: Partial<Asset>): Promise<Asset> => {
      return callIpc<Asset>('update_asset', { id, ...fields }, () => {
        const list = getStored<Asset[]>(STORAGE_KEYS.ASSETS, INITIAL_ASSETS);
        const idx = list.findIndex((a) => a.id === id);
        if (idx !== -1) {
          list[idx] = { ...list[idx], ...fields, updated_at: new Date().toISOString() };
          setStored(STORAGE_KEYS.ASSETS, list);
          return list[idx];
        }
        throw new Error(`Asset ${id} not found`);
      });
    },

    search: async (projectId: string, query: string): Promise<Asset[]> => {
      return callIpc<Asset[]>('search_assets', { projectId, query }, () => {
        const list = getStored<Asset[]>(STORAGE_KEYS.ASSETS, INITIAL_ASSETS);
        const q = query.toLowerCase();
        return list.filter(
          (a) => (a.project_id === projectId || projectId === DEFAULT_PROJECT_ID) && a.name.toLowerCase().includes(q)
        );
      });
    },

    exportAsset: async (
      assetId: string,
      targetEngine?: GameEngine,
      format?: string,
      destinationDir?: string,
      includeLods = false,
    ): Promise<ExportAssetResult> => {
      return callIpc<ExportAssetResult>(
        'export_asset',
        { assetId, targetEngine, format, destinationDir, includeLods },
        includeLods ? undefined : () => ({
          asset_id: assetId,
          source_file: `mock_assets/${assetId}.glb`,
          destination_dir: destinationDir || 'exports/godot',
          exported_files: [`${assetId}.glb`, `${assetId}.glb.import`],
          engine: targetEngine || 'Godot',
          metadata_created: [`${assetId}.glb.import`],
        })
      );
    },

    scanProjectAssets: async (
      projectId?: string,
      customPath?: string
    ): Promise<Asset[]> => {
      return callIpc<Asset[]>(
        'scan_project_assets',
        { projectId, customPath },
        () => {
          const list = getStored<Asset[]>(STORAGE_KEYS.ASSETS, INITIAL_ASSETS);
          return list;
        }
      );
    },

    listVersions: async (
      assetId: string
    ): Promise<AssetVersionWithProvenance[]> => {
      return callIpc<AssetVersionWithProvenance[]>(
        'list_asset_versions',
        { assetId },
        () => {
          const map = getStored<Record<string, AssetVersionWithProvenance[]>>(STORAGE_KEYS.VERSIONS, {});
          return map[assetId] || [
            {
              version_id: `v1-${assetId}`,
              asset_id: assetId,
              version_number: 1,
              file_path: `assets/${assetId}.glb`,
              vertex_count: 5120,
              triangle_count: 10240,
              created_at: new Date(Date.now() - 3600000).toISOString(),
              prompt: 'Initial model generation',
              seed: 42,
              worker: 'geometry',
            },
          ];
        }
      );
    },

    createVariation: async (
      assetId: string,
      prompt: string,
      seed?: number,
      worker?: string
    ): Promise<Job> => {
      return callIpc<Job>(
        'create_asset_variation',
        { assetId, prompt, seed, worker },
        () => {
          const jobs = getStored<Job[]>(STORAGE_KEYS.JOBS, []);
          const newJob: Job = {
            id: `job-var-${Date.now()}`,
            project_id: DEFAULT_PROJECT_ID,
            asset_id: assetId,
            job_type: 'GenerateVariation',
            status: 'Queued',
            progress: 0.0,
            created_at: new Date().toISOString(),
          };
          setStored(STORAGE_KEYS.JOBS, [newJob, ...jobs]);
          return newJob;
        }
      );
    },

    /**
     * Generates a 3D model for an asset from reference image(s); with no images, the asset's
     * approved references are used. The backend runs the whole pipeline; poll jobs.list for
     * progress. On success the asset gets a new current version.
     */
    generate: async (params: {
      assetId: string;
      imagesBase64: string[];
      filenames?: string[];
      seed?: number;
      surfaceReference?: 'rgb' | 'flux_white_clay';
    }): Promise<Job> => {
      return callIpc<Job>('generate_asset', params, () => {
        const assets = getStored<Asset[]>(STORAGE_KEYS.ASSETS, INITIAL_ASSETS);
        const asset = assets.find((a) => a.id === params.assetId);
        const job: Job = {
          id: crypto.randomUUID?.() || `job-${Date.now()}`,
          project_id: asset?.project_id || DEFAULT_PROJECT_ID,
          asset_id: params.assetId,
          job_type: 'Generate3D',
          status: 'Queued',
          progress: 0.0,
          created_at: new Date().toISOString(),
        };
        setStored(STORAGE_KEYS.JOBS, [job, ...getStored<Job[]>(STORAGE_KEYS.JOBS, [])]);
        return job;
      });
    },

    getSpec: async (assetId: string): Promise<AssetSpec | null> => {
      return callIpc<AssetSpec | null>('get_asset_spec', { assetId }, () => null);
    },

    saveManualSpec: (assetId: string, input: ManualAssetSpec) =>
      callIpc<{ spec: AssetSpec; version: number }>('save_manual_asset_spec', { assetId, input }),

    /** Every saved version of the spec, oldest first */
    listSpecRevisions: async (assetId: string): Promise<AssetSpecRevision[]> => {
      return callIpc<AssetSpecRevision[]>('list_spec_revisions', { assetId }, () => []);
    },

    setCurrentVersion: async (assetId: string, versionId: string): Promise<Asset> => {
      return callIpc<Asset>('set_current_asset_version', { assetId, versionId }, () => {
        const list = getStored<Asset[]>(STORAGE_KEYS.ASSETS, INITIAL_ASSETS);
        const asset = list.find((a) => a.id === assetId);
        if (!asset) throw new Error(`Asset ${assetId} not found`);
        return asset;
      });
    },

    /**
     * Raw bytes of the asset's model file (GLB), or null when it has none. Transferred as
     * binary IPC: no base64 data URL to encode, ship and decode.
     */
    getModelData: async (params: {
      assetId?: string;
      jobId?: string;
      filePath?: string;
    }): Promise<ArrayBuffer | null> => {
      const data = await callIpc<ArrayBuffer | number[] | null>('get_asset_model_data', params, () => null);
      // Tauri's WebView message transport can return the raw bytes as a JSON array.
      const bytes = Array.isArray(data) ? Uint8Array.from(data).buffer : data;
      return bytes && bytes.byteLength > 0 ? bytes : null;
    },
  },

  /** Reference images: generated candidates and uploads that image-to-3D uses once approved */
  references: {
    list: async (assetId: string): Promise<AssetReference[]> => {
      return callIpc<AssetReference[]>('list_asset_references', { assetId }, () =>
        mockReferences().filter((r) => r.asset_id === assetId)
      );
    },

    /** Starts candidate generation; poll jobs.list, then list again */
    generate: async (params: {
      assetId: string;
      count?: number;
      seed?: number;
      prompt?: string;
      negativePrompt?: string;
    }): Promise<Job> => {
      return callIpc<Job>('generate_asset_references', params, () => {
        const asset = getStored<Asset[]>(STORAGE_KEYS.ASSETS, INITIAL_ASSETS).find(
          (a) => a.id === params.assetId
        );
        const jobId = crypto.randomUUID?.() || `job-${Date.now()}`;
        const seed = params.seed ?? Math.floor(Math.random() * 100000);
        const now = new Date().toISOString();
        const created: AssetReference[] = Array.from({ length: params.count ?? 4 }, (_, i) => ({
          id: crypto.randomUUID?.() || `ref-${Date.now()}-${i}`,
          asset_id: params.assetId,
          project_id: asset?.project_id || DEFAULT_PROJECT_ID,
          file_path: mockReferenceSvg(`${asset?.name ?? 'Asset'} #${i + 1}`, (seed * 37 + i * 70) % 360),
          source: 'Generated',
          status: 'Candidate',
          prompt: params.prompt || `Concept art of a single game asset: ${asset?.name ?? 'asset'}.`,
          negative_prompt: params.negativePrompt || '',
          seed: seed + i,
          model: 'browser-mock',
          model_version: 'mock',
          job_id: jobId,
          created_at: now,
        }));
        setStored(STORAGE_KEYS.REFERENCES, [...mockReferences(), ...created]);
        const job: Job = {
          id: jobId,
          project_id: asset?.project_id || DEFAULT_PROJECT_ID,
          asset_id: params.assetId,
          job_type: 'GenerateReference',
          status: 'Ready',
          progress: 1,
          created_at: now,
        };
        setStored(STORAGE_KEYS.JOBS, [job, ...getStored<Job[]>(STORAGE_KEYS.JOBS, [])]);
        return job;
      });
    },

    generateViews: (assetId: string, referenceId: string, source: "object" | "guided" | "predicted" | "flux" = "object", frontLandmark?: string, sourcePose?: string): Promise<Job> =>
      callIpc<Job>('generate_reference_views', { assetId, referenceId, source, frontLandmark, sourcePose }),

    prepareFront: (assetId: string, referenceId: string, frontLandmark: string): Promise<Job> =>
      callIpc<Job>('prepare_front_reference', { assetId, referenceId, frontLandmark }),

    regenerateView: (assetId: string, referenceId: string): Promise<Job> =>
      callIpc<Job>('regenerate_reference_view', { assetId, referenceId }),

    editView: (assetId: string, referenceId: string, prompts: ReferencePrompts): Promise<Job> =>
      callIpc<Job>('edit_reference_view', { assetId, referenceId, prompts }),

    approveViews: (assetId: string, jobId: string): Promise<AssetReference[]> =>
      callIpc<AssetReference[]>('approve_reference_views', { assetId, jobId }),

    /** Returns the updated reference, or null when deleted */
    review: async (
      referenceId: string,
      decision: ReferenceDecision
    ): Promise<AssetReference | null> => {
      return callIpc<AssetReference | null>(
        'review_asset_reference',
        { referenceId, decision },
        () => {
          const all = mockReferences();
          const target = all.find((r) => r.id === referenceId);
          if (!target) throw new Error(`Reference ${referenceId} not found`);
          if (decision === 'delete') {
            setStored(STORAGE_KEYS.REFERENCES, all.filter((r) => r.id !== referenceId));
            return null;
          }
          if (decision === 'approve' && target.source === 'Generated') {
            all
              .filter((r) => r.asset_id === target.asset_id && r.status === 'Approved' && r.id !== referenceId)
              .forEach((r) => saveMockReference({ ...r, status: 'Candidate' }));
          }
          const updated: AssetReference = {
            ...target,
            status: decision === 'approve' ? 'Approved' : 'Rejected',
          };
          saveMockReference(updated);
          return updated;
        }
      );
    },

    /** Stores images as approved references (data URLs or raw base64) */
    upload: async (params: {
      assetId: string;
      imagesBase64: string[];
      filenames?: string[];
    }): Promise<AssetReference[]> => {
      return callIpc<AssetReference[]>('upload_asset_references', params, () => {
        const now = new Date().toISOString();
        const created: AssetReference[] = params.imagesBase64.map((data, i) => ({
          id: crypto.randomUUID?.() || `ref-up-${Date.now()}-${i}`,
          asset_id: params.assetId,
          project_id: DEFAULT_PROJECT_ID,
          file_path: data,
          source: 'Uploaded',
          status: 'Approved',
          prompt: '',
          negative_prompt: '',
          seed: null,
          model: '',
          model_version: '',
          job_id: null,
          created_at: now,
        }));
        setStored(STORAGE_KEYS.REFERENCES, [...mockReferences(), ...created]);
        return created;
      });
    },

    /** The image as a data URL */
    getImageData: async (referenceId: string): Promise<string> => {
      return callIpc<string>('get_reference_image_data', { referenceId }, () => {
        return mockReferences().find((r) => r.id === referenceId)?.file_path ?? '';
      });
    },

    /** Prompts compiled from the asset spec and Art Style Guide */
    getPrompts: async (assetId: string): Promise<ReferencePrompts> => {
      return callIpc<ReferencePrompts>('get_reference_prompts', { assetId }, () => {
        const asset = getStored<Asset[]>(STORAGE_KEYS.ASSETS, INITIAL_ASSETS).find((a) => a.id === assetId);
        return {
          prompt: `Concept art of a single game asset: ${asset?.name ?? 'asset'}. Three-quarter view, centered, plain white background.`,
          negative_prompt: 'blurry, lowres, multiple objects, cropped, cluttered background, text, watermark',
        };
      });
    },
  },

  jobs: {
    list: async (projectId: string): Promise<Job[]> => {
      return callIpc<Job[]>('list_jobs', { projectId }, () => {
        return getStored<Job[]>(STORAGE_KEYS.JOBS, []);
      });
    },

    get: async (id: string): Promise<Job | null> => {
      return callIpc<Job | null>('get_job', { id }, () => {
        const list = getStored<Job[]>(STORAGE_KEYS.JOBS, []);
        return list.find((j) => j.id === id) || null;
      });
    },

    create: async (params: {
      projectId: string;
      assetId?: string;
      jobType?: string;
    }): Promise<Job> => {
      return callIpc<Job>('create_job', params, () => {
        const list = getStored<Job[]>(STORAGE_KEYS.JOBS, []);
        const newJob: Job = {
          id: crypto.randomUUID?.() || `job-${Date.now()}`,
          project_id: params.projectId,
          asset_id: params.assetId,
          job_type: params.jobType || 'Generate3D',
          status: 'Queued',
          progress: 0.0,
          created_at: new Date().toISOString(),
        };
        setStored(STORAGE_KEYS.JOBS, [newJob, ...list]);
        return newJob;
      });
    },

    cancel: async (id: string): Promise<Job> => {
      return callIpc<Job>('cancel_job', { id }, () => {
        const list = getStored<Job[]>(STORAGE_KEYS.JOBS, []);
        const job = list.find((j) => j.id === id);
        if (job) {
          job.status = 'Cancelled';
          setStored(STORAGE_KEYS.JOBS, list);
          return job;
        }
        throw new Error(`Job ${id} not found`);
      });
    },
  },

  ai: {
    checkWorkerHealth: async (worker: 'geometry' | 'sf3d' | 'image_gen'): Promise<WorkerHealth> => {
      return callIpc<WorkerHealth>('check_worker_health', { worker }, () => {
        return {
          status: 'browser_mock',
          model_loaded: true,
          gpu_available: true,
          vram_total_mb: 16384,
          vram_used_mb: 4096,
        };
      });
    },
  },

  doctor: {
    paint: (request: PaintCommand) => callIpc<PaintDraft | null>("mesh_paint", { request }),
    paintArtifact: async (draft: Pick<PaintDraft, 'id' | 'asset_id' | 'mesh_version_id'>, kind: string, view?: PaintRole) => {
      const bytes = await callIpc<ArrayBuffer | number[]>("mesh_paint_artifact", {
        assetId: draft.asset_id, versionId: draft.mesh_version_id, sessionId: draft.id, kind, view,
      });
      return Array.isArray(bytes) ? Uint8Array.from(bytes).buffer : bytes;
    },
    optimizeMesh: (assetId: string, operation: MeshOptimization): Promise<MeshOptimizationResult> =>
      callIpc<MeshOptimizationResult>('optimize_mesh', { assetId, operation }),

    /** Builds convex collision hulls for the current version (Blender) */
    generateCollision: (assetId: string, method?: CollisionMethod, maxHulls?: number): Promise<CollisionInfo> =>
      callIpc<CollisionInfo>('generate_collision', { assetId, method, maxHulls }),

    /** Stored collision of the current version (or versionId); null when there is none */
    getCollision: (assetId: string, versionId?: string): Promise<CollisionInfo | null> =>
      callIpc<CollisionInfo | null>('get_collision', { assetId, versionId }, () => null),

    deleteCollision: (assetId: string, versionId?: string): Promise<boolean> =>
      callIpc<boolean>('delete_collision', { assetId, versionId }),

    /** Stored report of the asset's current version (null if never inspected) */
    getLatestReport: async (assetId: string): Promise<AssetHealthReport | null> => {
      return callIpc<AssetHealthReport | null>('get_asset_health', { assetId }, () => null);
    },

    inspectAsset: async (assetId: string, filePath?: string): Promise<AssetHealthReport> => {
      return callIpc<AssetHealthReport>('inspect_asset', { assetId, filePath }, () => {
        return {
          id: `report-${Date.now()}`,
          asset_id: assetId,
          version_id: `v-${Date.now()}`,
          overall_score: 94,
          geometry: { status: 'Ok', details: 'Topology verified: manifold edges clean, no doubles.' },
          normals: { status: 'Ok', details: 'Normals calculated outward smoothly.' },
          uv: { status: 'Ok', details: 'UV layout optimized (0..1 unwrapped).' },
          materials: { status: 'Ok', details: 'PBR texture channels mapped.' },
          transform: { status: 'Warning', details: 'Size 0.98 × 0.97 × 1.02 m (W × D × H). Pivot is 41% of the model\'s size away from its bottom center.' },
          polycount: { status: 'NotChecked', details: '9214 triangles; no budget to compare with (write a spec).' },
          metrics: { analyzer: 'blender' },
          created_at: new Date().toISOString(),
        };
      });
    },

    repairAsset: async (assetId: string, filePath?: string): Promise<AssetHealthReport> => {
      return callIpc<AssetHealthReport>('repair_asset', { assetId, filePath }, () => {
        return {
          id: `report-${Date.now()}`,
          asset_id: assetId,
          version_id: `v-${Date.now()}`,
          overall_score: 100,
          geometry: { status: 'Fixed', details: 'Removed duplicate vertices and dissolved degenerate polygons.' },
          normals: { status: 'Fixed', details: 'Recalculated vertex normals.' },
          uv: { status: 'Ok', details: 'UV layout preserved.' },
          materials: { status: 'Ok', details: 'Materials intact.' },
          created_at: new Date().toISOString(),
        };
      });
    },

    decimateAsset: async (
      assetId: string,
      ratio?: number,
      targetFaces?: number,
      filePath?: string
    ): Promise<DecimateResult> => {
      return callIpc<DecimateResult>(
        'decimate_asset',
        { assetId, ratio, targetFaces, filePath },
        () => ({
          original_faces: 12000,
          target_faces: targetFaces || Math.round(12000 * (ratio || 0.5)),
          decimated_faces: targetFaces || Math.round(12000 * (ratio || 0.5)),
          reduction_ratio: ratio || 0.5,
          output_path: `assets/${assetId}_decimated.glb`,
        })
      );
    },

    /** LODs stored for an asset version */
    listLods: async (versionId: string): Promise<AssetLod[]> => {
      return callIpc<AssetLod[]>('list_version_lods', { versionId }, () => []);
    },

    generateLods: async (
      assetId: string,
      filePath?: string
    ): Promise<LodGenerationResult> => {
      return callIpc<LodGenerationResult>(
        'generate_lods',
        { assetId, filePath },
        () => ({
          asset_id: assetId,
          lods: [
            { level: 0, target_ratio: 1.0, actual_faces: 12000, file_path: `assets/${assetId}_lod0.glb` },
            { level: 1, target_ratio: 0.5, actual_faces: 6000, file_path: `assets/${assetId}_lod1.glb` },
            { level: 2, target_ratio: 0.25, actual_faces: 3000, file_path: `assets/${assetId}_lod2.glb` },
            { level: 3, target_ratio: 0.1, actual_faces: 1200, file_path: `assets/${assetId}_lod3.glb` },
          ],
        })
      );
    },
  },

  /** Project memory: decisions the assistant keeps in mind across conversations */
  memory: {
    listDecisions: async (projectId: string): Promise<Decision[]> => {
      return callIpc<Decision[]>('list_decisions', { projectId }, () =>
        getStored<Decision[]>(STORAGE_KEYS.DECISIONS, []).filter((d) => d.project_id === projectId)
      );
    },

    recordDecision: async (params: {
      projectId: string;
      title: string;
      rationale: string;
      alternatives?: string[];
      impact?: string;
    }): Promise<Decision> => {
      return callIpc<Decision>('record_decision', params, () => {
        const decision: Decision = {
          id: crypto.randomUUID?.() || `dec-${Date.now()}`,
          project_id: params.projectId,
          title: params.title,
          rationale: params.rationale,
          alternatives: params.alternatives ?? [],
          impact: params.impact ?? null,
          created_at: new Date().toISOString(),
        };
        setStored(STORAGE_KEYS.DECISIONS, [...getStored<Decision[]>(STORAGE_KEYS.DECISIONS, []), decision]);
        return decision;
      });
    },

    deleteDecision: async (id: string): Promise<void> => {
      return callIpc<void>('delete_decision', { id }, () => {
        setStored(
          STORAGE_KEYS.DECISIONS,
          getStored<Decision[]>(STORAGE_KEYS.DECISIONS, []).filter((d) => d.id !== id)
        );
      });
    },
  },

  chat: {
    send: async (params: {
      projectId: string;
      message: string;
      provider?: string;
      model?: string;
      baseUrl?: string;
      apiKey?: string;
    }): Promise<ChatAiResponse> => {
      return callIpc<ChatAiResponse>('chat_ai', params, () => {
        const userMsg: ConversationMessage = {
          id: `msg-${Date.now()}-user`,
          project_id: params.projectId,
          role: 'User',
          content: params.message,
          created_at: new Date().toISOString(),
        };
        const mockProposals: GddProposal[] = [
          {
            section_title: 'Core Loop',
            content: 'Classless usage-based progression loop generated based on design feedback.',
            status: 'InProgress',
            reason: 'Mock AI design suggestion',
          },
        ];
        const assistantMsg: ConversationMessage = {
          id: `msg-${Date.now()}-ai`,
          project_id: params.projectId,
          role: 'Assistant',
          content: `Analyzing design proposal for: "${params.message}". Recommended progression loop and faction mechanics updated.`,
          metadata: mockProposals,
          created_at: new Date().toISOString(),
        };
        return {
          user_message: userMsg,
          assistant_message: assistantMsg,
          proposals: mockProposals,
          provider_used: 'Browser Mock Interview Engine',
        };
      });
    },

    listMessages: async (projectId: string): Promise<ConversationMessage[]> => {
      return callIpc<ConversationMessage[]>('list_messages', { projectId }, () => []);
    },

    sendStream: async (params: {
      projectId: string;
      message: string;
      onToken?: (token: string, isFinished: boolean) => void;
      /** Each tool the assistant runs, as it finishes */
      onTool?: (run: ToolRun) => void;
    }): Promise<ChatAiResponse> => {
      let unlisten: (() => void) | undefined;
      let unlistenTool: (() => void) | undefined;
      if (isTauri() && params.onTool) {
        try {
          const { listen } = await import('@tauri-apps/api/event');
          unlistenTool = await listen<{ conversation_id: string; tool: string; summary: string; success: boolean }>(
            'llm:tool',
            (evt) => {
              if (evt.payload.conversation_id === params.projectId) {
                const { tool, summary, success } = evt.payload;
                params.onTool?.({ tool, summary, success });
              }
            }
          );
        } catch (e) {
          console.warn('Failed to listen to llm:tool event:', e);
        }
      }
      if (isTauri() && params.onToken) {
        try {
          const { listen } = await import('@tauri-apps/api/event');
          unlisten = await listen<{ conversation_id: string; token: string; isFinished?: boolean; is_finished?: boolean }>(
            'llm:token',
            (evt) => {
              if (evt.payload.conversation_id === params.projectId) {
                const finished = evt.payload.isFinished ?? evt.payload.is_finished ?? false;
                params.onToken?.(evt.payload.token, finished);
              }
            }
          );
        } catch (e) {
          console.warn('Failed to listen to llm:token event:', e);
        }
      }

      try {
        const resp = await callIpc<ChatAiResponse>(
          'chat_ai_stream',
          {
            projectId: params.projectId,
            message: params.message,
          },
          async () => {
            const fullText = `<think>\nAnalyzing request for game project design:\n- Evaluating gameplay hooks and balance\n- Synthesizing mechanics with aesthetic guidelines\n</think>\nI have analyzed your design query for "${params.message}". Let's refine your game loop and define actionable assets.`;
            if (params.onToken) {
              const words = fullText.split(' ');
              for (let i = 0; i < words.length; i++) {
                const token = i === words.length - 1 ? words[i] : `${words[i]} `;
                params.onToken(token, i === words.length - 1);
                await new Promise((r) => setTimeout(r, 20));
              }
            }
            return {
              user_message: {
                id: `msg-${Date.now()}-user`,
                project_id: params.projectId,
                role: 'User',
                content: params.message,
                created_at: new Date().toISOString(),
              },
              assistant_message: {
                id: `msg-${Date.now()}-ai`,
                project_id: params.projectId,
                role: 'Assistant',
                content: fullText,
                created_at: new Date().toISOString(),
              },
              proposals: [],
              provider_used: 'Browser Mock Stream Engine',
            };
          }
        );
        return resp;
      } finally {
        unlistenTool?.();
        if (unlisten) {
          unlisten();
        }
      }
    },
  },

  style: {
    get: async (projectId: string): Promise<ArtStyleGuide> => {
      return callIpc<ArtStyleGuide>('get_style', { projectId }, () => {
        const stored = getStored<ArtStyleGuide | null>(STORAGE_KEYS.STYLE, null);
        if (stored && stored.project_id === projectId) return stored;
        return {
          id: 'style-001',
          project_id: projectId,
          style_description: 'Classical Roman Imperial aesthetic blended with high fantasy realism. Majestic marble, weathered stone, imperial gold gilding, and deep senate crimson fabrics.',
          geometry: 'Clean manifold topology, bevelled edges for high-spec highlights, target 2K-15K triangles for props, 15K-35K for heroes.',
          textures: 'PBR standard (Albedo, Normal OpenGL, Roughness, Metallic, Ambient Occlusion). Realistic wear with edge scratches, marble vein detail, and subtle patina.',
          characters: 'Noble Roman military silhouettes: lorica segmentata, crested helmets, layered tunics, sandals, bronze greaseguards.',
          environment: 'Corinthian and Doric columns, triumphal arches, mosaic pavements, marble fountains, terracotta roof tiles, cypress trees.',
          avoid: 'Low-poly flat shading, modern synthetic plastics, sci-fi glowing neon lines, anime proportions, floating unstitched vertices.',
          reference_image_ids: [],
          updated_at: new Date().toISOString(),
        };
      });
    },

    update: async (projectId: string, fields: Partial<ArtStyleGuide>): Promise<ArtStyleGuide> => {
      return callIpc<ArtStyleGuide>('update_style', { projectId, ...fields }, () => {
        const current = getStored<ArtStyleGuide>(STORAGE_KEYS.STYLE, {
          id: 'style-001',
          project_id: projectId,
          style_description: 'Classical Roman Imperial aesthetic blended with high fantasy realism. Majestic marble, weathered stone, imperial gold gilding, and deep senate crimson fabrics.',
          geometry: 'Clean manifold topology, bevelled edges for high-spec highlights, target 2K-15K triangles for props, 15K-35K for heroes.',
          textures: 'PBR standard (Albedo, Normal OpenGL, Roughness, Metallic, Ambient Occlusion).',
          characters: 'Noble Roman military silhouettes.',
          environment: 'Corinthian columns and triumphal arches.',
          avoid: 'Low-poly flat shading, modern synthetic plastics.',
          reference_image_ids: [],
          updated_at: new Date().toISOString(),
        });
        const updated: ArtStyleGuide = {
          ...current,
          ...fields,
          project_id: projectId,
          updated_at: new Date().toISOString(),
        };
        setStored(STORAGE_KEYS.STYLE, updated);
        return updated;
      });
    },
  },

  planner: {
    /** Adds accepted plan items to the Asset Registry (status Planned); existing names are skipped */
    applyPlan: async (projectId: string, items: AssetPlanItem[]): Promise<Asset[]> => {
      return callIpc<Asset[]>('apply_asset_plan', { projectId, items }, () => {
        const list = getStored<Asset[]>(STORAGE_KEYS.ASSETS, INITIAL_ASSETS);
        const created: Asset[] = items.map((item) => ({
          id: crypto.randomUUID?.() || `asset-${Date.now()}`,
          project_id: projectId,
          name: item.name,
          asset_type: item.asset_type,
          category: item.category,
          status: 'Planned',
          source: 'AiPlanned',
          reusable: false,
          style: item.suggested_style,
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
        }));
        setStored(STORAGE_KEYS.ASSETS, [...created, ...list]);
        return created;
      });
    },

    planAssetsFromGdd: async (projectId: string): Promise<AssetPlanItem[]> => {
      return callIpc<AssetPlanItem[]>('plan_assets_from_gdd', { projectId }, () => {
        return [
          {
            name: 'Roman Centurion Commander',
            asset_type: 'Character',
            category: 'Characters',
            reason: 'Core officer character identified from military/legion narrative in GDD.',
            priority: 'High',
            suggested_style: 'Lorica segmentata armor, bronze crest, weathered leather pteruges',
          },
          {
            name: 'Imperial Gladius Sword',
            asset_type: 'Weapon',
            category: 'Weapons',
            reason: 'Primary melee weapon for combat mechanics.',
            priority: 'High',
            suggested_style: 'PBR gilded hilt with steel blade, Roman eagle pommel',
          },
          {
            name: 'Scutum Tower Shield',
            asset_type: 'Weapon',
            category: 'Weapons',
            reason: 'Essential defense gear with emblem motif.',
            priority: 'High',
            suggested_style: 'Curved rectangular wooden shield bound with bronze edging',
          },
          {
            name: 'Corinthian Marble Column',
            asset_type: 'Prop',
            category: 'Buildings',
            reason: 'Modular structural asset for temple and plaza construction.',
            priority: 'High',
            suggested_style: 'Fluted white marble with acanthus leaf capital and stone base',
          },
          {
            name: 'Legion Aquila Banner',
            asset_type: 'Prop',
            category: 'Props',
            reason: 'Faction identity prop and objective marker.',
            priority: 'High',
            suggested_style: 'Gilded eagle standard on carved wood staff',
          },
        ];
      });
    },

    compileAssetPrompt: async (params: {
      projectId: string;
      spec: AssetSpec;
      target?: string;
    }): Promise<CompiledPrompts> => {
      return callIpc<CompiledPrompts>('compile_asset_prompt', params, () => {
        return {
          geometry_prompt: `3D model of ${params.spec.description || 'Asset'}, clean manifold geometry, game-ready neutral studio shape.`,
          sf3d_prompt: `Isolated 3D model of ${params.spec.description || 'Asset'}, centered, front view, clean silhouette, studio backdrop.`,
          reference_image_prompt: `Concept art of ${params.spec.description || 'Asset'}, orthographic view, game asset presentation, Unreal Engine 5 render style, 8k resolution.`,
          negative_prompt: 'blurry, lowres, distorted, multiple objects, watermark, complex background',
        };
      });
    },

    generateAssetSpec: async (params: {
      projectId: string;
      title: string;
      category?: string;
      assetId?: string;
    }): Promise<AssetSpec> => {
      return callIpc<AssetSpec>('generate_asset_spec', params, () => {
        return {
          id: `spec-${Date.now()}`,
          asset_id: params.assetId || `asset-${Date.now()}`,
          description: `Game-ready 3D asset '${params.title}' in category ${params.category || 'Props'}.`,
          visual: {
            style: `${params.title}. Roman classical aesthetic.`,
            references: [params.category || 'Props', 'GameReady', 'PBR'],
          },
          geometry: {
            target: 'GameReady',
            max_triangles: 8000,
            manifold_preferred: true,
          },
          dimensions: { height_m: 1.5, width_m: 1.0, depth_m: 1.0 },
          textures: { resolution: 2048, pbr: true },
          engine_targets: ['Godot'],
          preferred_generation_mode: 'ImageTo3D',
          reference_image_ids: [],
        };
      });
    },

    detectAssetReuse: async (params: {
      projectId: string;
      proposedNames: string[];
    }): Promise<ReuseSuggestion[]> => {
      return callIpc<ReuseSuggestion[]>('detect_asset_reuse', params, () => {
        return [
          {
            proposed_asset: 'Golden Gladius',
            existing_asset_id: 'mock-1',
            existing_asset_name: 'Centurion Sword',
            reuse_strategy: 'Texture/PBR Material Variant (Albedo/Roughness/Metallic Shift)',
            rationale: "Shares base archetype 'Sword' with existing asset. Reusing base mesh saves VRAM and preserves consistent silhouette.",
          },
        ];
      });
    },
  },

  runtime: {
    getHealth: async (): Promise<RuntimeHealthReport> => {
      return callIpc<RuntimeHealthReport>('get_runtime_health', undefined, () => ({
        overall_healthy: true,
        steps: [
          { step_name: '1. NVIDIA GPU Available', is_healthy: true, details: 'NVIDIA GeForce RTX 4080 (16384 MB VRAM)' },
          { step_name: '2. Docker Available', is_healthy: true, details: 'Docker Desktop WSL2 engine online' },
          { step_name: '3. Ollama Reachable', is_healthy: true, details: 'Ollama local inference container online' },
          { step_name: '4. Qwen Model Available', is_healthy: true, details: 'Qwen3.5-9B Q4_K_M (262k context, Q8 KV) verified' },
          { step_name: '5. Geometry worker reachable', is_healthy: true, details: 'Port 8001 connected (127.0.0.1)' },
          { step_name: '6. Geometry API healthy', is_healthy: true, details: 'Supervisor API healthy, model lazy-unloaded' },
          { step_name: '7. GPU Metrics Available', is_healthy: true, details: 'VRAM: 10240 MB free / 16384 MB total' },
          { step_name: '8. Inference Test Successful', is_healthy: true, details: 'Local LLM generation prompt passed' },
        ],
        hardware: {
          gpu_name: 'NVIDIA GeForce RTX 4080',
          total_vram_mb: 16384,
          system_ram_mb: 32768,
          cpu_cores: 16,
          is_cuda_available: true,
          is_docker_available: true,
          is_wsl2_environment: true,
        },
        active_profile: {
          profile_type: 'Balanced',
          name: 'RTX 4080 Balanced Profile',
          model_id: 'qwen3.5:9b',
          quantization: 'Q4_K_M',
          context_size: 262144,
          kv_cache_type: 'Q8',
          flash_attention: true,
          max_parallel_generations: 1,
          exclusive_gpu_tasks: true,
          safety_reserve_mb: 1536,
        },
        checked_at: new Date().toISOString(),
      }));
    },

    getGpuStatus: async (): Promise<GpuStatusResponse> => {
      return callIpc<GpuStatusResponse>('get_gpu_status', undefined, () => ({
        state: 'LlmActive',
        metrics: {
          total_mb: 16384,
          used_mb: 6144,
          free_mb: 10240,
          queried_at: new Date().toISOString(),
          is_hardware_reported: true,
        },
        active_profile: {
          profile_type: 'Balanced',
          name: 'RTX 4080 Balanced Profile',
          model_id: 'qwen3.5:9b',
          quantization: 'Q4_K_M',
          context_size: 262144,
          kv_cache_type: 'Q8',
          flash_attention: true,
          max_parallel_generations: 1,
          exclusive_gpu_tasks: true,
          safety_reserve_mb: 1536,
        },
      }));
    },

    getAiMemory: async (projectId: string): Promise<AiMemoryUsage> => {
      return callIpc<AiMemoryUsage>('get_ai_memory', { projectId }, () => ({
        total_limit: 262144,
        total_used: 184000,
        project_tokens: 38000,
        code_tokens: 89000,
        conversation_tokens: 19000,
        retrieved_tokens: 26000,
        errors_tokens: 5000,
        output_reserve: 40000,
      }));
    },

    swapModel: async (target: 'llm' | 'image' | 'geometry'): Promise<string> => {
      return callIpc<string>('swap_model', { target }, () =>
        target === 'llm' ? 'Loaded LLM: qwen3.5:9b' : `Ready for ${target === 'image' ? 'image' : '3D'} generation.`
      );
    },
  },

  settings: {
    listLlmModels: async (provider: string, endpoint: string, apiKey?: string): Promise<string[]> => {
      return callIpc<string[]>('list_llm_models', { provider, endpoint, apiKey });
    },

    probeWorkerModel: async (
      worker: 'geometry' | 'image_gen' | 'multi_view',
      endpoint: string,
    ): Promise<WorkerModelStatus> => {
      return callIpc<WorkerModelStatus>('probe_worker_model', { worker, endpoint });
    },

    getAll: async (): Promise<Record<string, string>> => {
      return callIpc<Record<string, string>>('get_app_settings', undefined, () => {
        return getStored<Record<string, string>>(STORAGE_KEYS.SETTINGS, {
          blender_path: 'C:\\Program Files\\Blender Foundation\\Blender 4.2\\blender.exe',
          vram_safety_reserve_mb: '1536',
          llm_provider: 'ollama',
          llm_model: 'qwen3.5:9b',
          llm_base_url: 'http://localhost:11434',
          geometry_url: 'http://127.0.0.1:8001',
          default_export_engine: 'Godot',
        });
      });
    },

    saveAll: async (settings: Record<string, string>): Promise<void> => {
      return callIpc<void>('save_app_settings', { settings }, () => {
        setStored(STORAGE_KEYS.SETTINGS, settings);
      });
    },
  },
};
