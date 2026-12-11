import { create } from 'zustand';
import { api, TERMINAL_JOB_STATUSES, type Job, type WorkerHealth } from '@/lib/api';

export interface GenerateAssetParams {
  assetId: string;
  projectId: string;
  /** Data URLs or raw base64 of one or more reference images */
  imagesBase64: string[];
  filenames?: string[];
  seed?: number;
  surfaceReference?: 'rgb' | 'flux_white_clay';
}

interface GenerationState {
  jobs: Job[];
  geometryHealth: WorkerHealth | null;
  isLoading: boolean;
  error: string | null;

  checkWorkers: () => Promise<void>;
  loadJobs: (projectId: string) => Promise<void>;
  /** Starts a backend-run generation; progress arrives through loadJobs */
  generateAsset: (params: GenerateAssetParams) => Promise<Job>;
  cancelJob: (jobId: string, projectId: string) => Promise<void>;
  hasActiveJobs: () => boolean;
}

export const useGenerationStore = create<GenerationState>((set, get) => ({
  jobs: [],
  geometryHealth: null,
  isLoading: false,
  error: null,

  checkWorkers: async () => {
    const geometryHealth = await api.ai.checkWorkerHealth('geometry').catch(() => null);
    set({ geometryHealth });
  },

  loadJobs: async (projectId: string) => {
    try {
      const jobs = await api.jobs.list(projectId);
      set({ jobs });
    } catch (err: any) {
      set({ error: err.message || 'Failed to load jobs' });
    }
  },

  generateAsset: async ({ projectId, ...params }) => {
    set({ isLoading: true, error: null });
    try {
      const job = await api.assets.generate(params);
      await get().loadJobs(projectId);
      set({ isLoading: false });
      return job;
    } catch (err: any) {
      set({ error: err.message || 'Generation failed', isLoading: false });
      throw err;
    }
  },

  cancelJob: async (jobId: string, projectId: string) => {
    try {
      await api.jobs.cancel(jobId);
      await get().loadJobs(projectId);
    } catch (err: any) {
      set({ error: err.message || 'Failed to cancel job' });
      throw err;
    }
  },

  hasActiveJobs: () => get().jobs.some((j) => !TERMINAL_JOB_STATUSES.includes(j.status)),
}));
