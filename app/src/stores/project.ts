import { create } from 'zustand';
import { api, type Project, type GameEngine, type ProjectStage } from '@/lib/api';

interface ProjectState {
  projects: Project[];
  currentProject: Project | null;
  currentProjectName: string;
  isLoading: boolean;
  error: string | null;

  loadProjects: () => Promise<void>;
  selectProject: (id: string) => Promise<void>;
  createProject: (
    name: string,
    description: string,
    engine?: GameEngine,
    stage?: ProjectStage
  ) => Promise<Project>;
  updateProject: (
    id: string,
    updates: {
      name?: string;
      description?: string;
      stage?: ProjectStage;
      engine?: GameEngine;
      projectPath?: string;
      assetsPath?: string;
    }
  ) => Promise<Project>;
  setProjectName: (name: string) => void;
}

export const useProjectStore = create<ProjectState>((set, get) => ({
  projects: [],
  currentProject: null,
  currentProjectName: '',
  isLoading: false,
  error: null,

  loadProjects: async () => {
    set({ isLoading: true, error: null });
    try {
      const projects = await api.projects.list();
      const currentId = await api.projects.getCurrentId() ?? get().currentProject?.id;
      const current = projects.find((p) => p.id === currentId) || projects[0] || null;

      set({
        projects,
        currentProject: current,
        currentProjectName: current ? current.name : '',
        isLoading: false,
      });
    } catch (err: any) {
      set({ error: err.message || 'Failed to load projects', isLoading: false });
    }
  },

  selectProject: async (id: string) => {
    const { projects } = get();
    const proj = projects.find((p) => p.id === id);
    if (proj) {
      await api.projects.setCurrent(id);
      set({
        currentProject: proj,
        currentProjectName: proj.name,
      });
    }
  },

  createProject: async (name, description, engine, stage) => {
    set({ isLoading: true, error: null });
    try {
      const newProj = await api.projects.create({ name, description, engine, stage });
      const projects = [...get().projects, newProj];
      set({
        projects,
        currentProject: newProj,
        currentProjectName: newProj.name,
        isLoading: false,
      });
      return newProj;
    } catch (err: any) {
      set({ error: err.message || 'Failed to create project', isLoading: false });
      throw err;
    }
  },

  updateProject: async (id, updates) => {
    set({ isLoading: true, error: null });
    try {
      const updated = await api.projects.update(id, updates);
      const projects = get().projects.map((p) => (p.id === id ? updated : p));
      set({
        projects,
        currentProject: get().currentProject?.id === id ? updated : get().currentProject,
        currentProjectName: get().currentProject?.id === id ? updated.name : get().currentProjectName,
        isLoading: false,
      });
      return updated;
    } catch (err: any) {
      set({ error: err.message || 'Failed to update project', isLoading: false });
      throw err;
    }
  },

  setProjectName: (name: string) => set({ currentProjectName: name }),
}));
