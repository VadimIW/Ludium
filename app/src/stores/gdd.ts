import { create } from 'zustand';
import { api, type GameDesignDocument } from '@/lib/api';

interface GddState {
  gdd: GameDesignDocument | null;
  isLoading: boolean;
  error: string | null;

  loadGdd: (projectId: string) => Promise<void>;
  saveGdd: (gdd: GameDesignDocument) => Promise<void>;
  updateSectionContent: (sectionId: string, content: string) => void;
}

export const useGddStore = create<GddState>((set, get) => ({
  gdd: null,
  isLoading: false,
  error: null,

  loadGdd: async (projectId: string) => {
    set({ isLoading: true, error: null });
    try {
      const gdd = await api.gdd.get(projectId);
      set({ gdd, isLoading: false });
    } catch (err: any) {
      set({ error: err.message || 'Failed to load GDD', isLoading: false });
    }
  },

  saveGdd: async (gdd: GameDesignDocument) => {
    set({ isLoading: true, error: null });
    try {
      await api.gdd.save(gdd);
      set({ gdd, isLoading: false });
    } catch (err: any) {
      set({ error: err.message || 'Failed to save GDD', isLoading: false });
      throw err;
    }
  },

  updateSectionContent: (sectionId: string, content: string) => {
    const { gdd } = get();
    if (!gdd) return;
    const updatedSections = gdd.sections.map((s) =>
      s.id === sectionId ? { ...s, content } : s
    );
    const updated = { ...gdd, sections: updatedSections };
    set({ gdd: updated });
    api.gdd.save(updated).catch(console.error);
  },
}));
