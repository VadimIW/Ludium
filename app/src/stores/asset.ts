import { create } from 'zustand';
import { api, type Asset } from '@/lib/api';

interface AssetState {
  assets: Asset[];
  selectedAsset: Asset | null;
  isLoading: boolean;
  error: string | null;

  loadAssets: (projectId: string) => Promise<void>;
  searchAssets: (projectId: string, query: string) => Promise<void>;
  createAsset: (
    projectId: string,
    name: string,
    assetType?: string,
    category?: string
  ) => Promise<Asset>;
  updateAsset: (id: string, fields: Partial<Asset>) => Promise<Asset>;
  deleteAsset: (id: string, projectId: string) => Promise<void>;
  setSelectedAsset: (asset: Asset | null) => void;
}

export const useAssetStore = create<AssetState>((set, get) => ({
  assets: [],
  selectedAsset: null,
  isLoading: false,
  error: null,

  loadAssets: async (projectId: string) => {
    set({ isLoading: true, error: null });
    try {
      const assets = await api.assets.list(projectId);
      // Keep the selection (refreshed: status and current version change) across reloads
      set((state) => ({
        assets,
        selectedAsset:
          assets.find((a) => a.id === state.selectedAsset?.id) || assets[0] || null,
        isLoading: false,
      }));
    } catch (err: any) {
      set({ error: err.message || 'Failed to load assets', isLoading: false });
    }
  },

  searchAssets: async (projectId: string, query: string) => {
    set({ isLoading: true, error: null });
    try {
      const assets = query.trim() ? await api.assets.search(projectId, query) : await api.assets.list(projectId);
      set({ assets, isLoading: false });
    } catch (err: any) {
      set({ error: err.message || 'Failed to search assets', isLoading: false });
    }
  },

  createAsset: async (projectId, name, assetType, category) => {
    set({ isLoading: true, error: null });
    try {
      const newAsset = await api.assets.create({
        projectId,
        name,
        assetType,
        category,
      });
      set({
        assets: [newAsset, ...get().assets],
        selectedAsset: newAsset,
        isLoading: false,
      });
      return newAsset;
    } catch (err: any) {
      set({ error: err.message || 'Failed to create asset', isLoading: false });
      throw err;
    }
  },

  updateAsset: async (id: string, fields: Partial<Asset>) => {
    const previousAssets = get().assets;
    const previousSelected = get().selectedAsset;
    // Optimistic update
    const assets = previousAssets.map((a) => (a.id === id ? { ...a, ...fields } : a));
    const selectedAsset = previousSelected?.id === id ? { ...previousSelected, ...fields } : previousSelected;
    set({ assets, selectedAsset });
    try {
      const updated = await api.assets.update(id, fields);
      return updated;
    } catch (err: any) {
      // Rollback on error
      set({ assets: previousAssets, selectedAsset: previousSelected, error: err.message || 'Failed to update asset' });
      throw err;
    }
  },

  deleteAsset: async (id: string, projectId: string) => {
    try {
      await api.assets.delete(id);
      await get().loadAssets(projectId);
    } catch (err: any) {
      set({ error: err.message || 'Failed to delete asset' });
    }
  },

  setSelectedAsset: (asset: Asset | null) => set({ selectedAsset: asset }),
}));
