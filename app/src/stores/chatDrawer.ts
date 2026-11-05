import { create } from 'zustand';

/** The AI chat panel docked at the right of every page (PRD §38) */
interface ChatDrawerState {
  open: boolean;
  toggle: () => void;
  close: () => void;
}

const KEY = 'ludium_chat_drawer_open';

function initialOpen(): boolean {
  try {
    return localStorage.getItem(KEY) === 'true';
  } catch {
    return false;
  }
}

function remember(open: boolean) {
  try {
    localStorage.setItem(KEY, String(open));
  } catch {
    // the panel just starts closed next time
  }
}

export const useChatDrawer = create<ChatDrawerState>((set, get) => ({
  open: initialOpen(),
  toggle: () => {
    const open = !get().open;
    remember(open);
    set({ open });
  },
  close: () => {
    remember(false);
    set({ open: false });
  },
}));
