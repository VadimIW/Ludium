import { useEffect } from 'react';
import { Sidebar } from './components/layout/sidebar';
import { Topbar } from './components/layout/topbar';
import { Outlet, useLocation } from 'react-router-dom';
import { useProjectStore } from './stores/project';
import { useChatDrawer } from './stores/chatDrawer';
import { ChatDrawer } from './components/ChatDrawer';

export default function App() {
  const loadProjects = useProjectStore((s) => s.loadProjects);
  const chatOpen = useChatDrawer((s) => s.open);
  const { pathname } = useLocation();
  // The assistant page is the full-size version of the panel
  const showChat = chatOpen && pathname !== '/ai-assistant';

  useEffect(() => {
    loadProjects();
  }, [loadProjects]);

  return (
    <div className="flex h-screen w-full overflow-hidden bg-obsidian text-marble">
      <Sidebar />
      <div className="flex min-w-0 flex-1 flex-col">
        <Topbar />
        <div className="flex min-h-0 flex-1">
          <main className="flex min-w-0 flex-1 flex-col overflow-hidden">
            <Outlet />
          </main>
          {showChat && <ChatDrawer />}
        </div>
      </div>
    </div>
  );
}
