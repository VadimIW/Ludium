import { useEffect } from 'react';
import { Sidebar } from './components/layout/sidebar';
import { Topbar } from './components/layout/topbar';
import { Footer } from './components/layout/footer';
import { Outlet } from 'react-router-dom';
import { useProjectStore } from './stores/project';

export default function App() {
  const loadProjects = useProjectStore((s) => s.loadProjects);

  useEffect(() => {
    loadProjects();
  }, [loadProjects]);
  return (
    <div className="flex h-screen w-full flex-col overflow-hidden text-marble">
      <div className="flex min-h-0 flex-1">
        <Sidebar />
        <div className="flex min-w-0 flex-1 flex-col">
          <Topbar />
          <main className="flex flex-1 flex-col overflow-hidden">
            <Outlet />
          </main>
        </div>
      </div>
      <Footer />
    </div>
  );
}
