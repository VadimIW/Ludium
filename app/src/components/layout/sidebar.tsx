import { Link, useLocation } from 'react-router-dom';
import { cn } from '@/lib/utils';
import {
  Home,
  Sparkles,
  Package,
  BookOpen,
  Palette,
  Layers,
  Settings
} from 'lucide-react';

const MAIN_NAV = [
  { name: 'Home', path: '/', icon: Home },
  { name: 'AI Assistant', path: '/ai-assistant', icon: Sparkles },
];

const WORKSPACE_NAV = [
  { name: 'Assets', path: '/assets', icon: Package },
  { name: 'Game Design', path: '/game-design', icon: BookOpen },
  { name: 'Art Direction', path: '/art-direction', icon: Palette },
  { name: 'Generations', path: '/generations', icon: Layers },
  { name: 'Settings', path: '/settings', icon: Settings },
];

export function Sidebar() {
  const location = useLocation();

  const NavItem = ({ item }: { item: any }) => {
    const isActive = location.pathname === item.path;
    return (
      <Link
        to={item.path}
        className={cn(
          "flex items-center gap-3 px-4 py-2 text-sm transition-colors",
          isActive 
            ? "bg-gold/10 text-gold border-l-2 border-gold" 
            : "text-marble-dim hover:bg-obsidian-light hover:text-marble border-l-2 border-transparent"
        )}
      >
        <item.icon className="w-4 h-4" />
        {item.name}
      </Link>
    );
  };

  return (
    <aside className="w-64 bg-obsidian-light border-r border-bronze/20 flex flex-col h-full shrink-0">
      <div className="h-16 flex items-center px-6 border-b border-bronze/20">
        <h1 className="font-display text-xl font-bold text-gold tracking-widest uppercase">Ludium</h1>
      </div>

      <div className="flex-1 overflow-y-auto py-6">
        <div className="mb-6">
          <h2 className="px-6 mb-2 text-xs font-semibold text-stone uppercase tracking-wider">Main</h2>
          <div className="flex flex-col">
            {MAIN_NAV.map(item => <NavItem key={item.path} item={item} />)}
          </div>
        </div>

        <div>
          <h2 className="px-6 mb-2 text-xs font-semibold text-stone uppercase tracking-wider">Workspace</h2>
          <div className="flex flex-col">
            {WORKSPACE_NAV.map(item => <NavItem key={item.path} item={item} />)}
          </div>
        </div>
      </div>
    </aside>
  );
}
