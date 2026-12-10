import { Link, useLocation } from 'react-router-dom';
import { cn } from '@/lib/utils';
import {
  Home,
  Sparkles,
  Box,
  ScrollText,
  Palette,
  WandSparkles,
  Settings,
  type LucideIcon,
} from 'lucide-react';
import { useGenerationStore } from '@/stores/generation';
import { TERMINAL_JOB_STATUSES } from '@/lib/api';

interface NavEntry {
  name: string;
  path: string;
  icon: LucideIcon;
}

const SECTIONS: { title: string; items: NavEntry[] }[] = [
  {
    title: 'Overview',
    items: [
      { name: 'Home', path: '/', icon: Home },
      { name: 'AI Assistant', path: '/ai-assistant', icon: Sparkles },
    ],
  },
  {
    title: 'Workspace',
    items: [
      { name: 'Asset Studio', path: '/assets', icon: Box },
      { name: 'Game Design', path: '/game-design', icon: ScrollText },
      { name: 'Art Direction', path: '/art-direction', icon: Palette },
      { name: 'Generations', path: '/generations', icon: WandSparkles },
    ],
  },
];

export function Sidebar() {
  const { pathname } = useLocation();
  const activeJobs = useGenerationStore(
    (s) => s.jobs.filter((j) => !TERMINAL_JOB_STATUSES.includes(j.status)).length
  );

  const settingsActive = pathname.startsWith('/settings');

  return (
    <aside className="flex h-full w-[220px] shrink-0 flex-col border-r border-white/[0.07] bg-obsidian-light">
      {/* Brand */}
      <Link
        to="/"
        className="flex h-14 shrink-0 items-center border-b border-white/[0.07] px-4"
        aria-label="Ludium home"
      >
        <img
          src="/ludium-logo.svg"
          alt="Ludium"
          width={477}
          height={128}
          className="h-7 w-auto"
        />
      </Link>

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto px-2.5 py-4 space-y-5">
        {SECTIONS.map((section) => (
          <div key={section.title}>
            <h2 className="mb-1.5 px-2.5 text-[11px] font-medium text-stone">
              {section.title}
            </h2>
            <div className="flex flex-col gap-0.5">
              {section.items.map((item) => {
                const isActive = item.path === '/' ? pathname === '/' : pathname.startsWith(item.path);
                const Icon = item.icon;
                const badge = item.path === '/generations' && activeJobs > 0 ? activeJobs : null;
                return (
                  <Link
                    key={item.path}
                    to={item.path}
                    aria-current={isActive ? 'page' : undefined}
                    className={cn(
                      'group relative flex h-9 items-center gap-2.5 rounded-md px-2.5 text-[13px] transition-colors',
                      isActive
                        ? 'bg-white/[0.07] font-medium text-marble'
                        : 'text-marble-dim hover:bg-white/[0.04] hover:text-marble'
                    )}
                  >
                    {isActive && (
                      <span className="absolute left-0 top-1.5 bottom-1.5 w-[2px] rounded-r bg-gold" />
                    )}
                    <Icon
                      className={cn(
                        'h-4 w-4 shrink-0 transition-colors',
                        isActive ? 'text-gold' : 'text-stone group-hover:text-marble-dim'
                      )}
                      strokeWidth={1.75}
                    />
                    <span className="flex-1 truncate">{item.name}</span>
                    {badge !== null && (
                      <span className="grid h-5 min-w-5 place-items-center rounded-full bg-gold/15 px-1.5 font-mono text-[10px] font-semibold text-gold-light">
                        {badge}
                      </span>
                    )}
                  </Link>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      {/* Bottom pinned Settings */}
      <div className="border-t border-white/[0.07] p-2.5">
        <Link
          to="/settings"
          aria-current={settingsActive ? 'page' : undefined}
          className={cn(
            'group relative flex h-9 items-center gap-2.5 rounded-md px-2.5 text-[13px] transition-colors',
            settingsActive
              ? 'bg-white/[0.07] font-medium text-marble'
              : 'text-marble-dim hover:bg-white/[0.04] hover:text-marble'
          )}
        >
          {settingsActive && (
            <span className="absolute left-0 top-1.5 bottom-1.5 w-[2px] rounded-r bg-gold" />
          )}
          <Settings
            className={cn(
              'h-4 w-4 shrink-0 transition-colors',
              settingsActive ? 'text-gold' : 'text-stone group-hover:text-marble-dim'
            )}
            strokeWidth={1.75}
          />
          <span className="flex-1 truncate">Settings</span>
        </Link>
      </div>
    </aside>
  );
}
