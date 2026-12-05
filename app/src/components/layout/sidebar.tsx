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
import { Laurel } from '@/components/roman/Laurel';
import { OrnamentRule } from '@/components/roman/ornaments';
import { RomanScene } from '@/components/roman/RomanScene';
import { useGenerationStore } from '@/stores/generation';
import { TERMINAL_JOB_STATUSES } from '@/lib/api';
import { MOTTO } from '@/lib/roman';

interface NavEntry {
  name: string;
  path: string;
  icon: LucideIcon;
}

const SECTIONS: { title: string; items: NavEntry[] }[] = [
  {
    title: 'Main',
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
  {
    title: 'Manage',
    items: [{ name: 'Settings', path: '/settings', icon: Settings }],
  },
];

export function Sidebar() {
  const { pathname } = useLocation();
  const activeJobs = useGenerationStore(
    (s) => s.jobs.filter((j) => !TERMINAL_JOB_STATUSES.includes(j.status)).length
  );

  return (
    <aside className="relative flex h-full w-[252px] shrink-0 flex-col border-r border-gold/15 bg-gradient-to-b from-obsidian-light via-obsidian to-obsidian shadow-[inset_-1px_0_0_rgba(241,217,138,0.04)]">
      {/* Brand */}
      <Link to="/" className="group flex flex-col items-center px-6 pt-6 pb-4" aria-label="Ludium home">
        <div className="flex items-center gap-2.5">
          <Laurel className="h-10 w-10 transition-transform duration-500 group-hover:rotate-[8deg]" />
          <span className="font-display text-[30px] font-bold leading-none text-gold-metal">Ludium</span>
        </div>
        <span className="engraved mt-2 text-center text-[8.5px] leading-[1.9] tracking-[0.34em] text-stone">
          AI-native tools
          <br />
          for game creators
        </span>
      </Link>
      <OrnamentRule className="px-6" />

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto px-3 py-4">
        {SECTIONS.map((section) => (
          <div key={section.title} className="mb-5">
            <h2 className="engraved mb-2 flex items-center gap-2 px-3 text-[9.5px] text-stone">
              {section.title}
              <span className="h-px flex-1 bg-gradient-to-r from-stone/30 to-transparent" />
            </h2>
            <div className="flex flex-col gap-1">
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
                      'group relative flex h-10 items-center gap-3 rounded-sm border px-3 text-[14px] transition-all duration-150',
                      isActive
                        ? 'border-gold/35 bg-gradient-to-r from-crimson/80 via-burgundy/70 to-burgundy/30 text-marble shadow-[inset_0_1px_0_rgba(255,220,200,0.08),0_6px_16px_-10px_rgba(155,28,49,0.9)]'
                        : 'border-transparent text-marble-dim hover:border-gold/10 hover:bg-white/[0.03] hover:text-marble'
                    )}
                  >
                    {isActive && <span className="absolute -left-3 top-1.5 bottom-1.5 w-[3px] rounded-r bg-gold" />}
                    <Icon
                      className={cn(
                        'h-[18px] w-[18px] transition-colors',
                        isActive ? 'text-gold-light' : 'text-stone group-hover:text-gold'
                      )}
                      strokeWidth={1.6}
                    />
                    <span className="flex-1">{item.name}</span>
                    {badge !== null && (
                      <span className="grid h-5 min-w-5 place-items-center rounded-full border border-gold/40 bg-gold/15 px-1.5 text-[10px] font-semibold text-gold-light animate-glow">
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

      {/* Arch vignette with the motto */}
      <div className="px-4 pb-4 [@media(max-height:780px)]:hidden">
        <div className="relative h-40 overflow-hidden rounded-t-[999px] rounded-b-md border border-gold/25 shadow-[inset_0_0_0_3px_rgba(11,11,15,0.9),inset_0_0_0_4px_rgba(212,175,55,0.15)]">
          <RomanScene viewBox="560 150 330 270" align="xMidYMid" className="absolute inset-0 h-full w-full" />
          <div className="absolute inset-0 bg-gradient-to-t from-obsidian via-obsidian/30 to-transparent" />
          <div className="absolute inset-x-0 bottom-3 text-center">
            <p className="engraved text-[10px] leading-relaxed tracking-[0.3em] text-gold-light">{MOTTO}</p>
            <p className="mt-0.5 text-[10px] italic text-marble-dim">From ideas to legendary worlds</p>
          </div>
        </div>
      </div>
    </aside>
  );
}
