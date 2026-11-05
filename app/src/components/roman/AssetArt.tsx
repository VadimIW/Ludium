import {
  Amphora,
  Castle,
  Flame,
  Landmark,
  Layers,
  LayoutDashboard,
  Music,
  Ship,
  Sparkles,
  Swords,
  Trees,
  UserRound,
  type LucideIcon,
} from 'lucide-react';
import { cn } from '@/lib/utils';

const ART: Record<string, { icon: LucideIcon; glow: string; base: string }> = {
  characters: { icon: UserRound, glow: '#c2334b', base: '#2a0f16' },
  weapons: { icon: Swords, glow: '#d4af37', base: '#241a0c' },
  environment: { icon: Trees, glow: '#5daa74', base: '#0f1d14' },
  props: { icon: Amphora, glow: '#e3a33b', base: '#26170c' },
  vehicles: { icon: Ship, glow: '#6f7fd0', base: '#121528' },
  architecture: { icon: Landmark, glow: '#f1d98a', base: '#1f1a12' },
  buildings: { icon: Castle, glow: '#c29a62', base: '#1e170f' },
  textures: { icon: Layers, glow: '#a48fe0', base: '#1a1428' },
  audio: { icon: Music, glow: '#a48fe0', base: '#1a1428' },
  ui: { icon: LayoutDashboard, glow: '#8e877b', base: '#18171b' },
  vfx: { icon: Flame, glow: '#e05a6f', base: '#2a0f16' },
  effects: { icon: Sparkles, glow: '#f1d98a', base: '#1f1a12' },
};

/**
 * Placeholder artwork for an asset without a rendered thumbnail: the category's emblem in
 * gold under an arch, lit in the category's hue.
 */
export function AssetArt({ category, className }: { category?: string; className?: string }) {
  const art = ART[(category || '').toLowerCase()] ?? ART.props;
  const Icon = art.icon;
  return (
    <div
      className={cn('relative overflow-hidden', className)}
      style={{
        background: `radial-gradient(120% 90% at 50% 100%, ${art.glow}33, transparent 60%), linear-gradient(180deg, ${art.base}, #0b0b0f)`,
      }}
    >
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 h-full w-full" aria-hidden="true">
        <path d="M22 100V44a28 28 0 0 1 56 0v56" fill="none" stroke="#d4af37" strokeOpacity="0.22" strokeWidth="0.6" vectorEffect="non-scaling-stroke" />
        <path d="M14 100V40a36 36 0 0 1 72 0v60" fill="none" stroke="#d4af37" strokeOpacity="0.1" strokeWidth="0.6" vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="absolute inset-0 grid place-items-center">
        <Icon
          className="h-1/3 w-1/3 max-h-16 max-w-16 text-gold-light"
          strokeWidth={1.1}
          style={{ filter: `drop-shadow(0 0 14px ${art.glow}aa)` }}
        />
      </div>
      <div className="absolute inset-x-0 bottom-0 h-1/3 bg-gradient-to-t from-obsidian/80 to-transparent" />
    </div>
  );
}
