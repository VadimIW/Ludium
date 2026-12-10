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

const ART: Record<string, { icon: LucideIcon; accent: string }> = {
  characters: { icon: UserRound, accent: 'text-crimson-light/70' },
  weapons: { icon: Swords, accent: 'text-gold/75' },
  environment: { icon: Trees, accent: 'text-laurel/75' },
  props: { icon: Amphora, accent: 'text-amber/75' },
  vehicles: { icon: Ship, accent: 'text-midnight/80' },
  architecture: { icon: Landmark, accent: 'text-gold/70' },
  buildings: { icon: Castle, accent: 'text-bronze-light/80' },
  textures: { icon: Layers, accent: 'text-purple/75' },
  audio: { icon: Music, accent: 'text-purple/75' },
  ui: { icon: LayoutDashboard, accent: 'text-marble-dim/70' },
  vfx: { icon: Flame, accent: 'text-crimson-light/75' },
  effects: { icon: Sparkles, accent: 'text-gold/75' },
};

export function AssetArt({ category, className, image }: {
  category?: string;
  className?: string;
  image?: string;
}) {
  const art = ART[(category || '').toLowerCase()] ?? ART.props;
  const Icon = art.icon;
  return (
    <div
      className={cn(
        'relative grid place-items-center overflow-hidden bg-obsidian-lighter border-b border-white/[0.06]',
        className
      )}
    >
      {image ? (
        <img src={image} alt="" className="absolute inset-0 h-full w-full object-contain" draggable={false} />
      ) : (
        <div className="grid h-12 w-12 place-items-center rounded-lg border border-white/[0.06] bg-obsidian/70">
          <Icon className={cn('h-6 w-6', art.accent)} strokeWidth={1.5} aria-hidden="true" />
        </div>
      )}
    </div>
  );
}
