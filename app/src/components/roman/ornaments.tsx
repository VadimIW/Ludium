import type { ReactNode } from 'react';
import { cn } from '@/lib/utils';
import { RomanScene } from './RomanScene';
import { Laurel } from './Laurel';

/** Page banner: engraved eyebrow, metallic title, the Forum at sunset behind it. */
export function PageHero({
  eyebrow,
  title,
  subtitle,
  actions,
  children,
  size = 'md',
  className,
}: {
  eyebrow: string;
  title: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  /** Extra content under the subtitle (tags, chips) */
  children?: ReactNode;
  size?: 'md' | 'lg';
  className?: string;
}) {
  return (
    <section
      className={cn(
        'panel corners @container relative overflow-hidden shrink-0 animate-fade-up',
        size === 'lg' ? 'min-h-[260px]' : 'min-h-[176px]',
        className
      )}
    >
      <RomanScene className="absolute inset-0 h-full w-full" />
      {/* Darken the left half so the title always reads */}
      <div className="absolute inset-0 bg-gradient-to-r from-obsidian via-obsidian/85 to-obsidian/0 md:via-obsidian/80 md:to-transparent" />
      <div className="absolute inset-0 bg-gradient-to-t from-obsidian/70 via-transparent to-obsidian/30" />
      <div
        className={cn(
          'relative z-10 flex h-full',
          size === 'lg'
            ? 'min-h-[260px] flex-col justify-center gap-3 p-10'
            : 'min-h-[176px] flex-col justify-end gap-4 px-8 py-6 @4xl:flex-row @4xl:items-end @4xl:justify-between'
        )}
      >
        <div className="flex min-w-0 flex-col gap-2.5">
          <span className="engraved text-[11px] text-gold/90">{eyebrow}</span>
          <h1
            className={cn(
              'max-w-3xl font-display font-bold leading-[1.05] text-marble-metal drop-shadow-[0_2px_12px_rgba(0,0,0,0.6)]',
              size === 'lg' ? 'text-5xl' : 'text-[34px]'
            )}
          >
            {title}
          </h1>
          {subtitle && <p className="max-w-xl text-[15px] leading-relaxed text-marble/85">{subtitle}</p>}
          {children}
          {size === 'lg' && actions && <div className="mt-2 flex flex-wrap items-center gap-3">{actions}</div>}
        </div>
        {size === 'md' && actions && (
          <div className="flex shrink-0 flex-wrap items-center gap-3 @4xl:justify-end">{actions}</div>
        )}
      </div>
    </section>
  );
}

/** Engraved section title with a fading gold rule and an optional action on the right. */
export function SectionHeading({
  title,
  subtitle,
  action,
  icon,
  className,
}: {
  title: string;
  subtitle?: string;
  action?: ReactNode;
  icon?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn('flex items-center gap-4', className)}>
      {icon && <span className="text-gold">{icon}</span>}
      <h2 className="engraved text-[13px] text-marble shrink-0">{title}</h2>
      {subtitle && (
        <span className="hidden xl:inline engraved text-[9px] tracking-[0.32em] text-stone shrink-0">
          {subtitle}
        </span>
      )}
      <div className="rule-gold flex-1" />
      {action}
    </div>
  );
}

/** Round gold-rimmed plate holding an icon (stats, activity, empty states). */
export function Medallion({
  children,
  size = 'md',
  tone = 'gold',
  className,
}: {
  children: ReactNode;
  size?: 'sm' | 'md' | 'lg';
  tone?: 'gold' | 'crimson' | 'laurel';
  className?: string;
}) {
  return (
    <div
      className={cn(
        'relative grid shrink-0 place-items-center rounded-full border bg-[radial-gradient(circle_at_35%_30%,#2a2530,#0e0d12_70%)] shadow-[inset_0_1px_0_rgba(241,217,138,0.15),0_6px_16px_-8px_rgba(0,0,0,0.9)]',
        {
          'h-9 w-9 [&_svg]:h-4 [&_svg]:w-4': size === 'sm',
          'h-12 w-12 [&_svg]:h-5 [&_svg]:w-5': size === 'md',
          'h-16 w-16 [&_svg]:h-7 [&_svg]:w-7': size === 'lg',
          'border-gold/45 text-gold': tone === 'gold',
          'border-crimson-light/50 text-crimson-light': tone === 'crimson',
          'border-laurel/50 text-laurel': tone === 'laurel',
        },
        className
      )}
    >
      {children}
    </div>
  );
}

/** Centered empty state: laurel, a short engraved line and a hint. */
export function EmptyState({
  title,
  hint,
  action,
  className,
}: {
  title: string;
  hint?: ReactNode;
  action?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn('flex flex-col items-center justify-center gap-3 py-12 text-center', className)}>
      <Laurel className="h-14 w-14 opacity-70" />
      <p className="engraved text-xs text-marble">{title}</p>
      {hint && <p className="max-w-sm text-sm text-marble-dim">{hint}</p>}
      {action}
    </div>
  );
}

/** Hairline with a gold lozenge in the middle, a quiet divider. */
export function OrnamentRule({ className }: { className?: string }) {
  return (
    <div className={cn('flex items-center gap-2', className)} aria-hidden="true">
      <span className="h-px flex-1 bg-gradient-to-r from-transparent to-gold/40" />
      <span className="h-1.5 w-1.5 rotate-45 border border-gold/70" />
      <span className="h-1 w-1 rotate-45 bg-gold/80" />
      <span className="h-1.5 w-1.5 rotate-45 border border-gold/70" />
      <span className="h-px flex-1 bg-gradient-to-l from-transparent to-gold/40" />
    </div>
  );
}
