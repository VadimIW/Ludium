import type { ReactNode } from 'react';
import { Inbox } from 'lucide-react';
import { cn } from '@/lib/utils';

/** Compact page header bar: title, optional context/chips, and primary actions. */
export function PageHeader({
  title,
  subtitle,
  meta,
  actions,
  sticky = false,
  className,
}: {
  title: ReactNode;
  subtitle?: ReactNode;
  meta?: ReactNode;
  actions?: ReactNode;
  sticky?: boolean;
  className?: string;
}) {
  return (
    <header
      className={cn(
        'shrink-0 border-b border-white/[0.07] bg-obsidian',
        sticky && 'sticky top-0 z-10 bg-obsidian/95 backdrop-blur-sm',
        className
      )}
    >
      <div className="flex flex-wrap items-center justify-between gap-4 px-6 py-4">
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="truncate text-lg font-semibold tracking-tight text-marble">{title}</h1>
            {meta}
          </div>
          {subtitle && <p className="max-w-2xl text-xs leading-relaxed text-marble-dim">{subtitle}</p>}
        </div>
        {actions && <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div>}
      </div>
    </header>
  );
}

/** Backwards-compatible alias for compact headers where pages previously used PageHero. */
export function PageHero({
  title,
  subtitle,
  actions,
  children,
  className,
}: {
  eyebrow?: string;
  title: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children?: ReactNode;
  size?: 'md' | 'lg';
  className?: string;
}) {
  return (
    <PageHeader
      title={title}
      subtitle={subtitle}
      meta={children}
      actions={actions}
      className={cn('rounded-lg border border-white/[0.08] bg-obsidian-light', className)}
    />
  );
}

/** Clean section heading with an optional subtitle and right-aligned action. */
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
    <div className={cn('flex items-center justify-between gap-3', className)}>
      <div className="flex min-w-0 items-center gap-2">
        {icon && <span className="shrink-0 text-marble-dim">{icon}</span>}
        <h2 className="truncate text-sm font-semibold text-marble">{title}</h2>
        {subtitle && <span className="hidden truncate text-xs text-stone xl:inline">{subtitle}</span>}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

/** Quiet icon container for stats, activity rows, and panel headers. */
export function Medallion({
  children,
  size = 'md',
  tone = 'gold',
  className,
}: {
  children: ReactNode;
  size?: 'sm' | 'md' | 'lg';
  tone?: 'gold' | 'crimson' | 'laurel' | 'neutral';
  className?: string;
}) {
  return (
    <div
      className={cn(
        'grid shrink-0 place-items-center rounded-md border',
        {
          'h-8 w-8 [&_svg]:h-4 [&_svg]:w-4': size === 'sm',
          'h-9 w-9 [&_svg]:h-4 [&_svg]:w-4': size === 'md',
          'h-10 w-10 [&_svg]:h-5 [&_svg]:w-5': size === 'lg',
          'border-gold/20 bg-gold/10 text-gold': tone === 'gold',
          'border-crimson-light/20 bg-crimson/15 text-crimson-light': tone === 'crimson',
          'border-laurel/25 bg-laurel/10 text-laurel': tone === 'laurel',
          'border-white/[0.08] bg-obsidian-lighter text-marble-dim': tone === 'neutral',
        },
        className
      )}
    >
      {children}
    </div>
  );
}

/** Minimal centered empty state. */
export function EmptyState({
  title,
  hint,
  action,
  icon,
  className,
}: {
  title: string;
  hint?: ReactNode;
  action?: ReactNode;
  icon?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn('flex flex-col items-center justify-center gap-2.5 py-12 text-center', className)}>
      <div className="grid h-10 w-10 place-items-center rounded-lg border border-white/[0.08] bg-obsidian-lighter text-stone">
        {icon ?? <Inbox className="h-5 w-5" />}
      </div>
      <p className="text-sm font-medium text-marble">{title}</p>
      {hint && <p className="max-w-sm text-xs leading-relaxed text-marble-dim">{hint}</p>}
      {action && <div className="pt-1">{action}</div>}
    </div>
  );
}

/** Simple hairline divider. */
export function OrnamentRule({ className }: { className?: string }) {
  return <div className={cn('h-px w-full bg-white/[0.07]', className)} aria-hidden="true" />;
}
