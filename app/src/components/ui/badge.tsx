import * as React from "react"
import { cn } from "@/lib/utils"

type Tone = 'green' | 'gold' | 'amber' | 'blue' | 'crimson' | 'stone' | 'purple';

/**
 * Status tone for a badge variant. Accepts the design variants and also raw asset / job
 * statuses (pages pass `status.toLowerCase()`), so every status gets a meaningful color.
 */
function toneFor(variant: string): { tone: Tone; pulse: boolean } {
  switch (variant.toLowerCase()) {
    case 'online':
    case 'completed':
    case 'approved':
    case 'ready':
    case 'exported':
      return { tone: 'green', pulse: false };
    case 'generating':
    case 'generatinggeometry':
    case 'generatingtexture':
    case 'generatingreference':
    case 'downloadingmodel':
      return { tone: 'blue', pulse: true };
    case 'processing':
    case 'generated':
    case 'meshgenerated':
    case 'validating':
    case 'inspecting':
    case 'queued':
      return { tone: 'gold', pulse: variant.toLowerCase() === 'queued' };
    case 'review':
    case 'readyforreview':
      return { tone: 'amber', pulse: false };
    case 'specready':
    case 'readytogenerate':
    case 'referenceapproved':
      return { tone: 'purple', pulse: false };
    case 'failed':
    case 'cancelled':
      return { tone: 'crimson', pulse: false };
    default:
      return { tone: 'stone', pulse: false };
  }
}

const TONES: Record<Tone, { box: string; dot: string }> = {
  green: { box: 'border-laurel/45 text-laurel bg-laurel-deep/25', dot: 'bg-laurel' },
  gold: { box: 'border-gold/45 text-gold-light bg-gold/10', dot: 'bg-gold' },
  amber: { box: 'border-amber/45 text-amber bg-amber/10', dot: 'bg-amber' },
  blue: { box: 'border-midnight/50 text-[#a9b6f2] bg-midnight/10', dot: 'bg-midnight' },
  crimson: { box: 'border-crimson-light/45 text-crimson-light bg-crimson/15', dot: 'bg-crimson-light' },
  stone: { box: 'border-stone/40 text-marble-dim bg-stone/10', dot: 'bg-stone' },
  purple: { box: 'border-purple/45 text-purple bg-purple-deep/40', dot: 'bg-purple' },
};

export interface BadgeProps extends React.HTMLAttributes<HTMLDivElement> {
  /** Design variant (online, generating, processing, completed, failed, draft) or a raw status */
  variant?: string;
  /** Hide the leading status dot */
  plain?: boolean;
}

const Badge = React.forwardRef<HTMLDivElement, BadgeProps>(
  ({ className, variant = 'draft', plain, children, ...props }, ref) => {
    const { tone, pulse } = toneFor(variant || 'draft');
    const t = TONES[tone];
    return (
      <div
        ref={ref}
        className={cn(
          "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold tracking-wide whitespace-nowrap",
          t.box,
          className
        )}
        {...props}
      >
        {!plain && (
          <span className={cn("h-1.5 w-1.5 shrink-0 rounded-full", t.dot, pulse && "animate-pulse")} />
        )}
        {children}
      </div>
    )
  }
)
Badge.displayName = "Badge"

export { Badge }
