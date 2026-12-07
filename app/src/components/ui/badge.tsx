import * as React from "react"
import { cn } from "@/lib/utils"

type Tone = 'green' | 'gold' | 'amber' | 'blue' | 'crimson' | 'stone' | 'purple';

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
  green: { box: 'border-laurel/25 text-laurel bg-laurel/10', dot: 'bg-laurel' },
  gold: { box: 'border-gold/25 text-gold-light bg-gold/10', dot: 'bg-gold' },
  amber: { box: 'border-amber/25 text-amber bg-amber/10', dot: 'bg-amber' },
  blue: { box: 'border-midnight/30 text-[#9db0f0] bg-midnight/12', dot: 'bg-midnight' },
  crimson: { box: 'border-crimson-light/25 text-crimson-light bg-crimson/15', dot: 'bg-crimson-light' },
  stone: { box: 'border-white/10 text-marble-dim bg-white/[0.04]', dot: 'bg-stone' },
  purple: { box: 'border-purple/25 text-purple bg-purple/10', dot: 'bg-purple' },
};

export interface BadgeProps extends React.HTMLAttributes<HTMLDivElement> {
  variant?: string;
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
          "inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium whitespace-nowrap",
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
