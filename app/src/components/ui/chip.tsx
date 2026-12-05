import * as React from "react"
import { cn } from "@/lib/utils"

export interface ChipProps extends React.HTMLAttributes<HTMLDivElement> {
  type?: '3d' | 'environment' | 'character' | 'audio' | 'ui' | 'code' | 'neutral';
}

/** Tag chip: dark plate with a hairline border in the tag's hue. */
const Chip = React.forwardRef<HTMLDivElement, ChipProps>(
  ({ className, type = 'neutral', children, ...props }, ref) => {
    return (
      <div
        ref={ref}
        className={cn(
          "inline-flex items-center gap-1.5 rounded-sm border bg-obsidian/60 px-2.5 py-1 text-xs font-medium",
          {
            'border-purple/35 text-purple': type === '3d',
            'border-laurel/35 text-laurel': type === 'environment',
            'border-crimson-light/35 text-crimson-light': type === 'character',
            'border-gold/35 text-gold-light': type === 'audio',
            'border-bronze-light/35 text-bronze-light': type === 'ui',
            'border-stone/35 text-marble-dim': type === 'code',
            'border-marble/15 text-marble/90': type === 'neutral',
          },
          className
        )}
        {...props}
      >
        {children}
      </div>
    )
  }
)
Chip.displayName = "Chip"

export { Chip }
