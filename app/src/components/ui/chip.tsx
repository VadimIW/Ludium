import * as React from "react"
import { cn } from "@/lib/utils"

export interface ChipProps extends React.HTMLAttributes<HTMLDivElement> {
  type?: '3d' | 'environment' | 'character' | 'audio' | 'ui' | 'code' | 'neutral';
}

const Chip = React.forwardRef<HTMLDivElement, ChipProps>(
  ({ className, type = 'neutral', children, ...props }, ref) => {
    return (
      <div
        ref={ref}
        className={cn(
          "inline-flex items-center gap-1.5 rounded-md border bg-obsidian-lighter px-2 py-0.5 text-xs font-medium",
          {
            'border-purple/25 text-purple': type === '3d',
            'border-laurel/25 text-laurel': type === 'environment',
            'border-crimson-light/25 text-crimson-light': type === 'character',
            'border-gold/25 text-gold-light': type === 'audio',
            'border-white/10 text-marble-dim': type === 'ui' || type === 'code' || type === 'neutral',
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
