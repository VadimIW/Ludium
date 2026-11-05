import * as React from "react"
import { cn } from "@/lib/utils"

export interface ChipProps extends React.HTMLAttributes<HTMLDivElement> {
  type?: '3d' | 'environment' | 'character' | 'audio' | 'ui' | 'code';
}

const Chip = React.forwardRef<HTMLDivElement, ChipProps>(
  ({ className, type = '3d', children, ...props }, ref) => {
    return (
      <div
        ref={ref}
        className={cn(
          "inline-flex items-center rounded-sm px-2 py-1 text-xs font-medium",
          {
            'bg-purple/20 text-purple border border-purple/30': type === '3d',
            'bg-laurel/20 text-laurel border border-laurel/30': type === 'environment',
            'bg-crimson/20 text-crimson border border-crimson/30': type === 'character',
            'bg-gold/20 text-gold border border-gold/30': type === 'audio',
            'bg-bronze/20 text-bronze border border-bronze/30': type === 'ui',
            'bg-stone/20 text-stone border border-stone/30': type === 'code',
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
