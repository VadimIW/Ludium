import * as React from "react"
import { cn } from "@/lib/utils"

export interface BadgeProps extends React.HTMLAttributes<HTMLDivElement> {
  variant?: 'online' | 'generating' | 'processing' | 'completed' | 'failed' | 'draft';
}

const Badge = React.forwardRef<HTMLDivElement, BadgeProps>(
  ({ className, variant = 'draft', children, ...props }, ref) => {
    return (
      <div
        ref={ref}
        className={cn(
          "inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold transition-colors focus:outline-none focus:ring-2 focus:ring-ring focus:ring-offset-2",
          {
            'border-laurel text-laurel bg-laurel/10': variant === 'online' || variant === 'completed',
            'border-gold text-gold bg-gold/10': variant === 'processing',
            'border-purple text-purple bg-purple/10 animate-pulse': variant === 'generating',
            'border-crimson text-crimson bg-crimson/10': variant === 'failed',
            'border-stone text-stone bg-stone/10': variant === 'draft',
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
Badge.displayName = "Badge"

export { Badge }
