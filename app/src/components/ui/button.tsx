import * as React from "react"
import { cn } from "@/lib/utils"

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  /**
   * primary / gold: main warm-gold CTA; secondary: neutral dark outline;
   * ghost: subtle hover-only action; danger: destructive crimson tint.
   */
  variant?: 'primary' | 'gold' | 'secondary' | 'ghost' | 'danger';
  size?: 'sm' | 'md' | 'lg';
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = 'primary', size = 'md', ...props }, ref) => {
    return (
      <button
        ref={ref}
        className={cn(
          "inline-flex items-center justify-center gap-1.5 rounded-md font-medium whitespace-nowrap transition-colors duration-150 select-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-gold/60 focus-visible:ring-offset-1 focus-visible:ring-offset-obsidian active:translate-y-px disabled:pointer-events-none disabled:opacity-45 [&_svg]:shrink-0",
          {
            'bg-gold text-obsidian hover:bg-gold-light':
              variant === 'primary' || variant === 'gold',
            'border border-white/12 bg-obsidian-lighter text-marble hover:border-white/22 hover:bg-obsidian-raised':
              variant === 'secondary',
            'bg-transparent text-marble-dim hover:bg-white/[0.06] hover:text-marble':
              variant === 'ghost',
            'border border-crimson-light/30 bg-crimson/15 text-crimson-light hover:bg-crimson/25 hover:text-marble':
              variant === 'danger',
            'h-8 px-3 text-xs': size === 'sm',
            'h-9 px-3.5 text-sm': size === 'md',
            'h-11 px-5 text-sm': size === 'lg',
          },
          className
        )}
        {...props}
      />
    )
  }
)
Button.displayName = "Button"

export { Button }
