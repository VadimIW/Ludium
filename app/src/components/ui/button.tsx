import * as React from "react"
import { cn } from "@/lib/utils"

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  /**
   * primary: senate crimson with a gold edge (main actions); gold: imperial gold (the hero
   * "create" action); secondary: gold outline; ghost: text only; danger: destructive.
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
          "relative inline-flex items-center justify-center gap-2 rounded-sm font-medium whitespace-nowrap transition-all duration-150 select-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-gold/60 focus-visible:ring-offset-1 focus-visible:ring-offset-obsidian active:translate-y-px disabled:pointer-events-none disabled:opacity-45 [&_svg]:shrink-0",
          {
            'border border-gold/45 bg-gradient-to-b from-[#b12740] via-crimson to-[#6d1222] text-marble shadow-[inset_0_1px_0_rgba(255,220,200,0.18),0_6px_18px_-8px_rgba(155,28,49,0.9)] hover:border-gold/80 hover:from-[#c22d48] hover:to-[#7d1528]':
              variant === 'primary',
            'border border-[#f6e3a1]/60 bg-gradient-to-b from-[#f3d77f] via-gold to-[#a8831f] text-obsidian font-semibold shadow-[inset_0_1px_0_rgba(255,255,255,0.45),0_6px_18px_-8px_rgba(212,175,55,0.8)] hover:brightness-110':
              variant === 'gold',
            'border border-gold/35 bg-obsidian/40 text-marble hover:border-gold/70 hover:bg-gold/5 hover:text-gold-light':
              variant === 'secondary',
            'bg-transparent text-marble-dim hover:bg-white/5 hover:text-marble':
              variant === 'ghost',
            'border border-crimson-light/40 bg-crimson/20 text-crimson-light hover:bg-crimson hover:text-marble':
              variant === 'danger',
            'h-8 px-3 text-xs': size === 'sm',
            'h-10 px-4 text-sm': size === 'md',
            'h-12 px-7 text-base': size === 'lg',
          },
          (variant === 'primary' || variant === 'gold') && 'font-display tracking-[0.08em]',
          className
        )}
        {...props}
      />
    )
  }
)
Button.displayName = "Button"

export { Button }
