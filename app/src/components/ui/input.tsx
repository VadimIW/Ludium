import * as React from "react"
import { cn } from "@/lib/utils"
import { Search } from "lucide-react"

export interface InputProps extends React.InputHTMLAttributes<HTMLInputElement> {
  isSearch?: boolean;
  /** Keyboard hint shown at the right of a search field */
  shortcut?: string;
}

const Input = React.forwardRef<HTMLInputElement, InputProps>(
  ({ className, type, isSearch, shortcut, ...props }, ref) => {
    return (
      <div className="relative flex items-center w-full">
        {isSearch && (
          <Search className="pointer-events-none absolute left-3 h-4 w-4 text-gold/70" />
        )}
        <input
          type={type}
          className={cn(
            "field h-10 file:border-0 file:bg-transparent file:text-sm file:font-medium disabled:cursor-not-allowed disabled:opacity-50",
            isSearch && "pl-9",
            isSearch && shortcut && "pr-14",
            className
          )}
          ref={ref}
          {...props}
        />
        {isSearch && shortcut && (
          <kbd className="pointer-events-none absolute right-2.5 inline-flex h-5 select-none items-center rounded border border-bronze/40 bg-obsidian px-1.5 font-mono text-[10px] font-medium text-marble-dim">
            {shortcut}
          </kbd>
        )}
      </div>
    )
  }
)
Input.displayName = "Input"

export { Input }
