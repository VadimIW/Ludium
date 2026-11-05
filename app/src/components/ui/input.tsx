import * as React from "react"
import { cn } from "@/lib/utils"
import { Search } from "lucide-react"

export interface InputProps extends React.InputHTMLAttributes<HTMLInputElement> {
  isSearch?: boolean;
}

const Input = React.forwardRef<HTMLInputElement, InputProps>(
  ({ className, type, isSearch, ...props }, ref) => {
    return (
      <div className="relative flex items-center w-full">
        {isSearch && (
          <Search className="absolute left-3 h-4 w-4 text-marble-dim" />
        )}
        <input
          type={type}
          className={cn(
            "flex h-10 w-full rounded-sm border border-bronze/30 bg-obsidian-light px-3 py-2 text-sm text-marble file:border-0 file:bg-transparent file:text-sm file:font-medium placeholder:text-marble-dim focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-gold focus-visible:border-gold disabled:cursor-not-allowed disabled:opacity-50",
            isSearch && "pl-9",
            className
          )}
          ref={ref}
          {...props}
        />
        {isSearch && (
          <div className="absolute right-3 flex items-center gap-1">
            <kbd className="pointer-events-none inline-flex h-5 select-none items-center gap-1 rounded border border-bronze/30 bg-obsidian px-1.5 font-mono text-[10px] font-medium text-marble-dim">
              <span className="text-xs">⌘</span>K
            </kbd>
          </div>
        )}
      </div>
    )
  }
)
Input.displayName = "Input"

export { Input }
