import * as React from "react"
import { cn } from "@/lib/utils"

interface TabsProps extends React.HTMLAttributes<HTMLDivElement> {
  tabs: { id: string; label: string; count?: number }[];
  activeTab: string;
  onTabChange: (id: string) => void;
}

export function Tabs({ tabs, activeTab, onTabChange, className, ...props }: TabsProps) {
  return (
    <div role="tablist" className={cn("flex gap-1 border-b border-white/[0.07]", className)} {...props}>
      {tabs.map((tab) => {
        const active = activeTab === tab.id;
        return (
          <button
            key={tab.id}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onTabChange(tab.id)}
            className={cn(
              "relative inline-flex items-center gap-1.5 px-3 py-2.5 text-xs font-medium transition-colors",
              active ? "text-marble" : "text-marble-dim hover:text-marble"
            )}
          >
            <span>{tab.label}</span>
            {tab.count !== undefined && (
              <span
                className={cn(
                  "rounded-full px-1.5 py-0.5 text-[10px] font-mono leading-none",
                  active ? "bg-gold/15 text-gold-light" : "bg-white/[0.06] text-stone"
                )}
              >
                {tab.count}
              </span>
            )}
            <span
              className={cn(
                "absolute inset-x-1 -bottom-px h-0.5 rounded-full bg-gold transition-opacity",
                active ? "opacity-100" : "opacity-0"
              )}
            />
          </button>
        );
      })}
    </div>
  )
}
