import * as React from "react"
import { cn } from "@/lib/utils"

interface TabsProps extends React.HTMLAttributes<HTMLDivElement> {
  tabs: { id: string; label: string }[];
  activeTab: string;
  onTabChange: (id: string) => void;
}

/** Underlined tabs: engraved labels, crimson-to-gold bar under the active one. */
export function Tabs({ tabs, activeTab, onTabChange, className, ...props }: TabsProps) {
  return (
    <div role="tablist" className={cn("flex gap-1 border-b border-gold/15", className)} {...props}>
      {tabs.map((tab) => {
        const active = activeTab === tab.id;
        return (
          <button
            key={tab.id}
            role="tab"
            aria-selected={active}
            onClick={() => onTabChange(tab.id)}
            className={cn(
              "relative px-4 py-2.5 font-display text-xs font-semibold uppercase tracking-[0.16em] transition-colors",
              active ? "text-gold-light" : "text-marble-dim hover:text-marble"
            )}
          >
            {tab.label}
            <span
              className={cn(
                "absolute inset-x-2 -bottom-px h-0.5 rounded-full bg-gradient-to-r from-crimson via-gold to-crimson transition-opacity",
                active ? "opacity-100" : "opacity-0"
              )}
            />
          </button>
        );
      })}
    </div>
  )
}
