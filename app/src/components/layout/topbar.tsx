import { useState, useRef, useEffect } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { Bell, ChevronDown, Check, Plus, Search, Sparkles, User } from 'lucide-react';
import { useChatDrawer } from '@/stores/chatDrawer';
import { useProjectStore } from '@/stores/project';
import { useGenerationStore } from '@/stores/generation';
import { TERMINAL_JOB_STATUSES } from '@/lib/api';
import { CreateProjectModal } from '@/components/CreateProjectModal';
import { CommandPalette } from '@/components/CommandPalette';
import { Laurel } from '@/components/roman/Laurel';
import { cn } from '@/lib/utils';

const IS_MAC = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform);

export function Topbar() {
  const navigate = useNavigate();
  const projects = useProjectStore((s) => s.projects);
  const currentProject = useProjectStore((s) => s.currentProject);
  const currentProjectName = useProjectStore((s) => s.currentProjectName);
  const selectProject = useProjectStore((s) => s.selectProject);
  const activeJobs = useGenerationStore(
    (s) => s.jobs.filter((j) => !TERMINAL_JOB_STATUSES.includes(j.status)).length
  );
  const [isOpen, setIsOpen] = useState(false);
  const [isCreateModalOpen, setIsCreateModalOpen] = useState(false);
  const [isPaletteOpen, setIsPaletteOpen] = useState(false);
  const { open: chatOpen, toggle: toggleChat } = useChatDrawer();
  const onAssistantPage = useLocation().pathname === '/ai-assistant';
  const dropdownRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    function handleClickOutside(event: MouseEvent) {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target as Node)) {
        setIsOpen(false);
      }
    }
    function handleKey(event: KeyboardEvent) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setIsPaletteOpen((open) => !open);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('keydown', handleKey);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleKey);
    };
  }, []);

  const handleCreateNew = () => {
    setIsOpen(false);
    setIsCreateModalOpen(true);
  };

  return (
    <header className="z-20 flex h-16 shrink-0 items-center justify-between gap-6 border-b border-gold/15 bg-obsidian/95 px-6">
      <button
        type="button"
        onClick={() => setIsPaletteOpen(true)}
        className="group flex h-10 w-full max-w-md items-center gap-3 rounded-sm border border-bronze/35 bg-obsidian/70 px-3 text-left text-sm text-marble-dim transition-colors hover:border-gold/50 hover:text-marble"
      >
        <Search className="h-4 w-4 text-gold/80" />
        <span className="flex-1 truncate">Search assets, pages and actions…</span>
        <kbd className="rounded border border-bronze/40 bg-obsidian px-1.5 py-0.5 font-mono text-[10px] text-marble-dim group-hover:border-gold/40">
          {IS_MAC ? '⌘K' : 'Ctrl K'}
        </kbd>
      </button>

      <div className="flex items-center gap-4">
        {/* Project selector */}
        <div className="relative" ref={dropdownRef}>
          <button
            onClick={() => setIsOpen(!isOpen)}
            aria-expanded={isOpen}
            className="flex h-11 items-center gap-3 rounded-sm border border-gold/25 bg-obsidian-light/80 py-1 pl-1.5 pr-3 text-left transition-colors hover:border-gold/55"
          >
            <span className="grid h-8 w-8 place-items-center rounded-sm border border-gold/30 bg-gradient-to-b from-burgundy to-obsidian">
              <Laurel className="h-6 w-6" leaves={6} />
            </span>
            <span className="flex flex-col leading-tight">
              <span className="engraved text-[8.5px] text-stone">Project</span>
              <span className="max-w-[180px] truncate font-display text-sm font-semibold text-marble">
                {currentProjectName || 'No project'}
              </span>
            </span>
            <ChevronDown className={cn('ml-1 h-4 w-4 text-gold/80 transition-transform', isOpen && 'rotate-180')} />
          </button>

          {isOpen && (
            <div className="panel absolute right-0 z-50 mt-2 w-72 overflow-hidden py-1 animate-fade-up">
              <div className="engraved border-b border-gold/10 px-3 py-2 text-[9px] text-stone">Switch project</div>
              <div className="max-h-64 overflow-y-auto py-1">
                {projects.length === 0 && <p className="px-3 py-3 text-xs text-marble-dim">No projects yet.</p>}
                {projects.map((proj) => (
                  <button
                    key={proj.id}
                    onClick={() => {
                      selectProject(proj.id);
                      setIsOpen(false);
                    }}
                    className="flex w-full items-center justify-between px-3 py-2 text-left text-xs text-marble transition-colors hover:bg-white/[0.04]"
                  >
                    <div className="truncate">
                      <div className="truncate font-medium">{proj.name}</div>
                      <div className="text-[10px] text-marble-dim">
                        {proj.engine} · {proj.stage}
                      </div>
                    </div>
                    {currentProject?.id === proj.id && <Check className="ml-2 h-3.5 w-3.5 shrink-0 text-gold" />}
                  </button>
                ))}
              </div>
              <div className="border-t border-gold/10 pt-1">
                <button
                  onClick={handleCreateNew}
                  className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs font-medium text-gold-light transition-colors hover:bg-white/[0.04]"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Create new project…
                </button>
              </div>
            </div>
          )}
        </div>

        {!onAssistantPage && (
          <button
            type="button"
            onClick={toggleChat}
            aria-pressed={chatOpen}
            className={cn(
              'flex h-10 items-center gap-2 whitespace-nowrap rounded-sm border px-3 text-sm transition-colors',
              chatOpen
                ? 'border-gold/60 bg-gold/10 text-gold-light'
                : 'border-bronze/30 text-marble hover:border-gold/50'
            )}
          >
            <Sparkles className="h-4 w-4 text-gold" />
            Ask AI
          </button>
        )}

        {/* Activity: lights up while generations run */}
        <button
          type="button"
          onClick={() => navigate('/generations')}
          title={activeJobs > 0 ? `${activeJobs} generation(s) running` : 'No running generations'}
          className="relative grid h-10 w-10 place-items-center rounded-sm text-marble-dim transition-colors hover:bg-white/5 hover:text-gold"
        >
          <Bell className="h-5 w-5" />
          {activeJobs > 0 && (
            <span className="absolute right-1.5 top-1.5 h-2.5 w-2.5 rounded-full border-2 border-obsidian bg-crimson-light animate-pulse" />
          )}
        </button>

        <div className="grid h-10 w-10 place-items-center rounded-full border border-gold/60 bg-gradient-to-b from-crimson to-burgundy shadow-[0_0_0_3px_rgba(11,11,15,1),0_0_0_4px_rgba(212,175,55,0.25)]">
          <User className="h-4 w-4 text-gold-light" aria-label="User" />
        </div>
      </div>

      <CreateProjectModal isOpen={isCreateModalOpen} onClose={() => setIsCreateModalOpen(false)} />
      <CommandPalette
        open={isPaletteOpen}
        onClose={() => setIsPaletteOpen(false)}
        onNewProject={() => setIsCreateModalOpen(true)}
      />
    </header>
  );
}
