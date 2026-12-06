import { useState, useRef, useEffect } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { Bell, ChevronDown, Check, Folder, Plus, Search, Sparkles } from 'lucide-react';
import { useChatDrawer } from '@/stores/chatDrawer';
import { useProjectStore } from '@/stores/project';
import { useGenerationStore } from '@/stores/generation';
import { TERMINAL_JOB_STATUSES } from '@/lib/api';
import { CreateProjectModal } from '@/components/CreateProjectModal';
import { CommandPalette } from '@/components/CommandPalette';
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
    <header className="z-20 flex h-14 shrink-0 items-center justify-between gap-4 border-b border-white/[0.07] bg-obsidian px-5">
      <button
        type="button"
        onClick={() => setIsPaletteOpen(true)}
        className="group flex h-9 w-full max-w-sm items-center gap-2.5 rounded-md border border-white/[0.09] bg-obsidian-light px-3 text-left text-xs text-marble-dim transition-colors hover:border-white/20 hover:text-marble"
      >
        <Search className="h-3.5 w-3.5 text-stone group-hover:text-marble-dim" />
        <span className="flex-1 truncate">Search assets, pages and actions…</span>
        <kbd className="rounded border border-white/10 bg-obsidian px-1.5 py-0.5 font-mono text-[10px] text-stone">
          {IS_MAC ? '⌘K' : 'Ctrl K'}
        </kbd>
      </button>

      <div className="flex items-center gap-2.5">
        {/* Project selector */}
        <div className="relative" ref={dropdownRef}>
          <button
            type="button"
            onClick={() => setIsOpen(!isOpen)}
            aria-expanded={isOpen}
            className="flex h-9 items-center gap-2 rounded-md border border-white/[0.09] bg-obsidian-light px-3 text-left text-xs transition-colors hover:border-white/20"
          >
            <Folder className="h-3.5 w-3.5 shrink-0 text-gold" />
            <span className="max-w-[180px] truncate font-medium text-marble">
              {currentProjectName || 'No project'}
            </span>
            <ChevronDown className={cn('h-3.5 w-3.5 text-stone transition-transform', isOpen && 'rotate-180')} />
          </button>

          {isOpen && (
            <div className="panel absolute right-0 z-50 mt-1.5 w-64 overflow-hidden py-1 shadow-xl animate-fade-up">
              <div className="border-b border-white/[0.07] px-3 py-2 text-[11px] font-medium text-stone">
                Switch project
              </div>
              <div className="max-h-64 overflow-y-auto py-1">
                {projects.length === 0 && <p className="px-3 py-3 text-xs text-marble-dim">No projects yet.</p>}
                {projects.map((proj) => (
                  <button
                    key={proj.id}
                    type="button"
                    onClick={() => {
                      selectProject(proj.id);
                      setIsOpen(false);
                    }}
                    className="flex w-full items-center justify-between px-3 py-2 text-left text-xs text-marble transition-colors hover:bg-white/[0.05]"
                  >
                    <div className="min-w-0">
                      <div className="truncate font-medium">{proj.name}</div>
                      <div className="text-[11px] text-stone">
                        {proj.engine} · {proj.stage}
                      </div>
                    </div>
                    {currentProject?.id === proj.id && <Check className="ml-2 h-3.5 w-3.5 shrink-0 text-gold" />}
                  </button>
                ))}
              </div>
              <div className="border-t border-white/[0.07] pt-1">
                <button
                  type="button"
                  onClick={handleCreateNew}
                  className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs font-medium text-gold-light transition-colors hover:bg-white/[0.05]"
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
              'flex h-9 items-center gap-1.5 whitespace-nowrap rounded-md border px-3 text-xs font-medium transition-colors',
              chatOpen
                ? 'border-gold/50 bg-gold/10 text-gold-light'
                : 'border-white/[0.09] bg-obsidian-light text-marble-dim hover:border-white/20 hover:text-marble'
            )}
          >
            <Sparkles className="h-3.5 w-3.5 text-gold" />
            Ask AI
          </button>
        )}

        {/* Activity indicator */}
        <button
          type="button"
          onClick={() => navigate('/generations')}
          title={activeJobs > 0 ? `${activeJobs} generation(s) running` : 'Generations queue'}
          aria-label="Generations queue"
          className="relative grid h-9 w-9 place-items-center rounded-md border border-transparent text-marble-dim transition-colors hover:bg-white/[0.05] hover:text-marble"
        >
          <Bell className="h-4 w-4" />
          {activeJobs > 0 && (
            <span className="absolute right-2 top-2 h-2 w-2 rounded-full bg-gold animate-pulse" />
          )}
        </button>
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
