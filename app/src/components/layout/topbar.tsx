import { useState, useRef, useEffect } from 'react';
import { Bell, ChevronDown, Check, Plus, FolderGit2, Sparkles } from 'lucide-react';
import { useLocation } from 'react-router-dom';
import { useChatDrawer } from '@/stores/chatDrawer';
import { Input } from '@/components/ui/input';
import { useProjectStore } from '@/stores/project';
import { CreateProjectModal } from '@/components/CreateProjectModal';

export function Topbar() {
  const { projects, currentProject, currentProjectName, selectProject } = useProjectStore();
  const [isOpen, setIsOpen] = useState(false);
  const [isCreateModalOpen, setIsCreateModalOpen] = useState(false);
  const { open: chatOpen, toggle: toggleChat } = useChatDrawer();
  const onAssistantPage = useLocation().pathname === '/ai-assistant';
  const dropdownRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    function handleClickOutside(event: MouseEvent) {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target as Node)) {
        setIsOpen(false);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const handleCreateNew = () => {
    setIsOpen(false);
    setIsCreateModalOpen(true);
  };

  return (
    <header className="h-16 border-b border-bronze/20 bg-obsidian flex items-center justify-between px-6 shrink-0 z-20">
      <div className="flex items-center gap-4 w-96">
        <Input isSearch placeholder="Search workspace..." />
      </div>

      <div className="flex items-center gap-6">
        {/* Project Selector Dropdown */}
        <div className="relative" ref={dropdownRef}>
          <button
            onClick={() => setIsOpen(!isOpen)}
            className="flex items-center gap-2 text-sm font-medium text-marble border border-bronze/30 rounded-sm px-3 py-1.5 bg-obsidian-light hover:border-gold/50 transition-colors"
          >
            <FolderGit2 className="h-4 w-4 text-gold" />
            <span className="max-w-[180px] truncate">{currentProjectName}</span>
            <ChevronDown className={`h-3.5 w-3.5 text-marble-dim transition-transform ${isOpen ? 'rotate-180' : ''}`} />
          </button>

          {isOpen && (
            <div className="absolute right-0 mt-2 w-64 bg-obsidian-lighter border border-bronze/30 rounded-md shadow-2xl py-1 z-50">
              <div className="px-3 py-1.5 text-[10px] font-semibold text-marble-dim uppercase tracking-wider border-b border-bronze/10">
                Switch Project
              </div>
              <div className="max-h-56 overflow-y-auto py-1">
                {projects.map((proj) => (
                  <button
                    key={proj.id}
                    onClick={() => {
                      selectProject(proj.id);
                      setIsOpen(false);
                    }}
                    className="w-full text-left px-3 py-2 text-xs flex items-center justify-between hover:bg-obsidian-light text-marble transition-colors"
                  >
                    <div className="truncate">
                      <div className="font-medium truncate">{proj.name}</div>
                      <div className="text-[10px] text-marble-dim">{proj.engine} • {proj.stage}</div>
                    </div>
                    {currentProject?.id === proj.id && (
                      <Check className="h-3.5 w-3.5 text-gold shrink-0 ml-2" />
                    )}
                  </button>
                ))}
              </div>
              <div className="border-t border-bronze/10 pt-1">
                <button
                  onClick={handleCreateNew}
                  className="w-full text-left px-3 py-2 text-xs flex items-center gap-2 text-gold hover:bg-obsidian-light transition-colors font-medium"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Create New Project...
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
            className={`flex items-center gap-1.5 text-sm px-3 py-1.5 rounded-sm border transition-colors ${
              chatOpen
                ? 'border-gold text-gold bg-gold/10'
                : 'border-bronze/30 text-marble hover:border-gold/50'
            }`}
          >
            <Sparkles className="w-4 h-4" />
            Ask AI
          </button>
        )}
        <button className="text-marble-dim hover:text-gold transition-colors relative">
          <Bell className="w-5 h-5" />
          <span className="absolute top-0 right-0 w-2 h-2 bg-crimson rounded-full border border-obsidian" />
        </button>

        <div className="w-8 h-8 rounded-full bg-bronze/20 border border-bronze/50 flex items-center justify-center cursor-pointer overflow-hidden">
          <img src={`https://api.dicebear.com/7.x/avataaars/svg?seed=Ludium`} alt="User avatar" className="w-full h-full object-cover" />
        </div>
      </div>

      <CreateProjectModal
        isOpen={isCreateModalOpen}
        onClose={() => setIsCreateModalOpen(false)}
      />
    </header>
  );
}
