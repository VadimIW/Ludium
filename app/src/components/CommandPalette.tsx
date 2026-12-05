import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { useNavigate } from 'react-router-dom';
import {
  Box,
  CornerDownLeft,
  FolderGit2,
  Home,
  Palette,
  Plus,
  ScrollText,
  Search,
  Settings,
  Sparkles,
  WandSparkles,
} from 'lucide-react';
import { cn } from '@/lib/utils';
import { useAssetStore } from '@/stores/asset';
import { useProjectStore } from '@/stores/project';

interface Command {
  id: string;
  group: 'Pages' | 'Actions' | 'Projects' | 'Assets';
  label: string;
  hint?: string;
  icon: ReactNode;
  run: () => void;
}

/** Ctrl/Cmd+K launcher: jump to pages, run actions, switch projects, open assets. */
export function CommandPalette({
  open,
  onClose,
  onNewProject,
}: {
  open: boolean;
  onClose: () => void;
  onNewProject: () => void;
}) {
  const navigate = useNavigate();
  const assets = useAssetStore((s) => s.assets);
  const projects = useProjectStore((s) => s.projects);
  const currentProject = useProjectStore((s) => s.currentProject);
  const selectProject = useProjectStore((s) => s.selectProject);
  const [query, setQuery] = useState('');
  const [active, setActive] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setActive(0);
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  }, [open]);

  const commands = useMemo<Command[]>(() => {
    const go = (path: string) => () => navigate(path);
    const icon = (C: typeof Home) => <C className="h-4 w-4" />;
    return [
      { id: 'p-home', group: 'Pages', label: 'Home', hint: 'Project overview', icon: icon(Home), run: go('/') },
      { id: 'p-ai', group: 'Pages', label: 'AI Assistant', hint: 'Design interview & critique', icon: icon(Sparkles), run: go('/ai-assistant') },
      { id: 'p-assets', group: 'Pages', label: 'Asset Studio', hint: 'Registry, doctor, versions', icon: icon(Box), run: go('/assets') },
      { id: 'p-gdd', group: 'Pages', label: 'Game Design', hint: 'Living GDD', icon: icon(ScrollText), run: go('/game-design') },
      { id: 'p-art', group: 'Pages', label: 'Art Direction', hint: 'Style guide', icon: icon(Palette), run: go('/art-direction') },
      { id: 'p-gen', group: 'Pages', label: 'Generations', hint: 'TRELLIS image-to-3D', icon: icon(WandSparkles), run: go('/generations') },
      { id: 'p-settings', group: 'Pages', label: 'Settings', hint: 'Project, LLM, workers', icon: icon(Settings), run: go('/settings') },
      { id: 'a-new', group: 'Actions', label: 'New project…', icon: icon(Plus), run: onNewProject },
      { id: 'a-gen', group: 'Actions', label: 'Generate a 3D asset from an image', icon: icon(WandSparkles), run: go('/generations') },
      { id: 'a-ask', group: 'Actions', label: 'Ask the design assistant', icon: icon(Sparkles), run: go('/ai-assistant') },
      ...projects
        .filter((p) => p.id !== currentProject?.id)
        .map<Command>((p) => ({
          id: `pr-${p.id}`,
          group: 'Projects',
          label: `Switch to ${p.name}`,
          hint: `${p.engine} · ${p.stage}`,
          icon: icon(FolderGit2),
          run: () => void selectProject(p.id),
        })),
      ...assets.map<Command>((a) => ({
        id: `as-${a.id}`,
        group: 'Assets',
        label: a.name,
        hint: `${a.category} · ${a.status}`,
        icon: icon(Box),
        run: () => {
          useAssetStore.getState().setSelectedAsset(a);
          navigate('/assets');
        },
      })),
    ];
  }, [navigate, onNewProject, projects, currentProject?.id, selectProject, assets]);

  const results = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands.filter((c) => c.group !== 'Assets').concat(commands.filter((c) => c.group === 'Assets').slice(0, 6));
    return commands.filter((c) => `${c.label} ${c.hint ?? ''}`.toLowerCase().includes(q)).slice(0, 40);
  }, [commands, query]);

  useEffect(() => setActive(0), [query]);
  useEffect(() => {
    listRef.current?.querySelector(`[data-index="${active}"]`)?.scrollIntoView({ block: 'nearest' });
  }, [active]);

  if (!open) return null;

  const runAt = (i: number) => {
    const cmd = results[i];
    if (!cmd) return;
    onClose();
    cmd.run();
  };

  let lastGroup = '';
  // Portal: a filtered/transformed ancestor would otherwise become the containing block
  return createPortal(
    <div
      className="fixed inset-0 z-[60] flex items-start justify-center bg-black/70 px-4 pt-[12vh] backdrop-blur-sm"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div
        role="dialog"
        aria-label="Command palette"
        className="panel corners w-full max-w-xl overflow-hidden animate-fade-up"
        onKeyDown={(e) => {
          if (e.key === 'Escape') onClose();
          else if (e.key === 'ArrowDown') {
            e.preventDefault();
            setActive((i) => Math.min(i + 1, results.length - 1));
          } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            setActive((i) => Math.max(i - 1, 0));
          } else if (e.key === 'Enter') {
            e.preventDefault();
            runAt(active);
          }
        }}
      >
        <div className="flex items-center gap-3 border-b border-gold/15 px-4">
          <Search className="h-4 w-4 text-gold" />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search pages, actions, projects and assets…"
            className="h-14 flex-1 bg-transparent text-[15px] text-marble placeholder:text-marble-dim/60 focus:outline-none"
          />
          <kbd className="rounded border border-bronze/40 px-1.5 py-0.5 font-mono text-[10px] text-marble-dim">Esc</kbd>
        </div>
        <div ref={listRef} className="max-h-[50vh] overflow-y-auto p-2">
          {results.length === 0 && (
            <p className="px-3 py-8 text-center text-sm text-marble-dim">Nothing matches “{query}”.</p>
          )}
          {results.map((cmd, i) => {
            const header = cmd.group !== lastGroup ? cmd.group : null;
            lastGroup = cmd.group;
            return (
              <div key={cmd.id}>
                {header && <p className="engraved px-3 pb-1 pt-3 text-[9px] text-stone">{header}</p>}
                <button
                  type="button"
                  data-index={i}
                  onMouseMove={() => setActive(i)}
                  onClick={() => runAt(i)}
                  className={cn(
                    'flex w-full items-center gap-3 rounded-sm px-3 py-2 text-left text-sm transition-colors',
                    i === active ? 'bg-gradient-to-r from-crimson/60 to-burgundy/30 text-marble' : 'text-marble/85'
                  )}
                >
                  <span className={i === active ? 'text-gold-light' : 'text-gold/70'}>{cmd.icon}</span>
                  <span className="flex-1 truncate">{cmd.label}</span>
                  {cmd.hint && <span className="truncate text-xs text-marble-dim">{cmd.hint}</span>}
                  {i === active && <CornerDownLeft className="h-3.5 w-3.5 text-gold/80" />}
                </button>
              </div>
            );
          })}
        </div>
      </div>
    </div>,
    document.body
  );
}
