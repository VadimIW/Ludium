import { useState } from 'react';
import { createPortal } from 'react-dom';
import { useNavigate } from 'react-router-dom';
import { X, Sparkles } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { useProjectStore } from '@/stores/project';
import { api, type GameEngine, type ProjectStage } from '@/lib/api';

interface CreateProjectModalProps {
  isOpen: boolean;
  onClose: () => void;
  onCreated?: () => void;
}

const GENRE_SUGGESTIONS = [
  'Action RPG',
  'Grand Strategy',
  'Survival Roguelike',
  'Tactical Turn-Based',
  'First-Person Shooter',
  'Immersive Sim',
  'City Builder',
  'Grimdark Fantasy',
];

const ENGINES: { id: GameEngine; name: string; tag: string; desc: string }[] = [
  { id: 'Godot', name: 'Godot 4.x', tag: 'Recommended', desc: 'Lightweight, rapid iteration, GLTF/GLB native' },
  { id: 'Unreal', name: 'Unreal Engine 5', tag: 'AAA Fidelity', desc: 'Nanite, Lumen, high-poly geometry' },
  { id: 'Unity', name: 'Unity', tag: 'Versatile', desc: 'Universal Render Pipeline, mobile & desktop' },
  { id: 'Custom', name: 'Custom Engine', tag: 'Flexible', desc: 'Direct raw GLTF/OBJ assets folder export' },
];

export function CreateProjectModal({ isOpen, onClose, onCreated }: CreateProjectModalProps) {
  const navigate = useNavigate();
  const { createProject, selectProject } = useProjectStore();

  const [name, setName] = useState('');
  const [pitch, setPitch] = useState('');
  const [engine, setEngine] = useState<GameEngine>('Godot');
  const [genre, setGenre] = useState('Action RPG');
  const [stage, setStage] = useState<ProjectStage>('Prototype');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!isOpen) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) {
      setError('Please provide a project name.');
      return;
    }

    setIsSubmitting(true);
    setError(null);

    try {
      const fullDescription = pitch.trim()
        ? `[Genre: ${genre}] ${pitch.trim()}`
        : `A ${genre} project targeting ${engine}.`;

      const project = await createProject(name.trim(), fullDescription, engine, stage);

      try {
        const defaultDoc = await api.gdd.createDefault(project.id, name.trim());
        if (defaultDoc) {
          defaultDoc.genre = genre;
          defaultDoc.tagline = pitch.trim().slice(0, 80) || `A ${genre} experience`;
          await api.gdd.save(defaultDoc);
        }
      } catch (gddErr) {
        console.warn('Auto GDD setup note:', gddErr);
      }

      await selectProject(project.id);
      onCreated?.();
      onClose();

      navigate('/ai-assistant');
    } catch (err: any) {
      console.error('Failed to create project:', err);
      setError(err?.message || 'Failed to create project. Please try again.');
    } finally {
      setIsSubmitting(false);
    }
  };

  return createPortal(
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div className="panel relative flex max-h-[90vh] w-full max-w-2xl flex-col overflow-hidden shadow-2xl animate-fade-up">
        <div className="flex items-center justify-between border-b border-white/[0.08] px-6 py-4">
          <div>
            <h2 className="text-base font-semibold text-marble">New project</h2>
            <p className="text-xs text-marble-dim">Configure engine, genre and core pitch to start your Living GDD</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="rounded-md p-1.5 text-marble-dim transition-colors hover:bg-white/[0.06] hover:text-marble"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-5 overflow-y-auto p-6">
          {error && (
            <div className="rounded-md border border-crimson-light/30 bg-crimson/15 p-3 font-mono text-xs text-crimson-light">
              {error}
            </div>
          )}

          <div className="space-y-1.5">
            <label className="text-xs font-medium text-marble-dim">Project name</label>
            <input
              type="text"
              required
              placeholder="e.g. Chronicles of Aethelgard"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="field"
            />
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-medium text-marble-dim">Idea pitch & core fantasy</label>
            <textarea
              rows={3}
              placeholder="e.g. A tactical squad RPG set in a crumbling dark fantasy empire where weather affects spell physics..."
              value={pitch}
              onChange={(e) => setPitch(e.target.value)}
              className="field resize-none"
            />
          </div>

          <div className="space-y-2">
            <label className="text-xs font-medium text-marble-dim">Genre</label>
            <div className="flex flex-wrap gap-1.5">
              {GENRE_SUGGESTIONS.map((g) => (
                <button
                  type="button"
                  key={g}
                  onClick={() => setGenre(g)}
                  className={`rounded-md border px-2.5 py-1 text-xs transition-colors ${
                    genre === g
                      ? 'border-gold/50 bg-gold/15 font-medium text-gold-light'
                      : 'border-white/10 bg-obsidian text-marble-dim hover:border-white/20 hover:text-marble'
                  }`}
                >
                  {g}
                </button>
              ))}
            </div>
            <input
              type="text"
              value={genre}
              onChange={(e) => setGenre(e.target.value)}
              placeholder="Or enter custom genre..."
              className="field h-8 text-xs"
            />
          </div>

          <div className="space-y-2">
            <label className="text-xs font-medium text-marble-dim">Target game engine</label>
            <div className="grid grid-cols-2 gap-2.5">
              {ENGINES.map((eng) => (
                <button
                  type="button"
                  key={eng.id}
                  onClick={() => setEngine(eng.id)}
                  className={`rounded-md border p-3 text-left transition-colors ${
                    engine === eng.id
                      ? 'border-gold/60 bg-gold/10'
                      : 'border-white/10 bg-obsidian hover:border-white/20'
                  }`}
                >
                  <div className="mb-1 flex items-center justify-between gap-2">
                    <span className="text-sm font-medium text-marble">{eng.name}</span>
                    <span className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                      engine === eng.id ? 'bg-gold/20 text-gold-light' : 'bg-white/[0.06] text-stone'
                    }`}>
                      {eng.tag}
                    </span>
                  </div>
                  <p className="text-[11px] leading-snug text-marble-dim">{eng.desc}</p>
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-medium text-marble-dim">Development stage</label>
            <div className="grid grid-cols-4 gap-2">
              {(['Prototype', 'MVP', 'VerticalSlice', 'Production'] as ProjectStage[]).map((st) => (
                <button
                  type="button"
                  key={st}
                  onClick={() => setStage(st)}
                  className={`rounded-md border py-1.5 text-xs transition-colors ${
                    stage === st
                      ? 'border-gold/60 bg-gold/10 font-medium text-gold-light'
                      : 'border-white/10 bg-obsidian text-marble-dim hover:border-white/20 hover:text-marble'
                  }`}
                >
                  {st}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center justify-end gap-2.5 border-t border-white/[0.08] pt-4">
            <Button type="button" variant="secondary" onClick={onClose} disabled={isSubmitting}>
              Cancel
            </Button>
            <Button type="submit" variant="primary" disabled={isSubmitting || !name.trim()}>
              <Sparkles className="h-3.5 w-3.5" />
              {isSubmitting ? 'Creating…' : 'Create project'}
            </Button>
          </div>
        </form>
      </div>
    </div>,
    document.body
  );
}
