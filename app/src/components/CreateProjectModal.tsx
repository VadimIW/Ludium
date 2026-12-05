import { useState } from 'react';
import { createPortal } from 'react-dom';
import { useNavigate } from 'react-router-dom';
import { X, Sparkles, FolderGit2, Gamepad2, Layers, Cpu } from 'lucide-react';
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

      // Auto-populate default GDD with selected genre & pitch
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

      // Automatically transition to the AI Game Design interview
      navigate('/ai-assistant');
    } catch (err: any) {
      console.error('Failed to create project:', err);
      setError(err?.message || 'Failed to create project. Please try again.');
    } finally {
      setIsSubmitting(false);
    }
  };

  return createPortal(
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm animate-in fade-in duration-200">
      <div className="panel corners relative flex max-h-[90vh] w-full max-w-2xl flex-col overflow-hidden animate-fade-up">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-gold/15 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded bg-gold/10 border border-gold/30 text-gold">
              <Sparkles className="w-5 h-5" />
            </div>
            <div>
              <h2 className="engraved text-sm text-marble">Found a new project</h2>
              <p className="text-xs text-marble-dim">Configure engine, genre & pitch to initiate AI game design interview</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="text-marble-dim hover:text-marble transition-colors p-1 rounded"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Form Body */}
        <form onSubmit={handleSubmit} className="p-6 overflow-y-auto space-y-5">
          {error && (
            <div className="p-3 bg-crimson/15 border border-crimson/40 rounded text-crimson text-xs font-mono">
              {error}
            </div>
          )}

          {/* Project Name */}
          <div className="space-y-1.5">
            <label className="text-xs font-semibold uppercase tracking-wider text-marble-dim flex items-center gap-1.5">
              <FolderGit2 className="w-3.5 h-3.5 text-gold" /> Project Name
            </label>
            <input
              type="text"
              required
              placeholder="e.g. Chronicles of Aethelgard"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full px-3 py-2 bg-charcoal border border-bronze/30 rounded text-sm text-marble focus:outline-none focus:border-gold transition-colors"
            />
          </div>

          {/* Idea Pitch */}
          <div className="space-y-1.5">
            <label className="text-xs font-semibold uppercase tracking-wider text-marble-dim flex items-center gap-1.5">
              <Gamepad2 className="w-3.5 h-3.5 text-gold" /> Idea Pitch & Core Fantasy
            </label>
            <textarea
              rows={3}
              placeholder="e.g. A tactical squad RPG set in a crumbling dark fantasy empire where weather affects spell physics..."
              value={pitch}
              onChange={(e) => setPitch(e.target.value)}
              className="w-full px-3 py-2 bg-charcoal border border-bronze/30 rounded text-sm text-marble focus:outline-none focus:border-gold transition-colors resize-none"
            />
          </div>

          {/* Genre Selection */}
          <div className="space-y-2">
            <label className="text-xs font-semibold uppercase tracking-wider text-marble-dim flex items-center justify-between">
              <span>Genre</span>
              <span className="text-[10px] text-gold font-normal">Select or type</span>
            </label>
            <div className="flex flex-wrap gap-1.5 mb-2">
              {GENRE_SUGGESTIONS.map((g) => (
                <button
                  type="button"
                  key={g}
                  onClick={() => setGenre(g)}
                  className={`text-xs px-2.5 py-1 rounded transition-colors ${
                    genre === g
                      ? 'bg-gold text-charcoal font-semibold shadow-sm'
                      : 'bg-charcoal border border-bronze/30 text-marble-dim hover:text-marble hover:border-bronze'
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
              className="w-full px-3 py-1.5 bg-charcoal border border-bronze/30 rounded text-xs text-marble focus:outline-none focus:border-gold transition-colors"
            />
          </div>

          {/* Engine Selector */}
          <div className="space-y-2">
            <label className="text-xs font-semibold uppercase tracking-wider text-marble-dim flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5 text-gold" /> Target Game Engine
            </label>
            <div className="grid grid-cols-2 gap-2.5">
              {ENGINES.map((eng) => (
                <button
                  type="button"
                  key={eng.id}
                  onClick={() => setEngine(eng.id)}
                  className={`p-3 rounded border text-left transition-all ${
                    engine === eng.id
                      ? 'border-gold bg-gold/10 ring-1 ring-gold/40'
                      : 'border-bronze/30 bg-charcoal hover:border-bronze hover:bg-charcoal/80'
                  }`}
                >
                  <div className="flex items-center justify-between mb-1">
                    <span className="font-semibold text-sm text-marble">{eng.name}</span>
                    <span className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${
                      engine === eng.id ? 'bg-gold/20 text-gold' : 'bg-charcoal text-marble-dim'
                    }`}>
                      {eng.tag}
                    </span>
                  </div>
                  <p className="text-[11px] text-marble-dim leading-snug">{eng.desc}</p>
                </button>
              ))}
            </div>
          </div>

          {/* Stage Selector */}
          <div className="space-y-1.5">
            <label className="text-xs font-semibold uppercase tracking-wider text-marble-dim flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-gold" /> Development Stage
            </label>
            <div className="grid grid-cols-4 gap-2">
              {(['Prototype', 'MVP', 'VerticalSlice', 'Production'] as ProjectStage[]).map((st) => (
                <button
                  type="button"
                  key={st}
                  onClick={() => setStage(st)}
                  className={`py-1.5 text-xs rounded border transition-colors ${
                    stage === st
                      ? 'border-gold bg-gold/15 text-gold font-semibold'
                      : 'border-bronze/30 bg-charcoal text-marble-dim hover:text-marble'
                  }`}
                >
                  {st}
                </button>
              ))}
            </div>
          </div>

          {/* Footer Actions */}
          <div className="pt-3 border-t border-bronze/20 flex items-center justify-between">
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={onClose}
              disabled={isSubmitting}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              variant="primary"
              size="md"
              disabled={isSubmitting || !name.trim()}
              className="gap-2 px-5"
            >
              <Sparkles className="w-4 h-4" />
              {isSubmitting ? 'Creating Project...' : 'Launch AI Design Interview'}
            </Button>
          </div>
        </form>
      </div>
    </div>,
    document.body
  );
}
