import { useEffect, useRef, useState, type FormEvent } from "react";
import { RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { ReferencePrompts, ReferenceView } from "@/lib/api";

interface RegenerateViewDialogProps {
  view: ReferenceView;
  image?: string;
  camera?: string;
  previousEdit?: ReferencePrompts;
  onRegenerate: (prompts: ReferencePrompts) => Promise<void>;
  onClose: () => void;
}

const VIEW_PROMPT_LIMIT = 1000;

export function RegenerateViewDialog({ view, image, camera, previousEdit, onRegenerate, onClose }: RegenerateViewDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const prompt = String(form.get("prompt") ?? "").trim();
    const negative_prompt = String(form.get("negative_prompt") ?? "").trim();
    if (!prompt && !negative_prompt) { setError("Enter the appearance change to apply."); return; }
    setSubmitting(true);
    setError(null);
    try {
      await onRegenerate({
        prompt, negative_prompt,
      });
      onClose();
    } catch (error) {
      setError(error instanceof Error ? error.message : String(error));
      setSubmitting(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="regenerate-view-title"
      aria-describedby="regenerate-view-description"
      onCancel={(event) => {
        event.preventDefault();
        if (!submitting) onClose();
      }}
      className="fixed inset-0 m-auto max-h-[calc(100dvh-2rem)] w-[calc(100vw-2rem)] max-w-lg overflow-y-auto rounded-xl border border-white/12 bg-obsidian-light p-0 text-marble shadow-2xl backdrop:bg-black/70"
    >
      <header className="flex items-center gap-3 border-b border-white/[0.08] px-5 py-4">
        {image && (
          <img
            src={image}
            alt={`Current ${view} view`}
            className="size-14 shrink-0 rounded-md border border-white/10 object-cover"
          />
        )}
        <div className="space-y-1">
          <h2 id="regenerate-view-title" className="text-sm font-semibold">Edit {view} view</h2>
          <p id="regenerate-view-description" className="text-xs leading-relaxed text-marble-dim">
            {camera ? `Base camera · ${camera}` : "Describe the change FLUX should apply to this view."}
          </p>
        </div>
      </header>
      <form onSubmit={submit} className="space-y-4 p-5">
        <fieldset disabled={submitting} className="min-w-0 space-y-3">
          <label className="block space-y-1.5">
            <span className="text-xs font-medium text-marble">Positive prompt</span>
            <textarea
              name="prompt"
              defaultValue={previousEdit?.prompt ?? ""}
              rows={3}
              maxLength={VIEW_PROMPT_LIMIT}
              placeholder="e.g. Change the painted surface to deep green"
              className="field block resize-y text-sm"
              autoFocus
            />
          </label>
          <label className="block space-y-1.5">
            <span className="text-xs font-medium text-marble">Negative prompt</span>
            <textarea
              name="negative_prompt"
              defaultValue={previousEdit?.negative_prompt ?? ""}
              rows={2}
              maxLength={VIEW_PROMPT_LIMIT}
              placeholder="Logos, extra accessories, wide-angle distortion"
              className="field block resize-y text-sm"
            />
          </label>
        </fieldset>
        {error && <p role="alert" className="break-words text-xs text-crimson-light">{error}</p>}
        <footer className="flex justify-end gap-2">
          <Button type="button" size="sm" variant="secondary" disabled={submitting} onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" size="sm" disabled={submitting}>
            <RefreshCw className={`size-3.5 ${submitting ? "animate-spin" : ""}`} />
            {submitting ? "Starting…" : "Apply edit"}
          </Button>
        </footer>
      </form>
    </dialog>
  );
}
