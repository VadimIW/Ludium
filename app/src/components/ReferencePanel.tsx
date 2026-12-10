import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Box, Check, ImagePlus, RefreshCw, Sparkles, Trash2, Upload, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { RegenerateViewDialog } from "@/components/RegenerateViewDialog";
import {
  api,
  REFERENCE_VIEWS,
  TERMINAL_JOB_STATUSES,
  type Asset,
  type AssetReference,
  type Job,
  type ReferenceDecision,
  type ReferencePrompts,
  type ReferenceView,
} from "@/lib/api";

const CANDIDATE_COUNT = 1;

interface ReferencePanelProps {
  asset: Asset;
  jobs: Job[];
  onChanged: () => void;
  onApprovedCountChange: (count: number) => void;
}

export function ReferencePanel({ asset, jobs, onChanged, onApprovedCountChange }: ReferencePanelProps) {
  const [references, setReferences] = useState<AssetReference[]>([]);
  const [images, setImages] = useState<Record<string, { path: string; data: string }>>({});
  const [busyId, setBusyId] = useState<string | null>(null);
  const [isStarting, setIsStarting] = useState(false);
  const [regenerating, setRegenerating] = useState<{ referenceId: string; jobId?: string } | null>(null);
  const [viewEditor, setViewEditor] = useState<{ referenceId: string; view: ReferenceView } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showRejected, setShowRejected] = useState(false);
  const [showPrompt, setShowPrompt] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [negativePrompt, setNegativePrompt] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);

  const referenceJob = useMemo(
    () => jobs.find((j) => j.asset_id === asset.id && j.job_type === "GenerateReference"),
    [jobs, asset.id]
  );
  const isGenerating = !!referenceJob && !TERMINAL_JOB_STATUSES.includes(referenceJob.status);
  const generationBusy = isStarting || isGenerating || regenerating !== null;

  const load = useCallback(async () => {
    try {
      setReferences(await api.references.list(asset.id));
    } catch (e: any) {
      setError(e.message || String(e));
    }
  }, [asset.id]);

  useEffect(() => {
    setReferences([]);
    setImages({});
    setError(null);
    setShowPrompt(false);
    load();
  }, [asset.id, load]);

  const finishedJobId = referenceJob && !isGenerating ? referenceJob.id : null;
  useEffect(() => {
    if (!finishedJobId) return;
    load();
    if (referenceJob?.status === "Failed") {
      setError(`Reference generation failed: ${referenceJob.error || "unknown error"}`);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [finishedJobId]);

  useEffect(() => {
    if (regenerating?.jobId && jobs.some((job) =>
      job.id === regenerating.jobId && TERMINAL_JOB_STATUSES.includes(job.status)
    )) {
      setRegenerating(null);
    }
  }, [jobs, regenerating]);

  useEffect(() => {
    let cancelled = false;
    for (const ref of references) {
      if (images[ref.id]?.path === ref.file_path) continue;
      api.references
        .getImageData(ref.id)
        .then((data) => {
          if (!cancelled && data) {
            setImages((prev) => ({ ...prev, [ref.id]: { path: ref.file_path, data } }));
          }
        })
        .catch(() => {});
    }
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [references]);

  const viewSets = useMemo(() => {
    const sets = new Map<string, AssetReference[]>();
    for (const reference of references) {
      if (!reference.view || !reference.job_id) continue;
      const entries = sets.get(reference.job_id) ?? [];
      entries.push(reference);
      sets.set(reference.job_id, entries);
    }
    return [...sets.entries()].reverse();
  }, [references]);
  const approvedFront = references.find((r) => r.status === "Approved" && r.view === "front");
  const approvedReference = approvedFront ?? references.find((r) => r.status === "Approved" && !r.view);
  const approvedCount = approvedReference ? 1 : 0;
  useEffect(() => onApprovedCountChange(approvedCount), [approvedCount, onApprovedCountChange]);

  const visible = references.filter((r) => !r.view && (showRejected || r.status !== "Rejected"));
  const rejectedCount = references.filter((r) => !r.view && r.status === "Rejected").length;

  const openPromptEditor = async () => {
    if (!showPrompt && !prompt) {
      try {
        const compiled = await api.references.getPrompts(asset.id);
        setPrompt(compiled.prompt);
        setNegativePrompt(compiled.negative_prompt);
      } catch (e: any) {
        setError(e.message || String(e));
      }
    }
    setShowPrompt((v) => !v);
  };

  const handleGenerate = async () => {
    setIsStarting(true);
    setError(null);
    try {
      await api.references.generate({
        assetId: asset.id,
        count: CANDIDATE_COUNT,
        ...(showPrompt && prompt.trim() ? { prompt, negativePrompt } : {}),
      });
      onChanged();
      await load();
    } catch (e: any) {
      setError(e.message || String(e));
    } finally {
      setIsStarting(false);
    }
  };

  const review = async (ref: AssetReference, decision: ReferenceDecision) => {
    setBusyId(ref.id);
    setError(null);
    try {
      await api.references.review(ref.id, decision);
      await load();
      onChanged();
    } catch (e: any) {
      setError(e.message || String(e));
    } finally {
      setBusyId(null);
    }
  };

  const generateViews = async (source: AssetReference) => {
    setIsStarting(true);
    setError(null);
    try {
      await api.references.generateViews(asset.id, source.id);
      onChanged();
      await load();
    } catch (error) {
      setError(error instanceof Error ? error.message : String(error));
    } finally {
      setIsStarting(false);
    }
  };

  const selectViews = async (jobId: string) => {
    setBusyId(jobId);
    setError(null);
    try {
      await api.references.approveViews(asset.id, jobId);
      await load();
      onChanged();
    } catch (error) {
      setError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusyId(null);
    }
  };

  const regenerateView = async (referenceId: string, prompts: ReferencePrompts) => {
    setRegenerating({ referenceId });
    setError(null);
    try {
      const job = prompts.prompt || prompts.negative_prompt
        ? await api.references.editView(asset.id, referenceId, prompts)
        : await api.references.regenerateView(asset.id, referenceId);
      setRegenerating({ referenceId, jobId: job.id });
      onChanged();
    } catch (error) {
      setRegenerating(null);
      throw error;
    }
  };

  const upload = async (files: FileList | null) => {
    const list = Array.from(files ?? []).filter((f) => f.type.startsWith("image/"));
    if (list.length === 0) return;
    setError(null);
    try {
      const data = await Promise.all(
        list.map(
          (file) =>
            new Promise<string>((resolve, reject) => {
              const reader = new FileReader();
              reader.onload = () => resolve(reader.result as string);
              reader.onerror = () => reject(reader.error);
              reader.readAsDataURL(file);
            })
        )
      );
      await api.references.upload({
        assetId: asset.id,
        imagesBase64: data,
        filenames: list.map((f) => f.name),
      });
      await load();
      onChanged();
    } catch (e: any) {
      setError(e.message || String(e));
    }
  };

  return (
    <div className="space-y-3 rounded-md border border-white/[0.07] bg-obsidian p-3.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-marble">Reference images</span>
        <button
          type="button"
          onClick={openPromptEditor}
          className="text-xs text-gold-light hover:underline"
        >
          {showPrompt ? "Hide prompt" : "Edit prompt"}
        </button>
      </div>

      {showPrompt && (
        <div className="space-y-2">
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            rows={4}
            aria-label="Reference prompt"
            className="field text-xs"
          />
          <textarea
            value={negativePrompt}
            onChange={(e) => setNegativePrompt(e.target.value)}
            rows={2}
            aria-label="Negative prompt"
            placeholder="Negative prompt"
            className="field text-xs text-marble-dim"
          />
        </div>
      )}

      <Button
        variant="secondary"
        size="sm"
        onClick={handleGenerate}
        disabled={generationBusy}
        className="w-full"
      >
        {(isGenerating || isStarting) && !regenerating ? (
          <RefreshCw className="h-3.5 w-3.5 animate-spin" />
        ) : (
          <Sparkles className="h-3.5 w-3.5 text-gold" />
        )}
        {isGenerating && !regenerating
          ? "Generating references…"
          : "Generate concept"}
      </Button>

      {isGenerating && referenceJob && (
        <div className="space-y-1.5">
          <div className="flex justify-between font-mono text-[11px]">
            <span className="text-gold-light">
              {referenceJob.status === "GeneratingGeometry" ? "Building camera guides…" : referenceJob.status}
            </span>
            <span className="text-marble-dim">{Math.round(referenceJob.progress * 100)}%</span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-obsidian-lighter">
            <div
              className="h-full bg-gold transition-all"
              style={{ width: `${Math.round(referenceJob.progress * 100)}%` }}
            />
          </div>
          <button
            type="button"
            onClick={() => api.jobs.cancel(referenceJob.id).then(onChanged).catch((e) => setError(String(e)))}
            className="text-[11px] text-crimson-light hover:underline"
          >
            Cancel
          </button>
        </div>
      )}

      {visible.length > 0 ? (
        <div className="grid grid-cols-2 gap-2">
          {visible.map((ref) => {
            const approved = ref.status === "Approved";
            const rejected = ref.status === "Rejected";
            return (
              <figure
                key={ref.id}
                className={`relative overflow-hidden rounded-md border bg-obsidian-light ${
                  approved ? "border-gold/70 ring-1 ring-gold/30" : "border-white/[0.08]"
                } ${rejected ? "opacity-50" : ""}`}
              >
                {images[ref.id] ? (
                  <img
                    src={images[ref.id].data}
                    alt={ref.source === "Uploaded" ? "Uploaded reference" : `Candidate, seed ${ref.seed ?? "?"}`}
                    className="aspect-square w-full object-contain"
                  />
                ) : (
                  <div className="flex aspect-square w-full items-center justify-center text-[10px] text-stone">
                    Loading…
                  </div>
                )}
                <figcaption className="flex items-center justify-between gap-1 px-1.5 py-1 text-[10px]">
                  <span
                    className={`truncate ${approved ? "font-medium text-gold-light" : "text-marble-dim"}`}
                    title={ref.seed != null ? `Seed ${ref.seed}` : undefined}
                  >
                    {approved ? "Approved" : rejected ? "Rejected" : ref.source === "Uploaded" ? "Upload" : `#${ref.seed ?? "?"}`}
                  </span>
                  <span className="flex items-center gap-0.5">
                    {!rejected && (
                      <button
                        type="button"
                        title="Generate six orthographic views from this image"
                        aria-label="Generate six views from this image"
                        disabled={generationBusy}
                        onClick={() => generateViews(ref)}
                        className="inline-flex items-center gap-1 rounded px-1.5 py-1 text-gold-light hover:bg-gold/15 disabled:opacity-40"
                      >
                        <Box className="h-3.5 w-3.5" />
                        6 views
                      </button>
                    )}
                    {!approved && (
                      <button
                        type="button"
                        title="Approve for 3D generation"
                        aria-label="Approve"
                        disabled={busyId === ref.id}
                        onClick={() => review(ref, "approve")}
                        className="rounded p-1 text-laurel hover:bg-laurel/15 disabled:opacity-40"
                      >
                        <Check className="h-3.5 w-3.5" />
                      </button>
                    )}
                    {!rejected && (
                      <button
                        type="button"
                        title="Reject"
                        aria-label="Reject"
                        disabled={busyId === ref.id}
                        onClick={() => review(ref, "reject")}
                        className="rounded p-1 text-marble-dim hover:bg-white/[0.06] disabled:opacity-40"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    )}
                    <button
                      type="button"
                      title="Delete image"
                      aria-label="Delete"
                      disabled={busyId === ref.id}
                      onClick={() => review(ref, "delete")}
                      className="rounded p-1 text-crimson-light hover:bg-crimson/15 disabled:opacity-40"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </span>
                </figcaption>
              </figure>
            );
          })}
        </div>
      ) : (
        !isGenerating && (
          <p className="text-xs leading-relaxed text-marble-dim">
            No references yet. Generate candidates from the spec or upload your own image.
          </p>
        )
      )}

      {viewSets.map(([jobId, views]) => {
        const complete = REFERENCE_VIEWS.every((view) => views.some((r) => r.view === view && r.status !== "Rejected"));
        const approved = complete && views.every((r) => r.status === "Approved");
        const orthographic = views.every((r) => r.prompt.includes("\nOrthographic cameras follow one geometry guide."));
        const setName = orthographic ? "Orthographic views" : "Six-view set";
        return (
          <section key={jobId} className="space-y-2 border-t border-white/[0.08] pt-3" aria-label={setName}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-marble">
                {approved ? "Front view selected for 3D" : setName}
              </span>
              {!approved && (
                <Button type="button" size="sm" variant="secondary" disabled={!complete || busyId !== null || generationBusy}
                  onClick={() => selectViews(jobId)}>
                  <Check className="h-3.5 w-3.5" />
                  Use front for 3D
                </Button>
              )}
            </div>
            <div className="grid grid-cols-3 gap-2">
              {REFERENCE_VIEWS.map((view) => {
                const ref = views.find((r) => r.view === view);
                const src = ref ? images[ref.id]?.data : undefined;
                const isRegenerating = ref && ref.id === regenerating?.referenceId;
                return (
                  <figure key={view} className="min-w-0 overflow-hidden rounded border border-white/10 bg-obsidian-light">
                    {src ? <img src={src} alt={view + " view"} className="aspect-square w-full object-contain" />
                      : <div className="aspect-square" />}
                    <figcaption className="flex items-center justify-between gap-1 py-0.5 pl-2 pr-1 text-[10px] text-marble-dim">
                      <span className="capitalize">{view}</span>
                      {ref && (
                        <button
                          type="button"
                          aria-label={isRegenerating ? `Regenerating ${view} view` : `Regenerate ${view} view`}
                          title={isRegenerating ? `Regenerating ${view} view` : `Regenerate ${view} view`}
                          disabled={generationBusy || busyId !== null}
                          onClick={() => setViewEditor({ referenceId: ref.id, view })}
                          className="rounded p-1.5 text-gold-light hover:bg-gold/15 disabled:opacity-40"
                        >
                          <RefreshCw className={`h-3.5 w-3.5 ${isRegenerating ? "animate-spin" : ""}`} />
                        </button>
                      )}
                    </figcaption>
                  </figure>
                );
              })}
            </div>
          </section>
        );
      })}

      {rejectedCount > 0 && (
        <button
          type="button"
          onClick={() => setShowRejected((v) => !v)}
          className="text-[11px] text-stone hover:text-marble"
        >
          {showRejected ? "Hide rejected" : `Show rejected (${rejectedCount})`}
        </button>
      )}

      <label
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          upload(e.dataTransfer.files);
        }}
        className="flex cursor-pointer items-center justify-center gap-2 rounded-md border border-dashed border-white/15 p-2.5 text-xs text-marble-dim transition-colors hover:border-gold/50 hover:text-marble"
      >
        {references.length ? <ImagePlus className="h-3.5 w-3.5 text-gold" /> : <Upload className="h-3.5 w-3.5 text-gold" />}
        Upload image (PNG, JPG, WEBP)
        <input
          ref={fileInput}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          multiple
          className="hidden"
          onChange={(e) => {
            upload(e.target.files);
            if (fileInput.current) fileInput.current.value = "";
          }}
        />
      </label>

      <p className="text-[11px] leading-relaxed text-stone">
        {approvedFront
          ? "The front view is the reference for 3D generation."
          : approvedReference
            ? "The approved reference is ready for 3D generation."
            : "Approve a reference image to generate a 3D model."}
      </p>

      {error && <p role="alert" className="break-words font-mono text-xs text-crimson-light">{error}</p>}
      {viewEditor && (
        <RegenerateViewDialog
          view={viewEditor.view}
          image={images[viewEditor.referenceId]?.data}
          onRegenerate={(prompts) => regenerateView(viewEditor.referenceId, prompts)}
          onClose={() => setViewEditor(null)}
        />
      )}
    </div>
  );
}
