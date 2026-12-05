import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Check, ImagePlus, RefreshCw, Sparkles, Trash2, Upload, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  api,
  TERMINAL_JOB_STATUSES,
  type Asset,
  type AssetReference,
  type Job,
  type ReferenceDecision,
} from "@/lib/api";

const CANDIDATE_COUNT = 4;

interface ReferencePanelProps {
  asset: Asset;
  /** Project jobs, newest first (the panel follows this asset's reference job) */
  jobs: Job[];
  /** Called after anything that may change the asset status or the job list */
  onChanged: () => void;
  /** Number of approved references, for the "Generate 3D" button */
  onApprovedCountChange: (count: number) => void;
}

/**
 * Reference images of one asset: generate candidates from the spec, approve one (or upload
 * your own views), and image-to-3D uses the approved ones.
 */
export function ReferencePanel({ asset, jobs, onChanged, onApprovedCountChange }: ReferencePanelProps) {
  const [references, setReferences] = useState<AssetReference[]>([]);
  const [images, setImages] = useState<Record<string, string>>({});
  const [busyId, setBusyId] = useState<string | null>(null);
  const [isStarting, setIsStarting] = useState(false);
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

  // New candidates appear when the reference job finishes
  const finishedJobId = referenceJob && !isGenerating ? referenceJob.id : null;
  useEffect(() => {
    if (!finishedJobId) return;
    load();
    if (referenceJob?.status === "Failed") {
      setError(`Reference generation failed: ${referenceJob.error || "unknown error"}`);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [finishedJobId]);

  // Thumbnails load once per reference
  useEffect(() => {
    let cancelled = false;
    for (const ref of references) {
      if (images[ref.id]) continue;
      api.references
        .getImageData(ref.id)
        .then((data) => {
          if (!cancelled && data) setImages((prev) => ({ ...prev, [ref.id]: data }));
        })
        .catch(() => {});
    }
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [references]);

  const approvedCount = references.filter((r) => r.status === "Approved").length;
  useEffect(() => onApprovedCountChange(approvedCount), [approvedCount, onApprovedCountChange]);

  const visible = references.filter((r) => showRejected || r.status !== "Rejected");
  const rejectedCount = references.length - references.filter((r) => r.status !== "Rejected").length;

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
        // Only an edited prompt is sent; otherwise the backend compiles it from the spec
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
    <div className="p-3 bg-obsidian border border-bronze/30 rounded space-y-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold text-marble-dim uppercase">Reference images</span>
        <button
          type="button"
          onClick={openPromptEditor}
          className="text-[11px] text-gold hover:underline"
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
            className="w-full px-2 py-1.5 bg-obsidian-light border border-bronze/30 rounded text-xs text-marble"
          />
          <textarea
            value={negativePrompt}
            onChange={(e) => setNegativePrompt(e.target.value)}
            rows={2}
            aria-label="Negative prompt"
            placeholder="Negative prompt"
            className="w-full px-2 py-1.5 bg-obsidian-light border border-bronze/30 rounded text-xs text-marble-dim"
          />
        </div>
      )}

      <Button
        variant="secondary"
        size="sm"
        onClick={handleGenerate}
        disabled={isStarting || isGenerating}
        className="w-full border-gold/50 text-gold hover:bg-gold/10 gap-1.5"
      >
        {isGenerating || isStarting ? (
          <RefreshCw className="h-3.5 w-3.5 animate-spin" />
        ) : (
          <Sparkles className="h-3.5 w-3.5" />
        )}
        {isGenerating
          ? "Generating references…"
          : references.some((r) => r.source === "Generated")
            ? `Generate ${CANDIDATE_COUNT} more`
            : `Generate ${CANDIDATE_COUNT} candidates`}
      </Button>

      {isGenerating && referenceJob && (
        <div className="space-y-1">
          <div className="flex justify-between text-[11px] font-mono">
            <span className="text-gold">{referenceJob.status}</span>
            <span className="text-marble-dim">{Math.round(referenceJob.progress * 100)}%</span>
          </div>
          <div className="h-1 bg-obsidian-light rounded overflow-hidden">
            <div
              className="h-full bg-gold transition-all"
              style={{ width: `${Math.round(referenceJob.progress * 100)}%` }}
            />
          </div>
          <button
            type="button"
            onClick={() => api.jobs.cancel(referenceJob.id).then(onChanged).catch((e) => setError(String(e)))}
            className="text-[11px] text-crimson hover:underline"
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
                className={`relative rounded border overflow-hidden bg-obsidian-light ${
                  approved ? "border-gold ring-1 ring-gold" : "border-bronze/30"
                } ${rejected ? "opacity-50" : ""}`}
              >
                {images[ref.id] ? (
                  <img
                    src={images[ref.id]}
                    alt={ref.source === "Uploaded" ? "Uploaded reference" : `Candidate, seed ${ref.seed ?? "?"}`}
                    className="w-full aspect-square object-cover"
                  />
                ) : (
                  <div className="w-full aspect-square flex items-center justify-center text-[10px] text-marble-dim">
                    Loading…
                  </div>
                )}
                <figcaption className="flex items-center justify-between gap-1 px-1.5 py-1 text-[10px]">
                  <span
                    className={`truncate ${approved ? "text-gold font-semibold" : "text-marble-dim"}`}
                    title={ref.seed != null ? `Seed ${ref.seed}` : undefined}
                  >
                    {approved ? "Approved" : rejected ? "Rejected" : ref.source === "Uploaded" ? "Upload" : `#${ref.seed ?? "?"}`}
                  </span>
                  <span className="flex items-center gap-0.5">
                    {!approved && (
                      <button
                        type="button"
                        title="Approve for 3D generation"
                        aria-label="Approve"
                        disabled={busyId === ref.id}
                        onClick={() => review(ref, "approve")}
                        className="p-1 rounded text-laurel hover:bg-laurel/20 disabled:opacity-40"
                      >
                        <Check className="w-3.5 h-3.5" />
                      </button>
                    )}
                    {!rejected && (
                      <button
                        type="button"
                        title="Reject"
                        aria-label="Reject"
                        disabled={busyId === ref.id}
                        onClick={() => review(ref, "reject")}
                        className="p-1 rounded text-marble-dim hover:bg-obsidian-lighter disabled:opacity-40"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    )}
                    <button
                      type="button"
                      title="Delete image"
                      aria-label="Delete"
                      disabled={busyId === ref.id}
                      onClick={() => review(ref, "delete")}
                      className="p-1 rounded text-crimson hover:bg-crimson/20 disabled:opacity-40"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </span>
                </figcaption>
              </figure>
            );
          })}
        </div>
      ) : (
        !isGenerating && (
          <p className="text-xs text-marble-dim">
            No references yet. Generate candidates from the specification, or upload your own image.
          </p>
        )
      )}

      {rejectedCount > 0 && (
        <button
          type="button"
          onClick={() => setShowRejected((v) => !v)}
          className="text-[11px] text-marble-dim hover:text-marble"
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
        className="flex items-center justify-center gap-2 p-2.5 border border-dashed border-bronze/40 rounded cursor-pointer hover:border-gold/50 text-xs text-marble-dim"
      >
        {references.length ? <ImagePlus className="w-4 h-4 text-gold" /> : <Upload className="w-4 h-4 text-gold" />}
        Upload your own (PNG, JPG, WEBP)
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

      <p className="text-[10px] text-marble-dim leading-relaxed">
        {approvedCount === 0
          ? "Approve one image to generate the 3D model from it."
          : approvedCount === 1
            ? "1 approved reference will be used for 3D generation."
            : `${approvedCount} approved references will be used as multiple views of the same object.`}
      </p>

      {error && <p className="text-xs text-crimson font-mono break-words">{error}</p>}
    </div>
  );
}
