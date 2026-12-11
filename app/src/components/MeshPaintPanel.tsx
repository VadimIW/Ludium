import { useCallback, useEffect, useRef, useState } from "react";
import { Check, Palette, RefreshCw, X } from "lucide-react";
import { api, isTauri, type PaintCommand, type PaintDraft, type PaintRole, type PaintView } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { LazyModelViewer3D } from "@/components/LazyModelViewer3D";

type Props = { assetId: string; versionId: string; disabled: boolean; onPublished: () => void };
const sides: PaintRole[] = ["front", "right", "back", "left"];
const percent = (n: number) => `${(100*n).toFixed(1)}%`;
const message = (e: unknown) => e instanceof Error ? e.message : String(e);

function PaintImage({ draft, role, kind }: { draft: PaintDraft; role: PaintRole; kind: "guide" | "styled" }) {
  const [image, setImage] = useState("");
  const [error, setError] = useState("");
  const revision = kind === "styled" ? draft.views.find((v) => v.id === role)?.styled_sha256 : draft.id;
  const { id, asset_id, mesh_version_id } = draft;
  useEffect(() => {
    let active = true;
    let url = "";
    setImage(""); setError("");
    api.doctor.paintArtifact({ id, asset_id, mesh_version_id }, kind, role).then((bytes) => {
      if (!active) return;
      url = URL.createObjectURL(new Blob([bytes], {type:"image/png"}));
      setImage(url);
    }).catch((e) => { if (active) setError(message(e)); });
    return () => { active = false; if (url) URL.revokeObjectURL(url); };
  }, [id, asset_id, mesh_version_id, role, kind, revision]);
  return image ? <img src={image} alt={`${role} ${kind}`} className="aspect-square w-full rounded object-contain" />
    : <span className="grid aspect-square place-items-center rounded bg-white/5 text-xs text-stone">{error || "Loading…"}</span>;
}

export function MeshPaintPanel({ assetId, versionId, disabled, onPublished }: Props) {
  const [draft, setDraft] = useState<PaintDraft | null>(null);
  const [appearance, setAppearance] = useState("");
  const [seed, setSeed] = useState("");
  const [size, setSize] = useState(1024);
  const [extra, setExtra] = useState(false);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [inspection, setInspection] = useState<PaintRole | null>(null);
  const [coverage, setCoverage] = useState(false);
  const [model, setModel] = useState<ArrayBuffer | null>(null);
  const epoch = useRef(0);
  const nextEpoch = useCallback(() => ++epoch.current, []);
  const review = useRef<HTMLDialogElement>(null);
  const report = draft?.report;
  const sessionId = draft?.id;
  const previewHash = report?.textured_glb_sha256;
  const editable = draft?.status === "review" || draft?.status === "preview";
  const blocked = disabled || !!busy;
  const active = draft?.views.filter((v) => sides.includes(v.id) || extra || v.style_status !== "unpainted") ?? [];

  useEffect(() => {
    const n = nextEpoch();
    if (isTauri()) api.doctor.paint({action:"latest",asset_id:assetId,version_id:versionId}).then((d) => {
      if (epoch.current === n) setDraft(d);
    }).catch(() => { /* A stopped worker is reported when the user starts a session. */ });
    return () => { nextEpoch(); };
  }, [assetId, versionId, nextEpoch]);
  useEffect(() => {
    let active = true;
    setModel(null);
    if (sessionId && previewHash) api.doctor.paintArtifact(
      { id: sessionId, asset_id: assetId, mesh_version_id: versionId }, coverage ? "coverage_model" : "textured"
    ).then((bytes) => {
      if (active) setModel(bytes);
    }).catch((e) => { if (active) setError(message(e)); });
    return () => { active = false; };
  }, [assetId, versionId, sessionId, previewHash, coverage]);
  useEffect(() => {
    if (inspection && !review.current?.open) review.current?.showModal();
  }, [inspection]);

  async function send(action: PaintCommand["action"], current: PaintDraft | null, options: Partial<PaintCommand> = {}) {
    const result = await api.doctor.paint({asset_id:assetId,version_id:versionId,session_id:current?.id,...options,action});
    if (!result) throw new Error("The paint session is unavailable.");
    return result;
  }
  async function run(label: string, operation: (n: number) => Promise<void>) {
    const n = ++epoch.current;
    setError(""); setBusy(label);
    try { await operation(n); }
    catch (e) {
      if (n === epoch.current) {
        setError(message(e));
        if (draft) {
          try { const saved = await send("get", draft); if (n === epoch.current) setDraft(saved); } catch { /* retain displayed draft */ }
        }
      }
    } finally { if (n === epoch.current) setBusy(""); }
  }
  async function styleViews(n: number, current: PaintDraft, roles: PaintRole[]) {
    const chosenSeed = seed.trim() ? Number(seed) : undefined;
    if (chosenSeed !== undefined && (!Number.isInteger(chosenSeed) || chosenSeed < 0 || chosenSeed > 4294967295)) {
      throw new Error("Use an integer seed between 0 and 4294967295.");
    }
    for (const role of roles) {
      if (n !== epoch.current) return;
      setBusy(`Painting ${role}…`);
      current = await send("style",current,{view:role,seed:chosenSeed,prompt:appearance.trim() || undefined});
      if (n === epoch.current) setDraft(current);
    }
  }
  function start() {
    void run("Preparing mesh cameras…", async (n) => {
      const current = await send("prepare", null, {prompt:appearance.trim() || undefined, atlas_size:size});
      if (n !== epoch.current) return;
      setDraft(current); setExtra(false);
      await styleViews(n,current,sides.filter(role => current.views.find(v => v.id === role)?.style_status !== "accepted"));
    });
  }
  function apply(action: "accept" | "exclude" | "preview" | "publish" | "cancel", v?: PaintView) {
    if (!draft) return;
    void run(action === "preview" ? "Projecting color into UV…" : "Saving…", async (n) => {
      const current = await send(action,draft,{view:v?.id,frame_sha256:v?.styled_sha256,preview_sha256:report?.textured_glb_sha256});
      if (n !== epoch.current) return;
      setDraft(current);
      if (action === "publish") onPublished();
    });
  }
  const inputs = <label className="block space-y-1 text-[11px] text-marble-dim">
    <span>Surface appearance</span>
    <input className="field text-xs" maxLength={1800} value={appearance} onChange={(e) => setAppearance(e.target.value)}
      placeholder={draft?.prompt || "Use the asset description and approved concept"} />
  </label>;
  return <section aria-label="Paint mesh" className="space-y-3 border-t border-white/[0.07] pt-4">
    <h4 className="flex items-center gap-2 text-xs font-medium text-marble"><Palette className="h-4 w-4 text-gold" />Paint mesh</h4>
    {inputs}
    {(!draft || draft.status === "cancelled" || draft.status === "published") &&
      <div className="flex items-end gap-2"><label className="text-[11px] text-marble-dim">Base color atlas (px)
        <select className="field mt-1 text-xs" value={size} onChange={(e) => setSize(Number(e.target.value))}>
          {[512,1024,2048].map(n => <option key={n}>{n}</option>)}</select></label>
        <Button size="sm" variant="secondary" disabled={blocked} onClick={start}>Paint mesh</Button></div>}
    {draft && draft.status !== "cancelled" && <>
      {editable && <label className="block text-[11px] text-marble-dim">Seed for the next edit
        <input className="field mt-1 text-xs" type="number" min="0" max="4294967295" value={seed} placeholder="Random"
          onChange={(e) => setSeed(e.target.value)} />
      </label>}
      <div className="space-y-2">{active.map((v) => <article key={v.id} className="rounded border border-white/10 p-2">
        <div className="mb-1 flex justify-between text-xs"><b className="capitalize">{v.id}</b><span>{v.style_status}</span></div>
        <button type="button" className="grid w-full grid-cols-2 gap-1 text-left text-[10px] text-marble-dim"
          aria-label={`Inspect ${v.id} guide and color`} onClick={() => setInspection(v.id)}>
          <span><PaintImage draft={draft} role={v.id} kind="guide" />Guide</span>
          {v.styled && <span><PaintImage draft={draft} role={v.id} kind="styled" />FLUX</span>}
        </button>
        {v.reason && <p className="mt-1 text-[11px] text-crimson-light">{v.reason}</p>}
        {v.attempts.length>0 && <details className="mt-1 text-[11px] text-marble-dim"><summary>Paint history ({v.attempts.length})</summary>
          {v.attempts.map(a => <div key={a.id}>Seed {a.seed} · {a.review || a.status}</div>)}</details>}
        {editable && <div className="mt-2 flex flex-wrap gap-2 text-xs">
          {v.styled && !v.reason && v.style_status !== "accepted" && <button type="button" disabled={blocked} onClick={() => apply("accept",v)}><Check size={12} className="inline" /> Accept</button>}
          <button type="button" disabled={blocked} onClick={() => void run("Painting…",(n) => styleViews(n,draft,[v.id]))}><RefreshCw size={12} className="inline" /> {v.attempts.length ? "Regenerate" : "Paint"}</button>
          {v.style_status !== "excluded" && <button type="button" disabled={blocked} onClick={() => apply("exclude",v)}>Exclude</button>}
        </div>}
      </article>)}</div>
      {editable && <>
        {!extra && active.length < 6 && <button type="button" disabled={blocked} className="text-xs text-gold-light"
          onClick={() => {setExtra(true);void run("Painting additional views…",(n) => styleViews(n,draft,["top","bottom"].filter((v) => draft.views.find(s => s.id === v)?.style_status === "unpainted") as PaintRole[]));}}>{report?.filled_texels ? "Add top and bottom to cover gaps" : "Add top and bottom views"}</button>}
        <div className="flex flex-wrap gap-2">
          <Button size="sm" variant="secondary" disabled={blocked || !draft.views.some(v => v.style_status === "accepted")} onClick={() => apply("preview")}>Preview GLB</Button>
          <button type="button" className="text-xs text-marble-dim" disabled={disabled || busy === "Saving…"} onClick={() => apply("cancel")}>Cancel session</button>
        </div>
      </>}
      {report && <>
        <div className="text-xs text-marble">Projected {percent(report.projected_fraction)} · Conflicting {percent(report.conflict_fraction)} of projected</div>
        <div className="text-[11px] text-marble-dim">{report.filled_texels.toLocaleString()} of {report.occupied_texels.toLocaleString()} occupied texels filled without a view</div>
        <button type="button" className="text-xs text-gold-light" onClick={() => setCoverage(!coverage)}>{coverage ? "Show base color" : "Show coverage on mesh"}</button>
        {coverage && <p className="text-[11px] text-marble-dim">Green · projected. Red · conflicting views. Grey · filled.</p>}
        {model && <LazyModelViewer3D modelData={model} className="h-60 w-full" />}
        <details className="text-[11px] text-marble-dim"><summary>Texels by camera</summary>
          {Object.entries(report.view_contributions).map(([v,n]) => <div key={v}>{v} · {n.toLocaleString()}</div>)}</details>
        {(editable || draft.status === "publishing") && <Button size="sm" disabled={blocked} onClick={() => apply("publish")}>Save painted version</Button>}
      </>}
    </>}
    {busy && <p role="status" className="text-xs text-gold-light">{busy}</p>}
    {error && <p role="alert" className="break-words text-xs text-crimson-light">{error}</p>}
    {draft && inspection && <dialog ref={review} onCancel={() => setInspection(null)} onClose={() => setInspection(null)}
      className="m-auto w-[min(90vw,1024px)] rounded border border-white/15 bg-obsidian p-4 text-marble backdrop:bg-black/70">
      <div className="mb-3 flex items-center justify-between"><b className="capitalize">{inspection}</b><button aria-label="Close comparison" onClick={() => review.current?.close()}><X size={18}/></button></div>
      <div className="grid grid-cols-2 gap-3"><figure><PaintImage draft={draft} role={inspection} kind="guide"/><figcaption>Mesh guide</figcaption></figure>
        {draft.views.find(v => v.id === inspection)?.styled && <figure><PaintImage draft={draft} role={inspection} kind="styled"/><figcaption>FLUX</figcaption></figure>}
      </div>
    </dialog>}
  </section>;
}
