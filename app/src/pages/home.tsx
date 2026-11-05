import { useEffect, useMemo, useState, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import {
  ArrowRight,
  Box,
  CheckCircle2,
  Eye,
  FolderPlus,
  Hammer,
  Landmark,
  Palette,
  ScrollText,
  Send,
  Settings,
  Sparkles,
  WandSparkles,
  XCircle,
  Loader2,
  CircleDot,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Chip } from "@/components/ui/chip";
import { PageHero, SectionHeading, Medallion, EmptyState } from "@/components/roman/ornaments";
import { AssetArt } from "@/components/roman/AssetArt";
import { Laurel } from "@/components/roman/Laurel";
import { useProjectStore } from "@/stores/project";
import { useAssetStore } from "@/stores/asset";
import { useGenerationStore } from "@/stores/generation";
import { CreateProjectModal } from "@/components/CreateProjectModal";
import { TERMINAL_JOB_STATUSES, type Asset, type Job } from "@/lib/api";
import { cn, statusLabel } from "@/lib/utils";

const FILTERS = [
  { id: "all", label: "All" },
  { id: "environment", label: "Environment" },
  { id: "characters", label: "Characters" },
  { id: "props", label: "Props" },
  { id: "weapons", label: "Weapons" },
  { id: "architecture", label: "Architecture" },
];

/** Pipeline stages and the asset statuses each one holds. */
const PIPELINE: { label: string; hint: string; statuses: string[]; icon: ReactNode }[] = [
  { label: "Concept", hint: "Planned & specified", statuses: ["Planned", "NeedsSpec", "SpecReady", "ReadyToGenerate", "ReferenceApproved"], icon: <ScrollText /> },
  { label: "Generating", hint: "TRELLIS on the GPU", statuses: ["Generating"], icon: <WandSparkles /> },
  { label: "Processing", hint: "Asset Doctor", statuses: ["Generated", "MeshGenerated", "Processing", "Inspecting"], icon: <Hammer /> },
  { label: "Review", hint: "Awaiting your eye", statuses: ["Review", "ReadyForReview"], icon: <Eye /> },
  { label: "Approved", hint: "Ready for the engine", statuses: ["Approved", "Exported"], icon: <Laurel className="!h-6 !w-6" leaves={5} /> },
];

const SUGGESTIONS = [
  "Sharpen the core gameplay loop",
  "Plan the assets for the first level",
  "Critique the design for gaps",
  "Define the art style in three rules",
];

function matchesFilter(a: Asset, filter: string) {
  if (filter === "all") return true;
  const key = filter.slice(0, 5);
  return a.category.toLowerCase().includes(key) || a.asset_type.toLowerCase().includes(key);
}

function timeAgo(iso?: string) {
  if (!iso) return "";
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return `${Math.floor(s / 86400)} d ago`;
}

function jobActivity(job: Job, assetName: string) {
  if (job.status === "Ready") return { icon: <CheckCircle2 />, tone: "laurel" as const, title: `Generated ${assetName}`, detail: "New version ready for review" };
  if (job.status === "Failed") return { icon: <XCircle />, tone: "crimson" as const, title: `Generation failed: ${assetName}`, detail: job.error || "See Generations for details" };
  if (job.status === "Cancelled") return { icon: <CircleDot />, tone: "gold" as const, title: `Cancelled ${assetName}`, detail: "Generation stopped" };
  return { icon: <Loader2 className="animate-spin" />, tone: "gold" as const, title: `Generating ${assetName}`, detail: `${Math.round(job.progress * 100)}% · ${job.status}` };
}

function StatCard({ icon, value, label, note, tone = "gold", delay }: {
  icon: ReactNode; value: number; label: string; note: ReactNode; tone?: "gold" | "crimson" | "laurel"; delay: number;
}) {
  return (
    <div className="panel corners flex items-center gap-4 p-5 animate-fade-up" style={{ animationDelay: `${delay}ms` }}>
      <Medallion size="lg" tone={tone}>{icon}</Medallion>
      <div className="min-w-0">
        <div className="font-display text-4xl font-bold leading-none text-marble-metal">{value}</div>
        <div className="engraved mt-2 text-[10px] text-marble/80">{label}</div>
        <div className="mt-1 truncate text-xs text-marble-dim">{note}</div>
      </div>
    </div>
  );
}

export function Home() {
  const navigate = useNavigate();
  const currentProject = useProjectStore((s) => s.currentProject);
  const { assets, loadAssets, setSelectedAsset } = useAssetStore();
  const { jobs, loadJobs } = useGenerationStore();
  const [filter, setFilter] = useState("all");
  const [prompt, setPrompt] = useState("");
  const [isCreateModalOpen, setIsCreateModalOpen] = useState(false);

  useEffect(() => {
    if (currentProject) {
      loadAssets(currentProject.id);
      loadJobs(currentProject.id);
    }
  }, [currentProject, loadAssets, loadJobs]);

  const assetNames = useMemo(() => new Map(assets.map((a) => [a.id, a.name])), [assets]);
  const activeJobs = jobs.filter((j) => !TERMINAL_JOB_STATUSES.includes(j.status)).length;
  const inReview = assets.filter((a) => a.status === "Review" || a.status === "ReadyForReview").length;
  const approved = assets.filter((a) => a.status === "Approved" || a.status === "Exported").length;
  const pipelineCounts = PIPELINE.map((step) => assets.filter((a) => step.statuses.includes(a.status)).length);

  const recentAssets = useMemo(
    () =>
      [...assets]
        .sort((a, b) => b.updated_at.localeCompare(a.updated_at))
        .filter((a) => matchesFilter(a, filter))
        .slice(0, 8),
    [assets, filter]
  );

  const askAssistant = (text: string) => {
    if (!text.trim()) return;
    navigate("/ai-assistant", { state: { prompt: text.trim() } });
  };

  const openAsset = (asset: Asset) => {
    setSelectedAsset(asset);
    navigate("/assets");
  };

  return (
    <div className="flex-1 overflow-auto">
      <div className="mx-auto max-w-[1500px] space-y-6 p-6">
        <PageHero
          size="lg"
          eyebrow={currentProject ? "Project" : "Welcome to Ludium"}
          title={currentProject?.name || "From ideas to legendary worlds"}
          subtitle={
            currentProject
              ? currentProject.description || "Describe your game in the AI Assistant to start the Living GDD."
              : "Create a project, describe your game, and let the assistant interview you into a design."
          }
          actions={
            currentProject ? (
              <>
                <Button onClick={() => navigate("/assets")}>
                  Open in Studio <ArrowRight className="h-4 w-4" />
                </Button>
                <Button variant="secondary" onClick={() => navigate("/ai-assistant")}>
                  <Sparkles className="h-4 w-4 text-gold" /> Continue the design
                </Button>
              </>
            ) : (
              <Button variant="gold" onClick={() => setIsCreateModalOpen(true)}>
                <FolderPlus className="h-4 w-4" /> Create your first project
              </Button>
            )
          }
        >
          {currentProject && (
            <div className="flex flex-wrap gap-2">
              <Chip>{currentProject.engine}</Chip>
              <Chip>{currentProject.stage}</Chip>
              <Chip>{assets.length} assets</Chip>
            </div>
          )}
        </PageHero>

        <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
          {/* Main column */}
          <div className="min-w-0 space-y-6">
            <div className="grid grid-cols-2 gap-4 2xl:grid-cols-4">
              <StatCard icon={<Landmark />} value={assets.length} label="Total assets" note="In the project registry" delay={0} />
              <StatCard icon={<WandSparkles />} value={activeJobs} label="Generating" note={activeJobs ? "TRELLIS at work" : "GPU is free"} tone="crimson" delay={60} />
              <StatCard icon={<Eye />} value={inReview} label="In review" note="Awaiting your verdict" delay={120} />
              <StatCard icon={<CheckCircle2 />} value={approved} label="Approved" note="Ready for the engine" tone="laurel" delay={180} />
            </div>

            <section className="panel p-5 space-y-4">
              <SectionHeading
                title="Recent assets"
                subtitle="Forged for your world"
                action={
                  <button onClick={() => navigate("/assets")} className="flex items-center gap-1 text-xs text-gold hover:text-gold-light">
                    View all <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                }
              />
              <div className="flex flex-wrap gap-2">
                {FILTERS.map((f) => {
                  const count = assets.filter((a) => matchesFilter(a, f.id)).length;
                  const active = filter === f.id;
                  return (
                    <button
                      key={f.id}
                      onClick={() => setFilter(f.id)}
                      className={cn(
                        "rounded-sm border px-3 py-1.5 text-xs transition-colors",
                        active
                          ? "border-gold/50 bg-gradient-to-b from-crimson to-burgundy text-marble"
                          : "border-bronze/30 bg-obsidian/50 text-marble-dim hover:border-gold/40 hover:text-marble"
                      )}
                    >
                      {f.label} <span className={active ? "text-gold-light" : "text-stone"}>({count})</span>
                    </button>
                  );
                })}
              </div>

              {recentAssets.length === 0 ? (
                <EmptyState
                  title={assets.length ? "Nothing in this category" : "No assets yet"}
                  hint={assets.length ? "Pick another category." : "Plan them from the GDD in the Asset Studio, or generate one from a reference image."}
                  action={
                    !assets.length && currentProject ? (
                      <Button size="sm" onClick={() => navigate("/assets")}>Open Asset Studio</Button>
                    ) : undefined
                  }
                />
              ) : (
                <div className="grid grid-cols-2 gap-4 lg:grid-cols-3 2xl:grid-cols-4">
                  {recentAssets.map((asset, i) => (
                    <button
                      key={asset.id}
                      onClick={() => openAsset(asset)}
                      className="group overflow-hidden rounded-md border border-gold/15 bg-obsidian-light text-left transition-all hover:-translate-y-0.5 hover:border-gold/50 hover:shadow-[0_12px_30px_-14px_rgba(212,175,55,0.35)] animate-fade-up"
                      style={{ animationDelay: `${i * 40}ms` }}
                    >
                      <AssetArt category={asset.category} className="h-32 transition-transform duration-500 group-hover:scale-[1.03]" />
                      <div className="space-y-2 p-3">
                        <div className="truncate font-display text-sm font-semibold text-marble">{asset.name}</div>
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate text-[11px] text-marble-dim">{asset.category}</span>
                          <Badge variant={asset.status}>{statusLabel(asset.status)}</Badge>
                        </div>
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </section>

            <section className="panel p-5 space-y-5">
              <SectionHeading title="Project pipeline" subtitle="From concept to living worlds" />
              <div className="flex items-start">
                {PIPELINE.map((step, i) => {
                  const count = pipelineCounts[i];
                  const live = i === 1 && activeJobs > 0;
                  return (
                    <div key={step.label} className="flex flex-1 items-start last:flex-none">
                      <div className="flex w-28 flex-col items-center text-center">
                        <div
                          className={cn(
                            "relative grid h-14 w-14 place-items-center rounded-full border-2 [&_svg]:h-6 [&_svg]:w-6",
                            live
                              ? "border-crimson-light text-crimson-light shadow-[0_0_24px_rgba(224,90,111,0.45)]"
                              : count > 0
                                ? "border-gold/70 text-gold"
                                : "border-stone/30 text-stone"
                          )}
                        >
                          {step.icon}
                          <span className="absolute -right-1 -top-1 grid h-5 min-w-5 place-items-center rounded-full border border-gold/40 bg-obsidian px-1 text-[10px] font-semibold text-gold-light">
                            {count}
                          </span>
                        </div>
                        <div className={cn("mt-2 font-display text-sm font-semibold", count > 0 || live ? "text-marble" : "text-marble-dim")}>
                          {step.label}
                        </div>
                        <div className="text-[11px] text-stone">{step.hint}</div>
                      </div>
                      {i < PIPELINE.length - 1 && (
                        <div className="mt-7 flex flex-1 items-center">
                          <span className="h-px flex-1 bg-gradient-to-r from-gold/40 to-gold/10" />
                          <ArrowRight className="h-3.5 w-3.5 text-gold/40" />
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>
          </div>

          {/* Side column */}
          <div className="space-y-6">
            <section className="panel p-5 space-y-4">
              <SectionHeading
                title="Recent activity"
                action={
                  <button onClick={() => navigate("/generations")} className="flex items-center gap-1 text-xs text-gold hover:text-gold-light">
                    All <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                }
              />
              {jobs.length === 0 ? (
                <p className="py-4 text-center text-sm text-marble-dim">No generations yet. They will be chronicled here.</p>
              ) : (
                <ul className="divide-y divide-gold/10">
                  {jobs.slice(0, 6).map((job) => {
                    const a = jobActivity(job, assetNames.get(job.asset_id || "") || "an asset");
                    return (
                      <li key={job.id} className="flex items-center gap-3 py-2.5">
                        <Medallion size="sm" tone={a.tone}>{a.icon}</Medallion>
                        <div className="min-w-0 flex-1">
                          <div className="truncate text-sm text-marble">{a.title}</div>
                          <div className="truncate text-[11px] text-marble-dim">{a.detail}</div>
                        </div>
                        <span className="shrink-0 text-[11px] text-stone">{timeAgo(job.completed_at || job.created_at)}</span>
                      </li>
                    );
                  })}
                </ul>
              )}
            </section>

            <section className="panel corners p-5 space-y-4">
              <SectionHeading title="AI assistant" />
              <div className="flex items-center gap-3">
                <Medallion tone="crimson"><Sparkles /></Medallion>
                <p className="font-display text-[15px] leading-snug text-marble">How can I help you build a greater world today?</p>
              </div>
              <div className="grid gap-2">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    onClick={() => askAssistant(s)}
                    className="flex items-center gap-2 rounded-sm border border-bronze/25 bg-obsidian/50 px-3 py-2 text-left text-xs text-marble/90 transition-colors hover:border-gold/45 hover:text-gold-light"
                  >
                    <Sparkles className="h-3.5 w-3.5 shrink-0 text-gold/80" /> {s}
                  </button>
                ))}
              </div>
              <form
                className="flex gap-2"
                onSubmit={(e) => {
                  e.preventDefault();
                  askAssistant(prompt);
                }}
              >
                <input
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  placeholder="Describe what you want to create…"
                  className="field h-10 flex-1"
                />
                <Button type="submit" className="h-10 w-10 px-0" aria-label="Ask the assistant" disabled={!prompt.trim()}>
                  <Send className="h-4 w-4" />
                </Button>
              </form>
            </section>

            <section className="panel p-5 space-y-4">
              <SectionHeading title="Quick actions" />
              <div className="grid grid-cols-2 gap-2">
                {[
                  { label: "Generate asset", icon: WandSparkles, run: () => navigate("/generations") },
                  { label: "New project", icon: FolderPlus, run: () => setIsCreateModalOpen(true) },
                  { label: "Asset Studio", icon: Box, run: () => navigate("/assets") },
                  { label: "Living GDD", icon: ScrollText, run: () => navigate("/game-design") },
                  { label: "Art direction", icon: Palette, run: () => navigate("/art-direction") },
                  { label: "Settings", icon: Settings, run: () => navigate("/settings") },
                ].map(({ label, icon: Icon, run }) => (
                  <button
                    key={label}
                    onClick={run}
                    className="flex items-center gap-2.5 rounded-sm border border-bronze/25 bg-obsidian/50 px-3 py-2.5 text-left text-xs text-marble transition-colors hover:border-gold/45 hover:bg-gold/5"
                  >
                    <Icon className="h-4 w-4 text-gold" strokeWidth={1.6} /> {label}
                  </button>
                ))}
              </div>
            </section>
          </div>
        </div>
      </div>

      <CreateProjectModal isOpen={isCreateModalOpen} onClose={() => setIsCreateModalOpen(false)} />
    </div>
  );
}
