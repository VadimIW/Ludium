import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  ArrowRight,
  Box,
  CheckCircle2,
  CircleDot,
  FolderPlus,
  Loader2,
  Send,
  Sparkles,
  XCircle,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Chip } from "@/components/ui/chip";
import { PageHeader, SectionHeading, EmptyState } from "@/components/roman/ornaments";
import { AssetArt } from "@/components/roman/AssetArt";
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

const PIPELINE: { label: string; statuses: string[]; barClass: string }[] = [
  { label: "Concept", statuses: ["Planned", "NeedsSpec", "SpecReady", "ReadyToGenerate", "ReferenceApproved"], barClass: "bg-stone" },
  { label: "Generating", statuses: ["Generating"], barClass: "bg-midnight" },
  { label: "Processing", statuses: ["Generated", "MeshGenerated", "Processing", "Inspecting"], barClass: "bg-gold" },
  { label: "Review", statuses: ["Review", "ReadyForReview"], barClass: "bg-amber" },
  { label: "Approved", statuses: ["Approved", "Exported"], barClass: "bg-laurel" },
];

const SUGGESTIONS = [
  "Sharpen the core gameplay loop",
  "Plan the assets for the first level",
  "Critique the design for gaps",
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
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}

function jobActivity(job: Job, assetName: string) {
  if (job.status === "Ready") {
    return {
      icon: <CheckCircle2 className="h-4 w-4 text-laurel" />,
      title: `Generated ${assetName}`,
      detail: "Ready for review",
    };
  }
  if (job.status === "Failed") {
    return {
      icon: <XCircle className="h-4 w-4 text-crimson-light" />,
      title: `Failed: ${assetName}`,
      detail: job.error || "See Generations for details",
    };
  }
  if (job.status === "Cancelled") {
    return {
      icon: <CircleDot className="h-4 w-4 text-stone" />,
      title: `Cancelled ${assetName}`,
      detail: "Stopped",
    };
  }
  return {
    icon: <Loader2 className="h-4 w-4 animate-spin text-gold" />,
    title: `Generating ${assetName}`,
    detail: `${Math.round(job.progress * 100)}% · ${job.status}`,
  };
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
  const inReview = assets.filter((a) => a.status === "Review").length;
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
    <div className="flex flex-1 flex-col overflow-y-auto">
      <PageHeader
        sticky
        title={currentProject?.name || "Welcome to Ludium"}
        subtitle={
          currentProject
            ? currentProject.description || "Describe your game in the AI Assistant to build your Living GDD."
            : "Create a project, describe your game, and let the assistant help shape your design and assets."
        }
        meta={
          currentProject && (
            <div className="flex flex-wrap items-center gap-1.5">
              <Chip>{currentProject.engine}</Chip>
              <Chip>{currentProject.stage}</Chip>
            </div>
          )
        }
        actions={
          currentProject ? (
            <>
              <Button variant="secondary" size="sm" onClick={() => setIsCreateModalOpen(true)}>
                <FolderPlus className="h-3.5 w-3.5" /> New project
              </Button>
              <Button size="sm" onClick={() => navigate("/assets")}>
                Open Asset Studio <ArrowRight className="h-3.5 w-3.5" />
              </Button>
            </>
          ) : (
            <Button onClick={() => setIsCreateModalOpen(true)}>
              <FolderPlus className="h-4 w-4" /> Create first project
            </Button>
          )
        }
      />

      <div className="mx-auto w-full max-w-[1400px] space-y-6 p-6">
        {/* Compact overview metrics + inline pipeline */}
        <section className="panel overflow-hidden">
          <div className="grid grid-cols-2 divide-y divide-white/[0.06] sm:grid-cols-4 sm:divide-x sm:divide-y-0">
            {[
              { label: "Total assets", value: assets.length, note: "In project registry", dot: "bg-stone" },
              {
                label: "Generating",
                value: activeJobs,
                note: activeJobs ? "Geometry active" : "GPU idle",
                dot: activeJobs ? "bg-gold animate-pulse" : "bg-stone/50",
              },
              { label: "In review", value: inReview, note: "Awaiting check", dot: "bg-amber" },
              { label: "Approved", value: approved, note: "Engine-ready", dot: "bg-laurel" },
            ].map((stat) => (
              <div key={stat.label} className="px-5 py-4">
                <div className="flex items-center gap-2 text-xs text-marble-dim">
                  <span className={cn("h-1.5 w-1.5 rounded-full", stat.dot)} />
                  <span>{stat.label}</span>
                </div>
                <div className="mt-1.5 flex items-baseline gap-2">
                  <span className="text-2xl font-semibold tabular-nums text-marble">{stat.value}</span>
                  <span className="truncate text-[11px] text-stone">{stat.note}</span>
                </div>
              </div>
            ))}
          </div>

          <div className="border-t border-white/[0.06] bg-obsidian/40 px-5 py-3">
            <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 text-xs">
              <span className="font-medium text-marble-dim">Pipeline</span>
              <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
                {PIPELINE.map((step, i) => (
                  <button
                    key={step.label}
                    type="button"
                    onClick={() => navigate("/assets")}
                    className="flex items-center gap-1.5 text-marble-dim transition-colors hover:text-marble"
                  >
                    <span className={cn("h-1.5 w-1.5 rounded-full", step.barClass)} />
                    <span>{step.label}</span>
                    <span className="font-mono text-[11px] text-stone">{pipelineCounts[i]}</span>
                  </button>
                ))}
              </div>
            </div>
            {assets.length > 0 && (
              <div className="mt-2.5 flex h-1.5 w-full overflow-hidden rounded-full bg-white/[0.06]">
                {PIPELINE.map((step, i) => {
                  const pct = (pipelineCounts[i] / assets.length) * 100;
                  if (pct <= 0) return null;
                  return (
                    <div
                      key={step.label}
                      className={cn("h-full transition-all", step.barClass)}
                      style={{ width: `${pct}%` }}
                      title={`${step.label}: ${pipelineCounts[i]}`}
                    />
                  );
                })}
              </div>
            )}
          </div>
        </section>

        {/* Main 2-column workspace */}
        <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_340px]">
          {/* Recent assets */}
          <section className="panel min-w-0 space-y-4 p-5">
            <SectionHeading
              title="Recent assets"
              action={
                <button
                  type="button"
                  onClick={() => navigate("/assets")}
                  className="flex items-center gap-1 text-xs font-medium text-marble-dim transition-colors hover:text-gold-light"
                >
                  View all <ArrowRight className="h-3.5 w-3.5" />
                </button>
              }
            />

            <div className="flex flex-wrap gap-1.5">
              {FILTERS.map((f) => {
                const count = assets.filter((a) => matchesFilter(a, f.id)).length;
                const active = filter === f.id;
                return (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setFilter(f.id)}
                    className={cn(
                      "rounded-md border px-2.5 py-1 text-xs transition-colors",
                      active
                        ? "border-gold/45 bg-gold/10 font-medium text-gold-light"
                        : "border-white/[0.08] bg-obsidian text-marble-dim hover:border-white/20 hover:text-marble"
                    )}
                  >
                    {f.label} <span className="ml-0.5 font-mono text-[11px] opacity-70">{count}</span>
                  </button>
                );
              })}
            </div>

            {recentAssets.length === 0 ? (
              <EmptyState
                icon={<Box className="h-5 w-5" />}
                title={assets.length ? "Nothing in this category" : "No assets yet"}
                hint={
                  assets.length
                    ? "Try selecting another category filter."
                    : "Plan assets from your GDD in Asset Studio, or generate one from a reference image."
                }
                action={
                  !assets.length && currentProject ? (
                    <Button size="sm" onClick={() => navigate("/assets")}>
                      Open Asset Studio
                    </Button>
                  ) : undefined
                }
              />
            ) : (
              <div className="grid grid-cols-2 gap-3.5 lg:grid-cols-3 2xl:grid-cols-4">
                {recentAssets.map((asset) => (
                  <button
                    key={asset.id}
                    type="button"
                    onClick={() => openAsset(asset)}
                    className="group overflow-hidden rounded-lg border border-white/[0.08] bg-obsidian text-left transition-colors hover:border-gold/45"
                  >
                    <AssetArt category={asset.category} className="h-28" />
                    <div className="space-y-1.5 p-3">
                      <div className="truncate text-sm font-medium text-marble group-hover:text-gold-light">
                        {asset.name}
                      </div>
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate text-[11px] text-stone">{asset.category}</span>
                        <Badge variant={asset.status}>{statusLabel(asset.status)}</Badge>
                      </div>
                    </div>
                  </button>
                ))}
              </div>
            )}
          </section>

          {/* Right column: Activity & Quick Ask */}
          <div className="space-y-6">
            <section className="panel space-y-3 p-5">
              <SectionHeading
                title="Recent activity"
                action={
                  <button
                    type="button"
                    onClick={() => navigate("/generations")}
                    className="flex items-center gap-1 text-xs font-medium text-marble-dim transition-colors hover:text-gold-light"
                  >
                    All <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                }
              />
              {jobs.length === 0 ? (
                <p className="py-4 text-center text-xs text-stone">
                  No generation jobs yet. Completed and active jobs appear here.
                </p>
              ) : (
                <ul className="divide-y divide-white/[0.06]">
                  {jobs.slice(0, 6).map((job) => {
                    const a = jobActivity(job, assetNames.get(job.asset_id || "") || "an asset");
                    return (
                      <li key={job.id} className="flex items-center gap-3 py-2.5 first:pt-1 last:pb-0">
                        <div className="grid h-7 w-7 shrink-0 place-items-center rounded-md bg-obsidian-lighter">
                          {a.icon}
                        </div>
                        <div className="min-w-0 flex-1">
                          <div className="truncate text-xs font-medium text-marble">{a.title}</div>
                          <div className="truncate text-[11px] text-stone">{a.detail}</div>
                        </div>
                        <span className="shrink-0 font-mono text-[10px] text-stone">
                          {timeAgo(job.completed_at || job.created_at)}
                        </span>
                      </li>
                    );
                  })}
                </ul>
              )}
            </section>

            <section className="panel space-y-3 p-5">
              <SectionHeading
                title="Ask AI assistant"
                icon={<Sparkles className="h-4 w-4 text-gold" />}
              />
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
                  placeholder="Ask about mechanics, assets…"
                  className="field h-9 flex-1 text-xs"
                />
                <Button
                  type="submit"
                  size="sm"
                  className="h-9 w-9 px-0"
                  aria-label="Ask the assistant"
                  disabled={!prompt.trim()}
                >
                  <Send className="h-3.5 w-3.5" />
                </Button>
              </form>
              <div className="flex flex-col gap-1.5">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => askAssistant(s)}
                    className="rounded-md border border-white/[0.07] bg-obsidian px-3 py-1.5 text-left text-xs text-marble-dim transition-colors hover:border-white/20 hover:text-marble"
                  >
                    {s}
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
