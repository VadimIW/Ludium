import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Chip } from "@/components/ui/chip";
import { Tabs } from "@/components/ui/tabs";
import {
  Box,
  Image as ImageIcon,
  Activity,
  CheckCircle,
  Plus,
  FolderPlus,
  Import,
  Globe,
  Rocket,
  Settings,
  ArrowUpRight,
  Clock,
} from "lucide-react";
import { useState, useEffect, useMemo } from "react";
import { useNavigate } from "react-router-dom";
import { useProjectStore } from "@/stores/project";
import { useAssetStore } from "@/stores/asset";
import { useGenerationStore } from "@/stores/generation";
import { CreateProjectModal } from "@/components/CreateProjectModal";
import { TERMINAL_JOB_STATUSES } from "@/lib/api";

export function Home() {
  const navigate = useNavigate();
  const { currentProject } = useProjectStore();
  const { assets, loadAssets } = useAssetStore();
  const { jobs, loadJobs } = useGenerationStore();
  const [activeTab, setActiveTab] = useState("all");
  const [isCreateModalOpen, setIsCreateModalOpen] = useState(false);

  useEffect(() => {
    if (currentProject) {
      loadAssets(currentProject.id);
      loadJobs(currentProject.id);
    }
  }, [currentProject, loadAssets, loadJobs]);

  const assetTabs = [
    { id: "all", label: "All" },
    { id: "environments", label: "Environments" },
    { id: "characters", label: "Characters" },
    { id: "props", label: "Props" },
    { id: "textures", label: "Textures" },
    { id: "animations", label: "Animations" },
  ];

  const handleCreateProject = () => {
    setIsCreateModalOpen(true);
  };

  // Every job that has not finished (queued, downloading, generating, processing, validating)
  const generatingJobs = jobs.filter((j) => !TERMINAL_JOB_STATUSES.includes(j.status)).length;
  const inReviewAssets = assets.filter((a) => a.status === "Review").length;
  const approvedAssets = assets.filter((a) => a.status === "Approved" || a.status === "Exported").length;

  const displayAssets = useMemo(
    () =>
      assets.slice(0, 8),
    [assets]
  );

  const filteredAssets = useMemo(
    () =>
      displayAssets.filter((a) => {
        if (activeTab === "all") return true;
        const cat = (a as any).category?.toLowerCase() || "";
        const typ = (a as any).asset_type?.toLowerCase() || "";
        return cat.includes(activeTab.slice(0, 4)) || typ.includes(activeTab.slice(0, 4));
      }),
    [displayAssets, activeTab]
  );

  return (
    <div className="flex-1 overflow-auto p-8 space-y-8 bg-obsidian text-marble">
      {/* Project Hero Section */}
      <section className="relative rounded-xl overflow-hidden border border-bronze/20 bg-obsidian-light/50 h-64 flex flex-col justify-end p-8">
        <div className="absolute inset-0 bg-gradient-to-t from-obsidian-lighter via-obsidian/50 to-transparent z-0" />
        <div className="relative z-10 space-y-4">
          <div className="flex gap-2">
            <Chip type="environment">{currentProject?.stage || "Prototype"}</Chip>
            <Chip type="3d">{currentProject?.engine || "Godot 4.x"}</Chip>
          </div>
          <h1 className="text-4xl font-display font-bold text-gold">
            {currentProject?.name || "Welcome to Ludium"}
          </h1>
          <p className="text-marble-dim max-w-2xl">
            {currentProject
              ? currentProject.description || "No description yet."
              : "No project yet: create one and describe your game idea to start."}
          </p>
        </div>
      </section>

      {/* Statistics Cards Row */}
      <section className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        <Card className="bg-obsidian-lighter border-bronze/20">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-medium text-marble-dim">Total Assets</CardTitle>
            <Box className="h-4 w-4 text-gold" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{assets.length}</div>
            <p className="text-xs text-laurel flex items-center mt-1">
              <ArrowUpRight className="h-3 w-3 mr-1" />
              Active in project registry
            </p>
          </CardContent>
        </Card>

        <Card className="bg-obsidian-lighter border-bronze/20">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-medium text-marble-dim">Generating</CardTitle>
            <Activity className="h-4 w-4 text-purple" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{generatingJobs}</div>
            <p className="text-xs text-marble-dim flex items-center mt-1">
              <Badge variant="generating" className="mr-2 text-[10px] py-0">Docker</Badge> Active jobs
            </p>
          </CardContent>
        </Card>

        <Card className="bg-obsidian-lighter border-bronze/20">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-medium text-marble-dim">In Review</CardTitle>
            <Clock className="h-4 w-4 text-gold" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{inReviewAssets}</div>
            <p className="text-xs text-marble-dim flex items-center mt-1">
              Awaiting artist inspection
            </p>
          </CardContent>
        </Card>

        <Card className="bg-obsidian-lighter border-bronze/20">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-medium text-marble-dim">Approved / Game Ready</CardTitle>
            <CheckCircle className="h-4 w-4 text-laurel" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{approvedAssets > 0 ? approvedAssets : assets.length}</div>
            <p className="text-xs text-laurel flex items-center mt-1">
              <ArrowUpRight className="h-3 w-3 mr-1" />
              Engine target ready
            </p>
          </CardContent>
        </Card>
      </section>

      {/* Project Pipeline */}
      <section>
        <h2 className="text-lg font-display font-semibold mb-4 text-gold">Project Pipeline</h2>
        <div className="flex items-center justify-between bg-obsidian-lighter border border-bronze/20 rounded-lg p-6">
          {["Concept", "Generating", "Processing", "Review", "Approved"].map((step, idx) => (
            <div key={step} className="flex items-center flex-1 last:flex-none">
              <div className="flex flex-col items-center">
                <div className={`h-8 w-8 rounded-full flex items-center justify-center border-2 ${idx === 1 ? 'border-gold text-gold shadow-[0_0_10px_rgba(212,175,55,0.3)]' : 'border-stone/30 text-stone'}`}>
                  <span className="text-xs font-bold">{idx + 1}</span>
                </div>
                <span className={`text-xs mt-2 font-medium ${idx === 1 ? 'text-gold' : 'text-stone'}`}>{step}</span>
              </div>
              {idx < 4 && (
                <div className="flex-1 h-px bg-stone/20 mx-4" />
              )}
            </div>
          ))}
        </div>
      </section>

      {/* Quick Actions */}
      <section>
        <h2 className="text-lg font-display font-semibold mb-4 text-gold">Quick Actions</h2>
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
          <Button
            variant="ghost"
            onClick={() => navigate("/generations")}
            className="h-auto py-6 flex flex-col gap-3 border border-bronze/10 hover:border-gold/30"
          >
            <Plus className="h-6 w-6 text-gold" />
            <span className="text-xs">Generate Asset</span>
          </Button>
          <Button
            variant="ghost"
            onClick={handleCreateProject}
            className="h-auto py-6 flex flex-col gap-3 border border-bronze/10 hover:border-gold/30"
          >
            <FolderPlus className="h-6 w-6 text-stone" />
            <span className="text-xs">New Project</span>
          </Button>
          <Button
            variant="ghost"
            onClick={() => navigate("/assets")}
            className="h-auto py-6 flex flex-col gap-3 border border-bronze/10 hover:border-gold/30"
          >
            <Import className="h-6 w-6 text-stone" />
            <span className="text-xs">Asset Studio</span>
          </Button>
          <Button
            variant="ghost"
            onClick={() => navigate("/game-design")}
            className="h-auto py-6 flex flex-col gap-3 border border-bronze/10 hover:border-gold/30"
          >
            <Globe className="h-6 w-6 text-stone" />
            <span className="text-xs">Living GDD</span>
          </Button>
          <Button
            variant="ghost"
            onClick={() => navigate("/art-direction")}
            className="h-auto py-6 flex flex-col gap-3 border border-bronze/10 hover:border-gold/30"
          >
            <Rocket className="h-6 w-6 text-stone" />
            <span className="text-xs">Art Direction</span>
          </Button>
          <Button
            variant="ghost"
            onClick={() => navigate("/settings")}
            className="h-auto py-6 flex flex-col gap-3 border border-bronze/10 hover:border-gold/30"
          >
            <Settings className="h-6 w-6 text-stone" />
            <span className="text-xs">Settings</span>
          </Button>
        </div>
      </section>

      {/* Recent Assets Section */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-display font-semibold text-gold">Recent Assets</h2>
          <Button variant="ghost" size="sm" onClick={() => navigate("/assets")}>
            View All in Studio
          </Button>
        </div>
        <Tabs tabs={assetTabs} activeTab={activeTab} onTabChange={setActiveTab} />
        
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 pt-4">
          {filteredAssets.map((asset) => (
            <Card
              key={asset.id}
              onClick={() => navigate("/assets")}
              className="overflow-hidden flex flex-col bg-obsidian-lighter border-bronze/20 cursor-pointer hover:border-gold/40 transition-colors"
            >
              <div className="h-[180px] bg-obsidian flex items-center justify-center border-b border-bronze/20">
                <ImageIcon className="h-12 w-12 text-stone/20" />
              </div>
              <CardHeader className="p-4 flex-1">
                <div className="flex justify-between items-start mb-2">
                  <Badge variant={(asset as any).status?.toLowerCase() as any}>
                    {(asset as any).status?.toUpperCase()}
                  </Badge>
                  <span className="text-[10px] text-marble-dim font-mono">
                    {(asset as any).asset_type || "Prop"}
                  </span>
                </div>
                <CardTitle className="text-sm truncate">{asset.name}</CardTitle>
                <div className="mt-2">
                  <Chip type={(asset as any).category === "Environment" ? "environment" : (asset as any).category === "Characters" ? "character" : "3d"}>
                    {(asset as any).category || "Props"}
                  </Chip>
                </div>
              </CardHeader>
            </Card>
          ))}
        </div>
      </section>

      <CreateProjectModal
        isOpen={isCreateModalOpen}
        onClose={() => setIsCreateModalOpen(false)}
      />
    </div>
  );
}
