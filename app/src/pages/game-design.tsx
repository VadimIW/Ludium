import { useEffect, useState } from 'react';
import { Card } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Chip } from '@/components/ui/chip';
import { PageHero, SectionHeading, Medallion } from '@/components/roman/ornaments';
import { toRoman } from '@/lib/roman';
import { useGddStore } from '@/stores/gdd';
import { useProjectStore } from '@/stores/project';
import {
  Save,
  Plus,
  BookOpen,
  Layers,
  ChevronDown,
  ChevronRight,
  Sparkles,
  RefreshCw,
  Box,
  CheckCircle2,
  AlertCircle,
  Lightbulb,
} from 'lucide-react';
import { api, type GddAuditReport } from '@/lib/api';

export default function GameDesign() {
  const currentProject = useProjectStore((s) => s.currentProject);
  const { gdd, isLoading, loadGdd, saveGdd, updateSectionContent } = useGddStore();
  const [expandedSections, setExpandedSections] = useState<Record<string, boolean>>({});
  const [isSaving, setIsSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState(false);

  const [auditReport, setAuditReport] = useState<GddAuditReport | null>(null);
  const [isAuditing, setIsAuditing] = useState(false);
  const [auditError, setAuditError] = useState<string | null>(null);
  const [creatingAssetFor, setCreatingAssetFor] = useState<string | null>(null);

  useEffect(() => {
    if (currentProject) {
      loadGdd(currentProject.id);
      setAuditReport(null);
      setAuditError(null);
    }
  }, [currentProject, loadGdd]);

  const handleRunAudit = async () => {
    if (!currentProject) return;
    setIsAuditing(true);
    setAuditError(null);
    try {
      const rep = await api.gdd.audit(currentProject.id);
      setAuditReport(rep);
    } catch (e: any) {
      setAuditError(e.message || String(e));
    } finally {
      setIsAuditing(false);
    }
  };

  const handleCreateOrphanAsset = async (name: string) => {
    if (!currentProject) return;
    setCreatingAssetFor(name);
    try {
      await api.assets.create({
        projectId: currentProject.id,
        name,
        assetType: 'Prop',
        category: 'Props',
      });
      // The entity now has an asset; drop it from the report without another LLM review
      setAuditReport((prev) =>
        prev ? { ...prev, orphan_entities: prev.orphan_entities.filter((o) => o !== name) } : prev
      );
    } catch (e: any) {
      setAuditError(`Failed to create asset "${name}": ${e.message || e}`);
    } finally {
      setCreatingAssetFor(null);
    }
  };

  const toggleSection = (id: string) => {
    setExpandedSections((prev) => ({
      ...prev,
      [id]: prev[id] === undefined ? false : !prev[id],
    }));
  };

  const handleSave = async () => {
    if (!gdd) return;
    setIsSaving(true);
    try {
      await saveGdd(gdd);
      setSavedNotice(true);
      setTimeout(() => setSavedNotice(false), 2500);
    } finally {
      setIsSaving(false);
    }
  };

  const handleAddSection = () => {
    if (!gdd) return;
    const newSec = {
      id: crypto.randomUUID?.() || `sec-${Date.now()}`,
      gdd_id: gdd.id,
      title: 'New Gameplay Section',
      content: 'Describe the mechanics, rules, and player dynamics here...',
      status: 'Draft' as const,
      order: gdd.sections.length + 1,
    };
    const updated = {
      ...gdd,
      sections: [...gdd.sections, newSec],
    };
    saveGdd(updated);
  };

  if (isLoading || !gdd) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-marble-dim">
        <div className="text-center space-y-2">
          <BookOpen className="h-8 w-8 text-gold animate-pulse mx-auto" />
          <p className="text-sm">Loading Living Game Design Document...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-auto">
     <div className="mx-auto max-w-[1300px] space-y-6 p-6">
      <PageHero
        eyebrow="Living Game Design Document"
        title={gdd.title || currentProject?.name || "Untitled game"}
        subtitle={gdd.tagline || gdd.description || "The single source of truth for your game, kept in sync with the AI assistant."}
        actions={
          <>
            <Button variant="primary" onClick={handleSave} disabled={isSaving}>
              <Save className="h-4 w-4" />
              {isSaving ? "Saving…" : savedNotice ? "Saved" : "Save changes"}
            </Button>
            <Button variant="secondary" onClick={handleAddSection}>
              <Plus className="h-4 w-4 text-gold" />
              Add section
            </Button>
          </>
        }
      >
        <div className="flex flex-wrap gap-2">
          {gdd.genre && <Chip>{gdd.genre}</Chip>}
          {gdd.style && <Chip>{gdd.style}</Chip>}
          {currentProject && <Chip>{currentProject.engine}</Chip>}
          {currentProject && <Chip>{currentProject.stage}</Chip>}
        </div>
      </PageHero>

      {gdd.description && gdd.tagline && (
        <p className="panel px-6 py-4 text-sm leading-relaxed text-marble/85">{gdd.description}</p>
      )}

      {/* Sections List */}
      <div className="space-y-4">
        <SectionHeading
          title={`Chapters (${gdd.sections.length})`}
          subtitle="Each section feeds the assistant's context"
          icon={<Layers className="h-4 w-4" />}
        />

        {gdd.sections.map((section, sectionIdx) => {
          const isExpanded = expandedSections[section.id] !== false;
          return (
            <Card
              key={section.id}
              className="overflow-hidden"
            >
              <div
                className="flex cursor-pointer items-center justify-between px-5 py-3.5 transition-colors hover:bg-white/[0.02]"
                onClick={() => toggleSection(section.id)}
              >
                <div className="flex items-center gap-3">
                  {isExpanded ? (
                    <ChevronDown className="h-4 w-4 text-gold" />
                  ) : (
                    <ChevronRight className="h-4 w-4 text-marble-dim" />
                  )}
                  <span className="grid h-8 min-w-8 place-items-center rounded-full border border-gold/40 px-1.5 font-display text-[11px] text-gold">
                    {toRoman(sectionIdx + 1)}
                  </span>
                  <span className="font-display text-base font-semibold text-marble">{section.title}</span>
                </div>
                <Badge variant={section.status === 'Approved' ? 'approved' : section.status === 'Review' ? 'review' : section.status === 'InProgress' ? 'processing' : 'draft'}>
                  {section.status === 'InProgress' ? 'In progress' : section.status}
                </Badge>
              </div>

              {isExpanded && (
                <div className="space-y-3 border-t border-gold/10 px-5 pb-4 pt-4">
                  <textarea
                    rows={4}
                    value={section.content}
                    onChange={(e) => updateSectionContent(section.id, e.target.value)}
                    className="field min-h-28 resize-y leading-relaxed"
                    placeholder="Enter section specifications..."
                  />
                  <div className="flex justify-between items-center text-xs text-marble-dim">
                    <span>{section.content.trim().split(/\s+/).filter(Boolean).length} words</span>
                    <span className="italic">Saved to the assistant&apos;s project context</span>
                  </div>
                </div>
              )}
            </Card>
          );
        })}
      </div>

      {/* Dynamic AI Critic & GDD Health Audit */}
      <Card className="corners space-y-6 p-6">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-bronze/20 pb-4">
          <div className="flex items-center gap-3">
            <Medallion tone="crimson"><Sparkles /></Medallion>
            <div>
              <div className="flex items-center gap-2">
                <h3 className="engraved text-sm text-marble">AI critic &amp; design audit</h3>
                <span className="text-xs px-2 py-0.5 rounded font-mono bg-obsidian border border-bronze/30 text-marble-dim">
                  Live Audit
                </span>
              </div>
              <p className="text-xs text-marble-dim mt-0.5">
                AI review: unexplored or conflicting mechanics, unused entities, missing assets, scope risks
              </p>
            </div>
          </div>

          <div className="flex items-center gap-4">
            {auditReport && (
              <div className="flex items-center gap-2 px-3 py-1.5 rounded bg-obsidian border border-bronze/30">
                <span className="text-xs text-marble-dim">Health Score:</span>
                <span className={`font-mono font-bold text-sm ${
                  auditReport.overall_score >= 80
                    ? 'text-laurel'
                    : auditReport.overall_score >= 60
                    ? 'text-gold'
                    : 'text-crimson'
                }`}>
                  {auditReport.overall_score}/100
                </span>
              </div>
            )}
            <Button
              variant="secondary"
              size="sm"
              onClick={handleRunAudit}
              disabled={isAuditing}
              className="gap-2 border-gold/40 text-gold hover:bg-gold/10"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${isAuditing ? 'animate-spin' : ''}`} />
              {isAuditing ? 'AI is reviewing...' : 'Run AI Critique'}
            </Button>
          </div>
        </div>

        {auditError && (
          <p className="text-xs text-crimson-light font-mono break-words">{auditError}</p>
        )}

        {auditReport && (
          <div className="space-y-6">
            {/* Audit Summary */}
            <div className="p-3.5 rounded bg-obsidian border border-bronze/20 text-xs text-marble-dim">
              <span className="font-semibold text-marble mr-2">Critic Summary:</span>
              {auditReport.summary}
            </div>

            {/* Design Gaps */}
            <div className="space-y-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-marble flex items-center gap-1.5">
                <AlertCircle className="w-3.5 h-3.5 text-gold" />
                Identified Design Gaps ({auditReport.gaps.length})
              </h4>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {auditReport.gaps.map((gap) => (
                  <div
                    key={gap.id}
                    className="p-3.5 bg-obsidian rounded border border-bronze/20 space-y-2 hover:border-bronze/40 transition-colors"
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-marble">{gap.title || gap.category || 'Design Gap'}</span>
                      <span className={`text-[10px] px-2 py-0.5 rounded font-mono font-bold ${
                        gap.severity === 'Critical' || gap.severity === 'High'
                          ? 'bg-crimson/20 text-crimson-light border border-crimson/40'
                          : gap.severity === 'Warning' || gap.severity === 'Medium'
                          ? 'bg-gold/20 text-gold border border-gold/40'
                          : 'bg-stone/20 text-stone border border-stone/40'
                      }`}>
                        {gap.severity.toUpperCase()}
                      </span>
                    </div>
                    {gap.category && gap.title && (
                      <div className="text-[10px] text-gold/80 font-mono uppercase tracking-wider">{gap.category}</div>
                    )}
                    <p className="text-xs text-marble-dim leading-relaxed">{gap.description}</p>
                    {gap.suggested_fix && (
                      <div className="p-2 rounded bg-obsidian-light border border-bronze/10 text-[11px] text-stone">
                        <span className="text-gold font-medium">Fix: </span>
                        {gap.suggested_fix}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>

            {/* Orphan Entities (Entities in GDD with no 3D Models) */}
            <div className="space-y-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-marble flex items-center gap-1.5">
                <Box className="w-3.5 h-3.5 text-gold" />
                Orphan GDD Entities ({auditReport.orphan_entities.length})
                <span className="text-[10px] text-marble-dim font-normal">Mentioned in GDD but missing 3D models</span>
              </h4>
              {auditReport.orphan_entities.length === 0 ? (
                <div className="p-3 rounded bg-obsidian border border-bronze/20 text-xs text-laurel flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4" />
                  All identified entities have corresponding 3D assets planned or generated.
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2.5">
                  {auditReport.orphan_entities.map((ent) => (
                    <div
                      key={ent}
                      className="p-3 rounded bg-obsidian border border-bronze/25 flex items-center justify-between gap-2"
                    >
                      <span className="text-xs font-medium text-marble truncate">{ent}</span>
                      <Button
                        size="sm"
                        variant="secondary"
                        disabled={creatingAssetFor === ent}
                        onClick={() => handleCreateOrphanAsset(ent)}
                        className="h-7 text-[11px] px-2.5 shrink-0 border-gold/40 text-gold hover:bg-gold/10"
                      >
                        <Plus className="w-3 h-3 mr-1" />
                        {creatingAssetFor === ent ? 'Creating...' : 'Create Asset'}
                      </Button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Balance Insights */}
            {auditReport.balance_insights && auditReport.balance_insights.length > 0 && (
              <div className="space-y-3">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-marble flex items-center gap-1.5">
                  <Lightbulb className="w-3.5 h-3.5 text-gold" />
                  Balance &amp; Economy Insights
                </h4>
                <div className="space-y-2">
                  {auditReport.balance_insights.map((insight, idx) => (
                    <div
                      key={idx}
                      className="p-2.5 rounded bg-obsidian border border-bronze/20 text-xs text-marble-dim flex items-start gap-2"
                    >
                      <span className="text-gold font-bold">#{idx + 1}</span>
                      <span>{insight}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </Card>
     </div>
    </div>
  );
}
