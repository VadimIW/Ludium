import { useEffect, useState } from 'react';
import { Card } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Chip } from '@/components/ui/chip';
import { PageHeader, SectionHeading } from '@/components/roman/ornaments';
import { useGddStore } from '@/stores/gdd';
import { useProjectStore } from '@/stores/project';
import {
  Save,
  Plus,
  BookOpen,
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
        <div className="space-y-2 text-center">
          <BookOpen className="mx-auto h-6 w-6 animate-pulse text-gold" />
          <p className="text-xs">Loading Living Game Design Document…</p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-1 flex-col overflow-y-auto">
      <PageHeader
        sticky
        title={gdd.title || currentProject?.name || 'Game Design'}
        subtitle={gdd.tagline || gdd.description || 'Living Game Design Document synced with the AI assistant.'}
        meta={
          <div className="flex flex-wrap items-center gap-1.5">
            {gdd.genre && <Chip>{gdd.genre}</Chip>}
            {gdd.style && <Chip>{gdd.style}</Chip>}
            {currentProject && <Chip>{currentProject.engine}</Chip>}
            {currentProject && <Chip>{currentProject.stage}</Chip>}
          </div>
        }
        actions={
          <>
            <Button variant="secondary" size="sm" onClick={handleAddSection}>
              <Plus className="h-3.5 w-3.5" />
              Add section
            </Button>
            <Button variant="primary" size="sm" onClick={handleSave} disabled={isSaving}>
              <Save className="h-3.5 w-3.5" />
              {isSaving ? 'Saving…' : savedNotice ? 'Saved' : 'Save changes'}
            </Button>
          </>
        }
      />

      <div className="mx-auto w-full max-w-5xl space-y-6 p-6">
        {gdd.description && gdd.tagline && (
          <p className="panel px-5 py-3.5 text-sm leading-relaxed text-marble-dim">{gdd.description}</p>
        )}

        {/* Sections */}
        <div className="space-y-3">
          <SectionHeading
            title={`Chapters (${gdd.sections.length})`}
            subtitle="Fed directly into the AI assistant context"
          />

          {gdd.sections.map((section, sectionIdx) => {
            const isExpanded = expandedSections[section.id] !== false;
            const words = section.content.trim().split(/\s+/).filter(Boolean).length;
            return (
              <Card key={section.id} className="overflow-hidden">
                <button
                  type="button"
                  className="flex w-full items-center justify-between px-4 py-3 text-left transition-colors hover:bg-white/[0.02]"
                  onClick={() => toggleSection(section.id)}
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    {isExpanded ? (
                      <ChevronDown className="h-4 w-4 shrink-0 text-stone" />
                    ) : (
                      <ChevronRight className="h-4 w-4 shrink-0 text-stone" />
                    )}
                    <span className="font-mono text-xs text-stone">
                      {String(sectionIdx + 1).padStart(2, '0')}
                    </span>
                    <span className="truncate text-sm font-medium text-marble">{section.title}</span>
                  </div>
                  <div className="flex shrink-0 items-center gap-3">
                    <span className="hidden font-mono text-[11px] text-stone sm:inline">{words} words</span>
                    <Badge
                      variant={
                        section.status === 'Approved'
                          ? 'approved'
                          : section.status === 'Review'
                            ? 'review'
                            : section.status === 'InProgress'
                              ? 'processing'
                              : 'draft'
                      }
                    >
                      {section.status === 'InProgress' ? 'In progress' : section.status}
                    </Badge>
                  </div>
                </button>

                {isExpanded && (
                  <div className="border-t border-white/[0.06] px-4 pb-4 pt-3">
                    <textarea
                      rows={5}
                      value={section.content}
                      onChange={(e) => updateSectionContent(section.id, e.target.value)}
                      className="field min-h-28 resize-y leading-relaxed"
                      placeholder="Enter section specifications…"
                    />
                  </div>
                )}
              </Card>
            );
          })}
        </div>

        {/* AI Critic & Design Audit */}
        <Card className="space-y-5 p-5">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/[0.07] pb-4">
            <div className="space-y-0.5">
              <div className="flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-gold" />
                <h3 className="text-sm font-semibold text-marble">AI design audit</h3>
              </div>
              <p className="text-xs text-marble-dim">
                Checks for conflicting mechanics, missing assets, and scope risks.
              </p>
            </div>

            <div className="flex items-center gap-3">
              {auditReport && (
                <div className="flex items-center gap-2 rounded-md border border-white/[0.08] bg-obsidian px-3 py-1.5 text-xs">
                  <span className="text-marble-dim">Score</span>
                  <span
                    className={`font-mono font-semibold ${
                      auditReport.overall_score >= 80
                        ? 'text-laurel'
                        : auditReport.overall_score >= 60
                          ? 'text-gold-light'
                          : 'text-crimson-light'
                    }`}
                  >
                    {auditReport.overall_score}/100
                  </span>
                </div>
              )}
              <Button variant="secondary" size="sm" onClick={handleRunAudit} disabled={isAuditing}>
                <RefreshCw className={`h-3.5 w-3.5 ${isAuditing ? 'animate-spin' : ''}`} />
                {isAuditing ? 'Reviewing…' : 'Run AI critique'}
              </Button>
            </div>
          </div>

          {auditError && <p className="break-words font-mono text-xs text-crimson-light">{auditError}</p>}

          {auditReport && (
            <div className="space-y-5">
              <div className="rounded-md border border-white/[0.07] bg-obsidian p-3.5 text-xs leading-relaxed text-marble-dim">
                <span className="mr-2 font-medium text-marble">Summary:</span>
                {auditReport.summary}
              </div>

              <div className="space-y-2.5">
                <h4 className="flex items-center gap-1.5 text-xs font-semibold text-marble">
                  <AlertCircle className="h-3.5 w-3.5 text-gold" />
                  Design gaps ({auditReport.gaps.length})
                </h4>
                <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                  {auditReport.gaps.map((gap) => (
                    <div
                      key={gap.id}
                      className="space-y-2 rounded-md border border-white/[0.07] bg-obsidian p-3.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-medium text-marble">
                          {gap.title || gap.category || 'Design gap'}
                        </span>
                        <span
                          className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                            gap.severity === 'Critical' || gap.severity === 'High'
                              ? 'border-crimson-light/30 bg-crimson/15 text-crimson-light'
                              : gap.severity === 'Warning' || gap.severity === 'Medium'
                                ? 'border-gold/30 bg-gold/10 text-gold-light'
                                : 'border-white/10 bg-white/[0.04] text-marble-dim'
                          }`}
                        >
                          {gap.severity}
                        </span>
                      </div>
                      {gap.category && gap.title && (
                        <div className="font-mono text-[10px] text-stone">{gap.category}</div>
                      )}
                      <p className="text-xs leading-relaxed text-marble-dim">{gap.description}</p>
                      {gap.suggested_fix && (
                        <div className="rounded bg-obsidian-light px-2.5 py-2 text-[11px] text-marble-dim">
                          <span className="font-medium text-gold-light">Fix: </span>
                          {gap.suggested_fix}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>

              <div className="space-y-2.5">
                <h4 className="flex items-center gap-1.5 text-xs font-semibold text-marble">
                  <Box className="h-3.5 w-3.5 text-gold" />
                  Orphan entities ({auditReport.orphan_entities.length})
                  <span className="font-normal text-stone">Mentioned in GDD without 3D assets</span>
                </h4>
                {auditReport.orphan_entities.length === 0 ? (
                  <div className="flex items-center gap-2 rounded-md border border-laurel/25 bg-laurel/10 p-3 text-xs text-laurel">
                    <CheckCircle2 className="h-4 w-4" />
                    All identified entities have matching assets planned or generated.
                  </div>
                ) : (
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 md:grid-cols-3">
                    {auditReport.orphan_entities.map((ent) => (
                      <div
                        key={ent}
                        className="flex items-center justify-between gap-2 rounded-md border border-white/[0.07] bg-obsidian px-3 py-2"
                      >
                        <span className="truncate text-xs font-medium text-marble">{ent}</span>
                        <Button
                          size="sm"
                          variant="secondary"
                          disabled={creatingAssetFor === ent}
                          onClick={() => handleCreateOrphanAsset(ent)}
                          className="h-7 shrink-0 px-2 text-[11px]"
                        >
                          <Plus className="h-3 w-3" />
                          {creatingAssetFor === ent ? 'Creating…' : 'Add'}
                        </Button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {auditReport.balance_insights && auditReport.balance_insights.length > 0 && (
                <div className="space-y-2">
                  <h4 className="flex items-center gap-1.5 text-xs font-semibold text-marble">
                    <Lightbulb className="h-3.5 w-3.5 text-gold" />
                    Balance &amp; economy insights
                  </h4>
                  <div className="space-y-1.5">
                    {auditReport.balance_insights.map((insight, idx) => (
                      <div
                        key={idx}
                        className="flex items-start gap-2 rounded-md border border-white/[0.07] bg-obsidian px-3 py-2 text-xs text-marble-dim"
                      >
                        <span className="font-mono text-gold-light">#{idx + 1}</span>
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
