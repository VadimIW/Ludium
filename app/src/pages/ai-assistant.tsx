import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Chip } from "@/components/ui/chip";
import { Input } from "@/components/ui/input";
import { Tabs } from "@/components/ui/tabs";
import {
  Send,
  Sparkles,
  ChevronDown,
  ChevronRight,
  User,
  History,
  Download,
  AlertTriangle,
  ArrowRight,
  CheckCircle,
  RefreshCw,
  FileText,
  Database,
  Brain,
  Wrench,
  Trash2,
  Bookmark,
} from "lucide-react";
import { useState, useEffect, useRef } from "react";
import { useProjectStore } from "@/stores/project";
import { useGddStore } from "@/stores/gdd";
import {
  api,
  messageExtras,
  type ConversationMessage,
  type GddProposal,
  type AiMemoryUsage,
  type Decision,
  type DesignGap,
  type ToolRun,
} from "@/lib/api";

/** "38k" for 38 000 tokens; "—" when unknown */
function kTokens(n: number | undefined | null): string {
  if (n == null) return "—";
  return n >= 1000 ? `${Math.round(n / 1000)}k` : String(n);
}

function parseMessageContent(content: string): {
  thinking: string | null;
  isThinkingOpen: boolean;
  cleanContent: string;
} {
  const thinkStart = content.indexOf('<think>');
  if (thinkStart === -1) {
    return { thinking: null, isThinkingOpen: false, cleanContent: content };
  }

  const thinkEnd = content.indexOf('</think>');
  if (thinkEnd === -1) {
    const thinking = content.slice(thinkStart + 7).trim();
    return { thinking, isThinkingOpen: true, cleanContent: '' };
  }

  const thinking = content.slice(thinkStart + 7, thinkEnd).trim();
  const cleanContent = (content.slice(0, thinkStart) + content.slice(thinkEnd + 8)).trim();
  return { thinking, isThinkingOpen: false, cleanContent };
}

function ThinkingCard({ thinking, isStreaming }: { thinking: string; isStreaming: boolean }) {
  const [isExpanded, setIsExpanded] = useState(isStreaming);

  useEffect(() => {
    if (isStreaming) {
      setIsExpanded(true);
    }
  }, [isStreaming]);

  return (
    <div className="w-full bg-obsidian-light/60 border border-gold/30 rounded-md overflow-hidden text-xs">
      <button
        type="button"
        onClick={() => setIsExpanded(!isExpanded)}
        className="w-full px-3 py-2 flex items-center justify-between bg-obsidian/40 hover:bg-obsidian/70 transition-colors text-left"
      >
        <div className="flex items-center gap-2 text-gold">
          <Brain className="w-3.5 h-3.5" />
          <span className="font-semibold font-mono text-[11px] uppercase tracking-wider">
            Thinking Process (Qwen 3.5 Reasoning)
          </span>
          {isStreaming && (
            <span className="w-2 h-2 rounded-full bg-gold animate-ping" />
          )}
        </div>
        <div className="flex items-center gap-1.5 text-marble-dim">
          <span className="text-[10px] font-mono">{isExpanded ? 'Hide' : 'Expand'}</span>
          {isExpanded ? (
            <ChevronDown className="w-3.5 h-3.5 text-gold" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5" />
          )}
        </div>
      </button>

      {isExpanded && (
        <div className="p-3 border-t border-gold/20 font-mono text-[11px] text-marble-dim/90 whitespace-pre-wrap leading-relaxed bg-obsidian/20">
          {thinking}
        </div>
      )}
    </div>
  );
}

export function AIAssistant() {
  const currentProject = useProjectStore((s) => s.currentProject);
  const { gdd, loadGdd, saveGdd } = useGddStore();

  const [activeTab, setActiveTab] = useState("overview");
  const [messages, setMessages] = useState<ConversationMessage[]>([]);
  const [inputMessage, setInputMessage] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [appliedProposals, setAppliedProposals] = useState<Record<string, boolean>>({});
  const [aiMemory, setAiMemory] = useState<AiMemoryUsage | null>(null);
  const [showMemoryBreakdown, setShowMemoryBreakdown] = useState(false);
  const [gpuState, setGpuState] = useState<string>("LlmActive");
  const [decisions, setDecisions] = useState<Decision[]>([]);
  // Configured LLM, for the header (Settings)
  const [llmLabel, setLlmLabel] = useState<string>("");
  const [gaps, setGaps] = useState<DesignGap[]>([]);
  const chatScrollRef = useRef<HTMLDivElement>(null);

  // Load project GDD and conversation messages
  useEffect(() => {
    if (currentProject) {
      loadGdd(currentProject.id);
      api.runtime.getAiMemory(currentProject.id).then(setAiMemory).catch(console.error);
      api.runtime.getGpuStatus().then((s) => setGpuState(s.state)).catch(console.error);
      api.memory.listDecisions(currentProject.id).then(setDecisions).catch(console.error);
      api.gdd.listGaps(currentProject.id).then(setGaps).catch(console.error);
      api.settings
        .getAll()
        .then((s) => {
          const provider = s.llm_provider || "ollama";
          const model = s.llm_model || (provider === "ollama" ? "qwen3.5:9b" : "");
          const runtime =
            provider === "ollama" ? "Ollama" : provider === "llamacpp" ? "llama.cpp" : "OpenAI-compatible";
          setLlmLabel([model, runtime].filter(Boolean).join(" · "));
        })
        .catch(() => {});
      api.chat.listMessages(currentProject.id).then((msgs) => {
        if (msgs && msgs.length > 0) {
          setMessages(msgs);
        } else {
          // Starter greeting
          setMessages([
            {
              id: "initial-greeting",
              project_id: currentProject.id,
              role: "Assistant",
              content: `Greetings! I am your AI Design Assistant for **${currentProject.name}**. I've reviewed your current Living GDD. We have initial foundations, but can expand your core loop, factions, or art direction. What would you like to brainstorm today?`,
              created_at: new Date().toISOString(),
            },
          ]);
        }
      });
    }
  }, [currentProject, loadGdd]);

  // Scroll to bottom when new messages arrive
  useEffect(() => {
    if (chatScrollRef.current) {
      chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
    }
  }, [messages, isSending]);

  const handleSendMessage = async (textToSend?: string) => {
    const text = (textToSend || inputMessage).trim();
    if (!text || !currentProject || isSending) return;

    setInputMessage("");
    setIsSending(true);

    const tempUserMsg: ConversationMessage = {
      id: `user-${Date.now()}`,
      project_id: currentProject.id,
      role: "User",
      content: text,
      created_at: new Date().toISOString(),
    };

    const streamAiMsgId = `stream-${Date.now()}`;
    const initialAiMsg: ConversationMessage = {
      id: streamAiMsgId,
      project_id: currentProject.id,
      role: "Assistant",
      content: "",
      created_at: new Date().toISOString(),
    };

    setMessages((prev) => [...prev, tempUserMsg, initialAiMsg]);

    let accumulated = "";
    const liveRuns: ToolRun[] = [];
    try {
      const res = await api.chat.sendStream({
        projectId: currentProject.id,
        message: text,
        onTool: (run) => {
          liveRuns.push(run);
          setMessages((prev) =>
            prev.map((m) =>
              m.id === streamAiMsgId ? { ...m, metadata: { tool_runs: [...liveRuns] } } : m
            )
          );
        },
        onToken: (token) => {
          accumulated += token;
          setMessages((prev) =>
            prev.map((m) =>
              m.id === streamAiMsgId ? { ...m, content: accumulated } : m
            )
          );
        },
      });

      const assistantMsg: ConversationMessage = {
        ...res.assistant_message,
        content: accumulated || res.assistant_message.content,
        metadata:
          res.assistant_message.metadata ||
          (res.proposals && res.proposals.length > 0 ? res.proposals : undefined),
      };

      setMessages((prev) => [
        ...prev.filter((m) => m.id !== streamAiMsgId),
        assistantMsg,
      ]);
      // Tools may have recorded decisions or changed the project
      if ((res.tool_runs ?? []).length > 0) {
        api.memory.listDecisions(currentProject.id).then(setDecisions).catch(console.error);
      }
    } catch (err: any) {
      setInputMessage(text);
      const errorMsg: ConversationMessage = {
        id: `err-${Date.now()}`,
        project_id: currentProject.id,
        role: "Assistant",
        content: `Error contacting AI engine: ${err.message || err}`,
        created_at: new Date().toISOString(),
      };
      // The backend saves nothing when no LLM answers, so drop the optimistic user message too
      setMessages((prev) => [
        ...prev.filter((m) => m.id !== streamAiMsgId && m.id !== tempUserMsg.id),
        errorMsg,
      ]);
    } finally {
      setIsSending(false);
    }
  };

  const handleApplyProposal = async (proposal: GddProposal, propKey: string) => {
    if (!gdd || !currentProject) return;

    // Find section or create new
    let sectionFound = false;
    const updatedSections = gdd.sections.map((sec) => {
      if (sec.title.toLowerCase() === proposal.section_title.toLowerCase()) {
        sectionFound = true;
        return {
          ...sec,
          content: `${sec.content}\n\n${proposal.content}`.trim(),
          status: (proposal.status as any) || sec.status,
        };
      }
      return sec;
    });

    if (!sectionFound) {
      updatedSections.push({
        id: crypto.randomUUID?.() || `sec-${Date.now()}`,
        gdd_id: gdd.id,
        title: proposal.section_title,
        content: proposal.content,
        status: (proposal.status as any) || "InProgress",
        order: updatedSections.length + 1,
      });
    }

    const updatedGdd = {
      ...gdd,
      sections: updatedSections,
    };

    try {
      await saveGdd(updatedGdd);
      setAppliedProposals((prev) => ({ ...prev, [propKey]: true }));
    } catch (err) {
      console.error("Failed to update GDD:", err);
    }
  };

  const gddTabs = [
    { id: "overview", label: "Overview" },
    { id: "core", label: "Core Loop" },
    { id: "world", label: "World" },
    { id: "characters", label: "Characters" },
    { id: "systems", label: "Systems" },
    { id: "art", label: "Art Direction" },
  ];

  return (
    <div className="flex h-full overflow-hidden bg-obsidian text-marble">
      {/* Left Panel - AI Chat */}
      <div className="flex flex-col w-[60%] border-r border-bronze/20">
        <header className="p-6 border-b border-bronze/20 flex items-center justify-between bg-obsidian-lighter">
          <div>
            <h1 className="text-xl font-display font-bold text-gold flex items-center gap-2">
              <Sparkles className="h-5 w-5" />
              AI DESIGN ASSISTANT
            </h1>
            <p className="text-sm text-marble-dim">{llmLabel || "Local LLM"}</p>
          </div>
          <div className="flex items-center gap-3">
            {/* AI Memory Widget (Section 45) */}
            <div className="relative">
              <button
                type="button"
                onClick={() => setShowMemoryBreakdown(!showMemoryBreakdown)}
                className="flex items-center gap-2 px-3 py-1.5 border border-bronze/30 rounded-md bg-obsidian-light text-xs font-mono hover:border-gold/50 transition-colors"
              >
                <Database className="h-3.5 w-3.5 text-gold" />
                <span>
                  AI Memory: {kTokens(aiMemory?.total_used)} / {kTokens(aiMemory?.total_limit)}
                </span>
                <ChevronDown className="h-3.5 w-3.5 text-marble-dim" />
              </button>

              {/* Memory Breakdown Popover */}
              {showMemoryBreakdown && (
                <div className="absolute right-0 top-full mt-2 w-72 p-4 bg-obsidian border border-gold/40 rounded-lg shadow-xl z-50 text-xs font-mono space-y-2">
                  <div className="flex justify-between font-bold text-gold border-b border-bronze/20 pb-1">
                    <span>Context Budget</span>
                    <span>{aiMemory ? `${aiMemory.total_limit.toLocaleString()} max` : "—"}</span>
                  </div>
                  <div className="space-y-1.5 text-marble-dim">
                    <div className="flex justify-between">
                      <span>Project / GDD:</span>
                      <span className="text-marble">{kTokens(aiMemory?.project_tokens)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span>Code &amp; Scripts:</span>
                      <span className="text-marble">{kTokens(aiMemory?.code_tokens)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span>Conversation:</span>
                      <span className="text-marble">{kTokens(aiMemory?.conversation_tokens)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span>Retrieved Context:</span>
                      <span className="text-marble">{kTokens(aiMemory?.retrieved_tokens)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span>Errors &amp; Tools:</span>
                      <span className="text-marble">{kTokens(aiMemory?.errors_tokens)}</span>
                    </div>
                    <div className="flex justify-between border-t border-bronze/20 pt-1 text-gold">
                      <span>Output Reserve:</span>
                      <span>{kTokens(aiMemory?.output_reserve)}</span>
                    </div>
                  </div>
                </div>
              )}
            </div>

            <div className="flex items-center gap-2 px-3 py-1.5 border border-bronze/30 rounded-md bg-obsidian-light text-xs font-mono">
              <span className="text-gold font-medium">{llmLabel.split(" · ")[0] || "LLM"}</span>
              <Badge variant="online">{gpuState.toUpperCase()}</Badge>
            </div>
          </div>
        </header>

        {/* Chat History List */}
        <div ref={chatScrollRef} className="flex-1 overflow-y-auto p-6 space-y-6">
          {messages.map((msg, idx) => {
            const isAi = msg.role.toLowerCase() === "assistant";
            const { proposals, toolRuns } = messageExtras(msg.metadata);

            return (
              <div
                key={msg.id || idx}
                className={`flex gap-4 ${isAi ? "" : "flex-row-reverse"}`}
              >
                <div
                  className={`h-8 w-8 rounded-full flex items-center justify-center shrink-0 ${
                    isAi
                      ? "bg-gold/20 text-gold"
                      : "bg-obsidian-lighter border border-bronze/30 text-stone"
                  }`}
                >
                  {isAi ? <Sparkles className="h-4 w-4" /> : <User className="h-4 w-4" />}
                </div>

                <div className={`space-y-3 max-w-[85%] ${isAi ? "" : "flex flex-col items-end"}`}>
                  {isAi && toolRuns.length > 0 && (
                    <ul className="space-y-1" aria-label="Actions taken">
                      {toolRuns.map((run, rIdx) => (
                        <li
                          key={rIdx}
                          className={`flex items-start gap-2 text-xs font-mono px-2.5 py-1.5 rounded border ${
                            run.success ? "border-laurel/40 text-marble" : "border-crimson/40 text-crimson"
                          }`}
                        >
                          <Wrench className="h-3.5 w-3.5 mt-0.5 shrink-0 text-gold" />
                          <span>{run.summary}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                  {isAi ? (() => {
                    const { thinking, isThinkingOpen, cleanContent } = parseMessageContent(msg.content);
                    return (
                      <>
                        {thinking && (
                          <ThinkingCard thinking={thinking} isStreaming={isThinkingOpen} />
                        )}
                        {(cleanContent || !thinking) && (
                          <div
                            className="p-4 rounded-lg text-sm leading-relaxed whitespace-pre-line border bg-obsidian-light rounded-tl-none border-bronze/10 text-marble"
                          >
                            {cleanContent || (isSending ? "..." : "")}
                          </div>
                        )}
                      </>
                    );
                  })() : (
                    <div
                      className="p-4 rounded-lg text-sm leading-relaxed whitespace-pre-line border bg-obsidian-lighter rounded-tr-none border-bronze/20 text-marble"
                    >
                      {msg.content}
                    </div>
                  )}

                  {/* Proposal Action Cards */}
                  {proposals.map((prop, pIdx) => {
                    const propKey = `${msg.id}-${pIdx}`;
                    const isApplied = appliedProposals[propKey];

                    return (
                      <div
                        key={pIdx}
                        className="w-full bg-obsidian p-3.5 rounded border border-gold/40 text-xs font-mono space-y-2 shadow-sm"
                      >
                        <div className="flex items-center justify-between">
                          <span className="text-gold font-semibold uppercase tracking-wider">
                            Proposed GDD Update: {prop.section_title}
                          </span>
                          <Button
                            size="sm"
                            variant={isApplied ? "ghost" : "primary"}
                            disabled={isApplied}
                            onClick={() => handleApplyProposal(prop, propKey)}
                            className="h-6 text-[11px] px-2"
                          >
                            {isApplied ? (
                              <>
                                <CheckCircle className="h-3 w-3 mr-1 text-laurel" />
                                Applied
                              </>
                            ) : (
                              "Apply to GDD"
                            )}
                          </Button>
                        </div>
                        <p className="text-stone text-[11px]">{prop.content}</p>
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })}

          {isSending && (
            <div className="flex gap-4">
              <div className="h-8 w-8 rounded-full bg-gold/20 flex items-center justify-center shrink-0">
                <Sparkles className="h-4 w-4 text-gold animate-spin" />
              </div>
              <div className="bg-obsidian-light p-3.5 rounded-lg rounded-tl-none border border-bronze/10 text-xs text-marble-dim flex items-center gap-2">
                <RefreshCw className="h-3 w-3 animate-spin text-gold" />
                <span>Designing systems &amp; structuring GDD response...</span>
              </div>
            </div>
          )}
        </div>

        {/* Input Bar */}
        <div className="p-6 border-t border-bronze/20 bg-obsidian-lighter">
          <div className="flex flex-wrap gap-2 mb-4">
            <span className="text-xs text-marble-dim mr-1 self-center">Suggestions:</span>
            {[
              "What are the main factions?",
              "Suggest progression ideas",
              "Define weapon combat weights",
              "Help define art style",
            ].map((sug) => (
              <Chip
                key={sug}
                type="ui"
                onClick={() => handleSendMessage(sug)}
                className="cursor-pointer hover:bg-bronze/30 transition-colors"
              >
                {sug}
              </Chip>
            ))}
          </div>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleSendMessage();
            }}
            className="relative"
          >
            <Input
              placeholder="Ask anything about your game design (e.g. classless skills, combat poise)..."
              value={inputMessage}
              onChange={(e) => setInputMessage(e.target.value)}
              disabled={isSending}
              className="pr-12 bg-obsidian border-bronze/30 focus-visible:ring-gold"
            />
            <Button
              type="submit"
              size="sm"
              disabled={isSending || !inputMessage.trim()}
              className="absolute right-1 top-1 h-8 w-8 p-0"
            >
              <Send className="h-4 w-4" />
            </Button>
          </form>
        </div>
      </div>

      {/* Right Panel - Living GDD Preview */}
      <div className="flex flex-col w-[40%] bg-obsidian-light/30">
        <header className="p-6 border-b border-bronze/20 flex items-center justify-between bg-obsidian-lighter">
          <h2 className="text-lg font-display font-bold text-marble">LIVING GDD</h2>
          <div className="flex gap-2">
            <Button variant="ghost" size="sm" className="h-8">
              <History className="h-4 w-4 mr-2" />
              History
            </Button>
            <Button variant="secondary" size="sm" className="h-8">
              <Download className="h-4 w-4 mr-2" />
              Export
            </Button>
          </div>
        </header>

        <div className="px-6 pt-4 border-b border-bronze/20">
          <Tabs tabs={gddTabs} activeTab={activeTab} onTabChange={setActiveTab} />
        </div>

        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          <Card className="bg-obsidian border-bronze/30">
            <CardHeader className="pb-3">
              <CardTitle className="text-xl text-gold">
                {gdd?.title || currentProject?.name || "Game Design Document"}
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <p className="text-sm text-marble-dim">
                {gdd?.description ||
                  currentProject?.description ||
                  "Living GDD for the current project. Updated continuously via AI interview sessions."}
              </p>
              <div className="flex flex-wrap gap-2">
                {gdd?.genre && <Badge variant="draft">{gdd.genre}</Badge>}
                {gdd?.style && <Badge variant="draft">{gdd.style}</Badge>}
                <Badge variant="processing">{currentProject?.engine || "Godot"}</Badge>
                <Badge variant="online">{currentProject?.stage || "Prototype"}</Badge>
              </div>
            </CardContent>
          </Card>

          <div className="space-y-4">
            <h3 className="text-sm font-semibold text-marble-dim uppercase tracking-wider">
              Document Sections ({gdd?.sections?.length || 0})
            </h3>

            {gdd?.sections && gdd.sections.length > 0 ? (
              gdd.sections.map((sec) => (
                <Card
                  key={sec.id}
                  className="hover:border-gold/40 cursor-pointer transition-colors bg-obsidian-lighter"
                >
                  <CardContent className="p-4 space-y-2">
                    <div className="flex justify-between items-start">
                      <h4 className="font-display font-semibold text-marble flex items-center gap-2">
                        <FileText className="h-4 w-4 text-gold" />
                        {sec.title}
                      </h4>
                      <Badge variant={sec.status === "Approved" ? "online" : "draft"}>
                        {sec.status}
                      </Badge>
                    </div>
                    <p className="text-xs text-marble-dim line-clamp-3 leading-relaxed">
                      {sec.content}
                    </p>
                  </CardContent>
                </Card>
              ))
            ) : (
              <div className="text-center p-6 border border-bronze/20 rounded bg-obsidian text-stone text-xs">
                No sections yet. Ask the AI assistant to brainstorm and propose sections!
              </div>
            )}
          </div>
        </div>

        {/* Project memory: decisions the assistant keeps in mind */}
        <div className="p-6 border-t border-bronze/20 bg-obsidian-lighter space-y-5 max-h-[45%] overflow-y-auto">
          <section className="space-y-2">
            <div className="flex items-center gap-2">
              <Bookmark className="h-4 w-4 text-gold" />
              <h3 className="text-sm font-semibold text-gold">Decisions</h3>
              <span className="ml-auto text-[11px] text-marble-dim">{decisions.length} remembered</span>
            </div>
            {decisions.length === 0 ? (
              <p className="text-xs text-marble-dim">
                None yet. When you settle a design question, the assistant records it here and keeps it in mind in every conversation.
              </p>
            ) : (
              <ul className="space-y-1.5">
                {[...decisions].reverse().map((d) => (
                  <li key={d.id} className="group bg-obsidian p-2.5 rounded border border-bronze/10 text-xs">
                    <div className="flex items-start justify-between gap-2">
                      <span className="font-semibold text-marble">{d.title}</span>
                      <button
                        type="button"
                        title="Forget this decision"
                        aria-label={`Forget decision ${d.title}`}
                        onClick={() =>
                          api.memory
                            .deleteDecision(d.id)
                            .then(() => setDecisions((prev) => prev.filter((x) => x.id !== d.id)))
                            .catch(console.error)
                        }
                        className="opacity-0 group-hover:opacity-100 focus:opacity-100 text-marble-dim hover:text-crimson"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <p className="text-marble-dim mt-0.5">{d.rationale}</p>
                    {d.alternatives.length > 0 && (
                      <p className="text-stone mt-0.5">Rejected: {d.alternatives.join(", ")}</p>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </section>

          <section className="space-y-2">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 text-gold" />
              <h3 className="text-sm font-semibold text-gold">Design Gaps</h3>
              <span className="ml-auto text-[11px] text-marble-dim">from the last critique</span>
            </div>
            {gaps.length === 0 ? (
              <p className="text-xs text-marble-dim">
                No critique yet. Run one on the Game Design page to list what the design still lacks.
              </p>
            ) : (
              gaps.map((gap) => (
                <div
                  key={gap.id}
                  className="flex items-center justify-between gap-2 bg-obsidian p-3 rounded border border-bronze/10"
                >
                  <span className="text-xs text-marble">{gap.title}</span>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => handleSendMessage(`Let's work on this gap: ${gap.title}. ${gap.description}`)}
                    className="h-6 text-xs text-gold px-2 shrink-0"
                  >
                    Ask AI <ArrowRight className="h-3 w-3 ml-1" />
                  </Button>
                </div>
              ))
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
