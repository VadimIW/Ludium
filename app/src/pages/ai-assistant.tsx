import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Send,
  Sparkles,
  ChevronDown,
  ChevronRight,
  User,
  AlertTriangle,
  ArrowRight,
  CheckCircle,
  ScrollText,
  Brain,
  Wrench,
  Trash2,
  Bookmark,
  Cpu,
  Loader2,
} from "lucide-react";
import { useState, useEffect, useRef } from "react";
import { useLocation, useNavigate } from "react-router-dom";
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
import { Markdown } from "@/components/Markdown";
import { Medallion, SectionHeading } from "@/components/roman/ornaments";
import { cn } from "@/lib/utils";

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
    <div className="w-full overflow-hidden rounded-sm border border-purple/30 bg-purple-deep/20 text-xs">
      <button
        type="button"
        onClick={() => setIsExpanded(!isExpanded)}
        className="flex w-full items-center justify-between px-3 py-2 text-left transition-colors hover:bg-purple-deep/30"
      >
        <div className="flex items-center gap-2 text-purple">
          <Brain className="w-3.5 h-3.5" />
          <span className="engraved text-[10px]">Reasoning</span>
          {isStreaming && (
            <span className="h-2 w-2 animate-ping rounded-full bg-purple" />
          )}
        </div>
        <div className="flex items-center gap-1.5 text-marble-dim">
          <span className="text-[10px] font-mono">{isExpanded ? 'Hide' : 'Expand'}</span>
          {isExpanded ? (
            <ChevronDown className="h-3.5 w-3.5 text-purple" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5" />
          )}
        </div>
      </button>

      {isExpanded && (
        <div className="whitespace-pre-wrap border-t border-purple/20 p-3 font-mono text-[11px] leading-relaxed text-marble-dim/90">
          {thinking}
        </div>
      )}
    </div>
  );
}

export function AIAssistant() {
  const currentProject = useProjectStore((s) => s.currentProject);
  const { gdd, loadGdd, saveGdd } = useGddStore();
  const location = useLocation();
  const navigate = useNavigate();

  const [messages, setMessages] = useState<ConversationMessage[]>([]);
  const [inputMessage, setInputMessage] = useState(
    () => (location.state as { prompt?: string } | null)?.prompt ?? ""
  );
  const [isSending, setIsSending] = useState(false);
  const [appliedProposals, setAppliedProposals] = useState<Record<string, boolean>>({});
  const [aiMemory, setAiMemory] = useState<AiMemoryUsage | null>(null);
  const [modelLabel, setModelLabel] = useState<string>("");
  const [gpuState, setGpuState] = useState<string>("");
  const [decisions, setDecisions] = useState<Decision[]>([]);
  const [critiqueGaps, setCritiqueGaps] = useState<DesignGap[]>([]);
  const chatScrollRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  // A prompt handed over from Home: keep it in the box (focused) and drop it from history
  useEffect(() => {
    if ((location.state as { prompt?: string } | null)?.prompt) {
      navigate(location.pathname, { replace: true, state: null });
      inputRef.current?.focus();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Which model answers (from Settings)
  useEffect(() => {
    api.settings
      .getAll()
      .then((s) => {
        const provider = s.llm_provider || "ollama";
        const label = provider === "llamacpp" ? "llama.cpp" : provider === "openai" ? "OpenAI-compatible" : "Ollama";
        setModelLabel(`${label} · ${s.llm_model || "default model"}`);
      })
      .catch(() => setModelLabel(""));
  }, []);

  // Load project GDD and conversation messages
  useEffect(() => {
    if (currentProject) {
      loadGdd(currentProject.id);
      api.runtime.getAiMemory(currentProject.id).then(setAiMemory).catch(() => setAiMemory(null));
      api.runtime.getGpuStatus().then((s) => setGpuState(s.state)).catch(() => setGpuState(""));
      api.memory.listDecisions(currentProject.id).then(setDecisions).catch(console.error);
      api.gdd.listGaps(currentProject.id).then(setCritiqueGaps).catch(console.error);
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
              content: `Ave! I am your design assistant for **${currentProject.name}**. I have read the Living GDD, the art style guide and the asset registry. Tell me about the game you want to make, or pick a question below, and I will help you shape it.`,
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

  // Grow the prompt box with its content (up to a limit)
  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [inputMessage]);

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

  const sections = [...(gdd?.sections ?? [])].sort((a, b) => a.order - b.order);
  const gaps = critiqueGaps.length > 0
    ? critiqueGaps.map((gap) => ({
        id: gap.id,
        title: gap.title,
        prompt: "Help me address this design gap: " + gap.title + ". " + gap.description,
      }))
    : sections.filter((section) => section.content.trim().length < 40).map((section) => ({
        id: section.id,
        title: section.title,
        prompt: "Help me design the " + section.title + " section of the GDD.",
      }));
  const memoryPct = aiMemory && aiMemory.total_limit > 0 ? Math.min(100, (aiMemory.total_used / aiMemory.total_limit) * 100) : null;

  return (
    <div className="flex h-full gap-5 overflow-hidden p-5">
      {/* Left: the conversation */}
      <section className="panel flex min-w-0 flex-[3] flex-col overflow-hidden">
        <header className="flex items-center gap-4 border-b border-gold/15 px-6 py-4">
          <Medallion tone="crimson"><Sparkles /></Medallion>
          <div className="min-w-0 flex-1">
            <h1 className="engraved text-base text-marble">AI Design Assistant</h1>
            <p className="text-sm text-marble-dim">Your creative partner: interviews, critiques and proposes GDD updates.</p>
          </div>
          <div className="hidden flex-col items-end gap-1.5 lg:flex">
            <div className="flex items-center gap-2 rounded-sm border border-bronze/30 bg-obsidian/60 px-2.5 py-1 text-xs text-marble">
              <Cpu className="h-3.5 w-3.5 text-gold" />
              {modelLabel || "Model not configured"}
              {gpuState && <Badge variant={gpuState === "LlmActive" ? "online" : "draft"}>{gpuState}</Badge>}
            </div>
            <details className="relative w-56">
              <summary className="flex cursor-pointer items-center gap-2 text-[10px] text-marble-dim hover:text-gold-light">
                <span className="engraved text-[8.5px]">Memory</span>
                <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-obsidian">
                  <div className="h-full rounded-full bg-gradient-to-r from-gold-dim to-gold-light" style={{ width: (memoryPct ?? 0) + "%" }} />
                </div>
                <span className="font-mono">{kTokens(aiMemory?.total_used)} / {kTokens(aiMemory?.total_limit)}</span>
                <ChevronDown className="h-3 w-3" />
              </summary>
              <dl className="panel absolute right-0 z-30 mt-2 w-64 space-y-1.5 rounded-sm p-3 text-xs">
                {([
                  ["Project / GDD", aiMemory?.project_tokens],
                  ["Code & scripts", aiMemory?.code_tokens],
                  ["Conversation", aiMemory?.conversation_tokens],
                  ["Retrieved context", aiMemory?.retrieved_tokens],
                  ["Errors & tools", aiMemory?.errors_tokens],
                  ["Output reserve", aiMemory?.output_reserve],
                ] as const).map(([label, amount]) => (
                  <div key={label} className="flex justify-between gap-2">
                    <dt className="text-marble-dim">{label}</dt>
                    <dd className="font-mono text-gold-light">{kTokens(amount)}</dd>
                  </div>
                ))}
              </dl>
            </details>
          </div>
        </header>

        <div ref={chatScrollRef} className="flex-1 space-y-6 overflow-y-auto px-6 py-6">
          {messages.map((msg, idx) => {
            const isAi = msg.role.toLowerCase() === "assistant";
            const { proposals, toolRuns } = messageExtras(msg.metadata);
            const isStreamingThis = isSending && idx === messages.length - 1 && isAi;
            return (
              <div key={msg.id || idx} className={cn("flex gap-3 animate-fade-up", !isAi && "flex-row-reverse")}>
                {isAi ? (
                  <Medallion size="sm" tone="crimson"><Sparkles /></Medallion>
                ) : (
                  <div className="grid h-9 w-9 shrink-0 place-items-center rounded-full border border-midnight/60 bg-midnight/20 text-[#c3cdf7]">
                    <User className="h-4 w-4" />
                  </div>
                )}
                <div className={cn("min-w-0 max-w-[85%] space-y-3", !isAi && "flex flex-col items-end")}>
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
                        {thinking && <ThinkingCard thinking={thinking} isStreaming={isThinkingOpen} />}
                        {(cleanContent || !thinking) && (
                          <div className="rounded-md rounded-tl-none border border-gold/15 bg-obsidian-raised/70 px-4 py-3 text-sm leading-relaxed text-marble/95 shadow-[inset_0_1px_0_rgba(241,217,138,0.05)]">
                            {cleanContent ? (
                              <Markdown text={cleanContent} />
                            ) : (
                              <span className="flex items-center gap-2 text-marble-dim">
                                <Loader2 className="h-3.5 w-3.5 animate-spin text-gold" /> Composing…
                              </span>
                            )}
                            {isStreamingThis && cleanContent && <span className="ml-0.5 inline-block h-4 w-1.5 animate-pulse bg-gold/70 align-middle" />}
                          </div>
                        )}
                      </>
                    );
                  })() : (
                    <div className="whitespace-pre-line rounded-md rounded-tr-none border border-crimson-light/25 bg-gradient-to-b from-crimson/25 to-burgundy/20 px-4 py-3 text-sm leading-relaxed text-marble">
                      {msg.content}
                    </div>
                  )}

                  {proposals.map((prop, pIdx) => {
                    const propKey = `${msg.id}-${pIdx}`;
                    const isApplied = appliedProposals[propKey];
                    return (
                      <div key={pIdx} className="panel corners w-full space-y-2 p-4">
                        <div className="flex items-center justify-between gap-3">
                          <div className="flex min-w-0 items-center gap-2">
                            <ScrollText className="h-4 w-4 shrink-0 text-gold" />
                            <span className="engraved truncate text-[11px] text-gold-light">GDD update · {prop.section_title}</span>
                          </div>
                          <Button
                            size="sm"
                            variant={isApplied ? "ghost" : "primary"}
                            disabled={isApplied}
                            onClick={() => handleApplyProposal(prop, propKey)}
                            className="h-7 px-3 text-[11px]"
                          >
                            {isApplied ? (
                              <>
                                <CheckCircle className="h-3.5 w-3.5 text-laurel" /> Applied
                              </>
                            ) : (
                              <>Apply to GDD <ArrowRight className="h-3.5 w-3.5" /></>
                            )}
                          </Button>
                        </div>
                        {prop.reason && <p className="text-[11px] italic text-marble-dim">{prop.reason}</p>}
                        <Markdown text={prop.content} className="text-xs leading-relaxed text-marble/85" />
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>

        <div className="space-y-3 border-t border-gold/15 bg-obsidian/40 px-6 py-4">
          <div className="flex flex-wrap gap-2">
            {[
              "What makes this game unique?",
              "Suggest a progression system",
              "Who are the main factions?",
              "Critique my core loop",
            ].map((sug) => (
              <button
                key={sug}
                type="button"
                disabled={isSending}
                onClick={() => handleSendMessage(sug)}
                className="rounded-full border border-bronze/30 bg-obsidian/60 px-3 py-1 text-xs text-marble/85 transition-colors hover:border-gold/50 hover:text-gold-light disabled:opacity-40"
              >
                {sug}
              </button>
            ))}
          </div>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleSendMessage();
            }}
            className="flex items-end gap-2"
          >
            <textarea
              ref={inputRef}
              rows={1}
              placeholder="Ask anything about your game design…  (Enter to send, Shift+Enter for a new line)"
              value={inputMessage}
              onChange={(e) => setInputMessage(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleSendMessage();
                }
              }}
              disabled={isSending}
              className="field min-h-11 flex-1 resize-none py-2.5 leading-relaxed"
            />
            <Button type="submit" disabled={isSending || !inputMessage.trim()} className="h-11 w-11 shrink-0 px-0" aria-label="Send">
              {isSending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
            </Button>
          </form>
        </div>
      </section>

      {/* Right: the Living GDD at a glance */}
      <aside className="hidden min-w-0 flex-[2] flex-col gap-5 overflow-y-auto lg:flex">
        <section className="panel corners space-y-4 p-5">
          <div className="flex items-start gap-4">
            <Medallion><ScrollText /></Medallion>
            <div className="min-w-0 flex-1">
              <h2 className="engraved text-sm text-marble">Living GDD</h2>
              <p className="text-xs text-marble-dim">Updated as you and the assistant agree on changes.</p>
            </div>
            <Button variant="secondary" size="sm" onClick={() => navigate("/game-design")}>
              Open <ArrowRight className="h-3.5 w-3.5" />
            </Button>
          </div>
          <div className="rule-gold" />
          <div>
            <h3 className="font-display text-2xl font-bold text-marble-metal">{gdd?.title || currentProject?.name || "Untitled game"}</h3>
            {gdd?.tagline && <p className="mt-1 italic text-marble/85">{gdd.tagline}</p>}
          </div>
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-xs">
            {[
              ["Genre", gdd?.genre],
              ["Style", gdd?.style],
              ["Engine", currentProject?.engine],
              ["Stage", currentProject?.stage],
            ].map(([k, v]) => (
              <div key={k} className="contents">
                <dt className="engraved pt-0.5 text-[9px] text-stone">{k}</dt>
                <dd className="text-marble">{v || <span className="text-marble-dim">Not set</span>}</dd>
              </div>
            ))}
          </dl>
        </section>

        <section className="panel space-y-3 p-5">
          <SectionHeading title={`Sections (${sections.length})`} />
          {sections.length === 0 ? (
            <p className="py-4 text-center text-sm text-marble-dim">No sections yet: ask the assistant to propose some.</p>
          ) : (
            <div className="grid gap-2.5 xl:grid-cols-2">
              {sections.map((sec) => (
                <button
                  key={sec.id}
                  onClick={() => navigate("/game-design")}
                  className="group space-y-1.5 rounded-sm border border-gold/12 bg-obsidian/50 p-3 text-left transition-colors hover:border-gold/45"
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="font-display text-sm font-semibold text-marble group-hover:text-gold-light">{sec.title}</span>
                    <Badge variant={sec.status === "Approved" ? "approved" : sec.status === "Review" ? "review" : sec.status === "InProgress" ? "processing" : "draft"}>
                      {sec.status === "InProgress" ? "In progress" : sec.status}
                    </Badge>
                  </div>
                  <p className="line-clamp-2 text-xs leading-relaxed text-marble-dim">{sec.content || "Not designed yet."}</p>
                </button>
              ))}
            </div>
          )}
        </section>

        <section className="panel space-y-3 p-5">
          <SectionHeading title="Decisions" icon={<Bookmark className="h-4 w-4 text-gold" />} />
          {decisions.length === 0 ? (
            <p className="text-sm text-marble-dim">The assistant records project decisions here and uses them in later conversations.</p>
          ) : (
            <ul className="space-y-2">
              {[...decisions].reverse().map((decision) => (
                <li key={decision.id} className="rounded-sm border border-bronze/20 bg-obsidian/50 px-3 py-2 text-xs">
                  <div className="flex items-start justify-between gap-2">
                    <span className="font-medium text-marble">{decision.title}</span>
                    <button
                      type="button"
                      aria-label={"Forget decision " + decision.title}
                      title="Forget this decision"
                      className="text-marble-dim hover:text-crimson-light"
                      onClick={() => api.memory.deleteDecision(decision.id)
                        .then(() => setDecisions((previous) => previous.filter((item) => item.id !== decision.id)))
                        .catch(console.error)}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  <p className="mt-1 text-marble-dim">{decision.rationale}</p>
                  {decision.alternatives.length > 0 && (
                    <p className="mt-1 text-stone">Alternatives considered: {decision.alternatives.join(", ")}</p>
                  )}
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="panel space-y-3 border-crimson-light/20 p-5">
          <SectionHeading
            title="Design gaps"
            icon={<AlertTriangle className="h-4 w-4 text-crimson-light" />}
            action={<Badge variant={gaps.length ? "failed" : "approved"}>{gaps.length}</Badge>}
          />
          {gaps.length === 0 ? (
            <p className="text-sm text-marble-dim">No gaps listed. Run a critique on the Game Design page for a review.</p>
          ) : (
            <ul className="space-y-2">
              {gaps.map((gap) => (
                <li key={gap.id} className="flex items-center gap-3 rounded-sm border border-bronze/20 bg-obsidian/50 px-3 py-2">
                  <span className="h-2 w-2 shrink-0 rounded-full bg-crimson-light" />
                  <span className="min-w-0 flex-1 text-xs text-marble">{gap.title}</span>
                  <Button
                    variant="ghost"
                    size="sm"
                    disabled={isSending}
                    onClick={() => handleSendMessage(gap.prompt)}
                    className="h-7 shrink-0 px-2 text-xs text-gold hover:text-gold-light"
                  >
                    Ask AI <ArrowRight className="h-3 w-3" />
                  </Button>
                </li>
              ))}
            </ul>
          )}
        </section>
      </aside>
    </div>
  );
}
