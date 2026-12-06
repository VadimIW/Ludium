import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs } from "@/components/ui/tabs";
import {
  Send,
  Sparkles,
  ChevronDown,
  ChevronRight,
  User,
  ArrowRight,
  CheckCircle,
  ScrollText,
  Brain,
  Wrench,
  Trash2,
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
    <div className="w-full overflow-hidden rounded-md border border-white/[0.08] bg-obsidian-light text-xs">
      <button
        type="button"
        onClick={() => setIsExpanded(!isExpanded)}
        className="flex w-full items-center justify-between px-3 py-2 text-left transition-colors hover:bg-white/[0.03]"
      >
        <div className="flex items-center gap-2 text-purple">
          <Brain className="h-3.5 w-3.5" />
          <span className="font-medium">Reasoning</span>
          {isStreaming && <span className="h-1.5 w-1.5 animate-ping rounded-full bg-purple" />}
        </div>
        <div className="flex items-center gap-1 text-stone">
          <span className="text-[11px]">{isExpanded ? 'Hide' : 'Show'}</span>
          {isExpanded ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
        </div>
      </button>

      {isExpanded && (
        <div className="whitespace-pre-wrap border-t border-white/[0.07] p-3 font-mono text-[11px] leading-relaxed text-marble-dim">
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
  const [contextTab, setContextTab] = useState("gdd");
  const chatScrollRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if ((location.state as { prompt?: string } | null)?.prompt) {
      navigate(location.pathname, { replace: true, state: null });
      inputRef.current?.focus();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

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
          setMessages([
            {
              id: "initial-greeting",
              project_id: currentProject.id,
              role: "Assistant",
              content: `I'm your design assistant for **${currentProject.name}**. I have read the Living GDD, art style guide, and asset registry. Tell me what you want to work on or pick a prompt below.`,
              created_at: new Date().toISOString(),
            },
          ]);
        }
      });
    }
  }, [currentProject, loadGdd]);

  useEffect(() => {
    if (chatScrollRef.current) {
      chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
    }
  }, [messages, isSending]);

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

  const contextTabs = [
    { id: "gdd", label: "GDD", count: sections.length },
    { id: "decisions", label: "Decisions", count: decisions.length },
    { id: "gaps", label: "Gaps", count: gaps.length },
  ];

  return (
    <div className="flex h-full overflow-hidden">
      {/* Left: Conversation */}
      <section className="flex min-w-0 flex-1 flex-col overflow-hidden bg-obsidian">
        <header className="flex h-14 shrink-0 items-center justify-between gap-4 border-b border-white/[0.07] px-6">
          <div className="flex min-w-0 items-center gap-2.5">
            <Sparkles className="h-4 w-4 shrink-0 text-gold" />
            <h1 className="truncate text-sm font-semibold text-marble">AI Design Assistant</h1>
          </div>

          <div className="hidden items-center gap-3 md:flex">
            <div className="flex items-center gap-2 rounded-md border border-white/[0.08] bg-obsidian-light px-2.5 py-1 text-xs text-marble-dim">
              <Cpu className="h-3.5 w-3.5 text-stone" />
              <span className="max-w-[200px] truncate">{modelLabel || "Model not configured"}</span>
              {gpuState && (
                <Badge variant={gpuState === "LlmActive" ? "online" : "draft"}>{gpuState}</Badge>
              )}
            </div>

            <details className="relative">
              <summary className="flex cursor-pointer list-none items-center gap-2 rounded-md border border-white/[0.08] bg-obsidian-light px-2.5 py-1 text-xs text-marble-dim transition-colors hover:border-white/20 hover:text-marble">
                <span>Context</span>
                <div className="h-1.5 w-14 overflow-hidden rounded-full bg-obsidian">
                  <div className="h-full rounded-full bg-gold" style={{ width: (memoryPct ?? 0) + "%" }} />
                </div>
                <span className="font-mono text-[11px] text-marble">
                  {kTokens(aiMemory?.total_used)} / {kTokens(aiMemory?.total_limit)}
                </span>
                <ChevronDown className="h-3 w-3 text-stone" />
              </summary>
              <dl className="panel absolute right-0 z-30 mt-2 w-60 space-y-1.5 p-3 text-xs shadow-xl">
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
                    <dd className="font-mono text-marble">{kTokens(amount)}</dd>
                  </div>
                ))}
              </dl>
            </details>
          </div>
        </header>

        <div ref={chatScrollRef} className="flex-1 overflow-y-auto px-6 py-6">
          <div className="mx-auto max-w-3xl space-y-6">
            {messages.map((msg, idx) => {
              const isAi = msg.role.toLowerCase() === "assistant";
              const { proposals, toolRuns } = messageExtras(msg.metadata);
              const isStreamingThis = isSending && idx === messages.length - 1 && isAi;
              return (
                <div key={msg.id || idx} className={cn("flex gap-3", !isAi && "flex-row-reverse")}>
                  <div
                    className={cn(
                      "grid h-7 w-7 shrink-0 place-items-center rounded-md border",
                      isAi
                        ? "border-gold/25 bg-gold/10 text-gold"
                        : "border-white/10 bg-obsidian-lighter text-marble-dim"
                    )}
                  >
                    {isAi ? <Sparkles className="h-3.5 w-3.5" /> : <User className="h-3.5 w-3.5" />}
                  </div>

                  <div className={cn("min-w-0 max-w-[85%] space-y-2.5", !isAi && "flex flex-col items-end")}>
                    {isAi && toolRuns.length > 0 && (
                      <ul className="space-y-1" aria-label="Actions taken">
                        {toolRuns.map((run, rIdx) => (
                          <li
                            key={rIdx}
                            className={cn(
                              "flex items-start gap-2 rounded-md border px-2.5 py-1.5 font-mono text-[11px]",
                              run.success
                                ? "border-laurel/25 bg-laurel/5 text-marble-dim"
                                : "border-crimson-light/30 bg-crimson/10 text-crimson-light"
                            )}
                          >
                            <Wrench className="mt-0.5 h-3 w-3 shrink-0 text-gold" />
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
                            <div className="pt-0.5 text-sm leading-relaxed text-marble/95">
                              {cleanContent ? (
                                <Markdown text={cleanContent} />
                              ) : (
                                <span className="flex items-center gap-2 text-marble-dim">
                                  <Loader2 className="h-3.5 w-3.5 animate-spin text-gold" /> Thinking…
                                </span>
                              )}
                              {isStreamingThis && cleanContent && (
                                <span className="ml-0.5 inline-block h-4 w-1.5 animate-pulse bg-gold align-middle" />
                              )}
                            </div>
                          )}
                        </>
                      );
                    })() : (
                      <div className="whitespace-pre-line rounded-lg border border-white/[0.08] bg-obsidian-lighter px-3.5 py-2.5 text-sm leading-relaxed text-marble">
                        {msg.content}
                      </div>
                    )}

                    {proposals.map((prop, pIdx) => {
                      const propKey = `${msg.id}-${pIdx}`;
                      const isApplied = appliedProposals[propKey];
                      return (
                        <div key={pIdx} className="panel w-full space-y-2 p-4">
                          <div className="flex items-center justify-between gap-3">
                            <div className="flex min-w-0 items-center gap-2">
                              <ScrollText className="h-3.5 w-3.5 shrink-0 text-gold" />
                              <span className="truncate text-xs font-semibold text-marble">
                                GDD update · {prop.section_title}
                              </span>
                            </div>
                            <Button
                              size="sm"
                              variant={isApplied ? "ghost" : "primary"}
                              disabled={isApplied}
                              onClick={() => handleApplyProposal(prop, propKey)}
                              className="h-7 px-2.5 text-xs"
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
                          {prop.reason && <p className="text-xs text-stone">{prop.reason}</p>}
                          <Markdown text={prop.content} className="text-xs leading-relaxed text-marble-dim" />
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Composer */}
        <div className="shrink-0 border-t border-white/[0.07] bg-obsidian px-6 py-4">
          <div className="mx-auto max-w-3xl space-y-3">
            {messages.length <= 1 && (
              <div className="flex flex-wrap gap-1.5">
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
                    className="rounded-md border border-white/[0.08] bg-obsidian-light px-2.5 py-1 text-xs text-marble-dim transition-colors hover:border-white/20 hover:text-marble disabled:opacity-40"
                  >
                    {sug}
                  </button>
                ))}
              </div>
            )}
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
                placeholder="Ask anything about your game design… (Enter to send, Shift+Enter for new line)"
                value={inputMessage}
                onChange={(e) => setInputMessage(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    handleSendMessage();
                  }
                }}
                disabled={isSending}
                className="field min-h-10 flex-1 resize-none py-2 leading-relaxed"
              />
              <Button
                type="submit"
                disabled={isSending || !inputMessage.trim()}
                className="h-10 w-10 shrink-0 px-0"
                aria-label="Send"
              >
                {isSending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
              </Button>
            </form>
          </div>
        </div>
      </section>

      {/* Right: Tabbed Project Context Panel */}
      <aside className="hidden w-[340px] shrink-0 flex-col border-l border-white/[0.07] bg-obsidian-light lg:flex xl:w-[380px]">
        <div className="flex h-14 shrink-0 items-center justify-between gap-2 border-b border-white/[0.07] px-4">
          <div className="min-w-0">
            <h2 className="truncate text-sm font-semibold text-marble">
              {gdd?.title || currentProject?.name || "Project context"}
            </h2>
            {gdd?.tagline && <p className="truncate text-[11px] text-stone">{gdd.tagline}</p>}
          </div>
          <Button variant="ghost" size="sm" onClick={() => navigate("/game-design")} className="shrink-0 text-xs">
            Open GDD <ArrowRight className="h-3.5 w-3.5" />
          </Button>
        </div>

        <Tabs tabs={contextTabs} activeTab={contextTab} onTabChange={setContextTab} className="px-3" />

        <div className="flex-1 overflow-y-auto p-4">
          {contextTab === "gdd" && (
            <div className="space-y-4">
              <dl className="grid grid-cols-2 gap-2 rounded-md border border-white/[0.07] bg-obsidian p-3 text-xs">
                {[
                  ["Genre", gdd?.genre],
                  ["Style", gdd?.style],
                  ["Engine", currentProject?.engine],
                  ["Stage", currentProject?.stage],
                ].map(([k, v]) => (
                  <div key={k} className="min-w-0">
                    <dt className="text-[11px] text-stone">{k}</dt>
                    <dd className="truncate font-medium text-marble">{v || "Not set"}</dd>
                  </div>
                ))}
              </dl>

              {sections.length === 0 ? (
                <p className="py-6 text-center text-xs text-stone">
                  No sections yet. Ask the assistant to propose a structure.
                </p>
              ) : (
                <div className="space-y-2">
                  {sections.map((sec) => (
                    <button
                      key={sec.id}
                      type="button"
                      onClick={() => navigate("/game-design")}
                      className="group w-full space-y-1 rounded-md border border-white/[0.07] bg-obsidian p-3 text-left transition-colors hover:border-white/20"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate text-xs font-medium text-marble group-hover:text-gold-light">
                          {sec.title}
                        </span>
                        <Badge
                          variant={
                            sec.status === "Approved"
                              ? "approved"
                              : sec.status === "Review"
                                ? "review"
                                : sec.status === "InProgress"
                                  ? "processing"
                                  : "draft"
                          }
                        >
                          {sec.status === "InProgress" ? "In progress" : sec.status}
                        </Badge>
                      </div>
                      <p className="line-clamp-2 text-xs leading-relaxed text-marble-dim">
                        {sec.content || "Not designed yet."}
                      </p>
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {contextTab === "decisions" && (
            <div className="space-y-2">
              {decisions.length === 0 ? (
                <p className="py-6 text-center text-xs text-stone">
                  Project decisions recorded by the assistant will appear here and stay in context.
                </p>
              ) : (
                [...decisions].reverse().map((decision) => (
                  <div key={decision.id} className="rounded-md border border-white/[0.07] bg-obsidian p-3 text-xs">
                    <div className="flex items-start justify-between gap-2">
                      <span className="font-medium text-marble">{decision.title}</span>
                      <button
                        type="button"
                        aria-label={"Forget decision " + decision.title}
                        title="Forget this decision"
                        className="rounded p-0.5 text-stone transition-colors hover:text-crimson-light"
                        onClick={() =>
                          api.memory
                            .deleteDecision(decision.id)
                            .then(() => setDecisions((previous) => previous.filter((item) => item.id !== decision.id)))
                            .catch(console.error)
                        }
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <p className="mt-1 leading-relaxed text-marble-dim">{decision.rationale}</p>
                    {decision.alternatives.length > 0 && (
                      <p className="mt-1.5 text-[11px] text-stone">
                        Alternatives: {decision.alternatives.join(", ")}
                      </p>
                    )}
                  </div>
                ))
              )}
            </div>
          )}

          {contextTab === "gaps" && (
            <div className="space-y-2">
              {gaps.length === 0 ? (
                <p className="py-6 text-center text-xs text-stone">
                  No open design gaps. Run an AI critique on the Game Design page anytime.
                </p>
              ) : (
                gaps.map((gap) => (
                  <div
                    key={gap.id}
                    className="flex items-center gap-2.5 rounded-md border border-white/[0.07] bg-obsidian px-3 py-2.5"
                  >
                    <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-crimson-light" />
                    <span className="min-w-0 flex-1 text-xs text-marble">{gap.title}</span>
                    <Button
                      variant="ghost"
                      size="sm"
                      disabled={isSending}
                      onClick={() => handleSendMessage(gap.prompt)}
                      className="h-7 shrink-0 px-2 text-xs text-gold-light"
                    >
                      Ask <ArrowRight className="h-3 w-3" />
                    </Button>
                  </div>
                ))
              )}
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
