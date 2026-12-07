import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Maximize2, Send, Sparkles, Wrench, X } from "lucide-react";
import { api, messageExtras, type ConversationMessage, type ToolRun } from "@/lib/api";
import { useProjectStore } from "@/stores/project";
import { useAssetStore } from "@/stores/asset";
import { useGenerationStore } from "@/stores/generation";
import { useChatDrawer } from "@/stores/chatDrawer";
import { Markdown } from "@/components/Markdown";

const SHOWN_MESSAGES = 30;

/** Answer text without the model's <think> block */
function visibleText(content: string): string {
  return content.replace(/<think>[\s\S]*?(<\/think>|$)/g, "").trim();
}

/**
 * The design assistant docked at the right of every page (PRD §38): same conversation, memory
 * and tools as the AI Assistant page, in a compact form. GDD proposals are applied on that page.
 */
export function ChatDrawer() {
  const currentProject = useProjectStore((s) => s.currentProject);
  const loadAssets = useAssetStore((s) => s.loadAssets);
  const loadJobs = useGenerationStore((s) => s.loadJobs);
  const close = useChatDrawer((s) => s.close);
  const navigate = useNavigate();
  const [messages, setMessages] = useState<ConversationMessage[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setMessages([]);
    if (!currentProject) return;
    api.chat
      .listMessages(currentProject.id)
      .then((m) => setMessages(m.slice(-SHOWN_MESSAGES)))
      .catch((e) => setError(String(e)));
  }, [currentProject]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight });
  }, [messages]);

  const send = async () => {
    const text = input.trim();
    if (!text || !currentProject || sending) return;
    setInput("");
    setSending(true);
    setError(null);
    const streamId = `drawer-${Date.now()}`;
    const now = new Date().toISOString();
    setMessages((prev) => [
      ...prev,
      { id: `${streamId}-u`, project_id: currentProject.id, role: "User", content: text, created_at: now },
      { id: streamId, project_id: currentProject.id, role: "Assistant", content: "", created_at: now },
    ]);
    let answer = "";
    const runs: ToolRun[] = [];
    const update = (patch: Partial<ConversationMessage>) =>
      setMessages((prev) => prev.map((m) => (m.id === streamId ? { ...m, ...patch } : m)));
    try {
      const res = await api.chat.sendStream({
        projectId: currentProject.id,
        message: text,
        onToken: (token) => {
          answer += token;
          update({ content: answer });
        },
        onTool: (run) => {
          runs.push(run);
          update({ metadata: { tool_runs: [...runs] } });
        },
      });
      setMessages((prev) => [
        ...prev.filter((m) => m.id !== streamId && m.id !== `${streamId}-u`),
        res.user_message,
        res.assistant_message,
      ]);
      // The assistant may have created assets or started jobs: refresh what the page shows
      if ((res.tool_runs ?? []).length > 0) {
        loadAssets(currentProject.id);
        loadJobs(currentProject.id);
      }
    } catch (e: any) {
      setInput(text);
      setMessages((prev) => prev.filter((m) => m.id !== streamId && m.id !== `${streamId}-u`));
      setError(e.message || String(e));
    } finally {
      setSending(false);
    }
  };

  return (
    <aside
      className="flex w-80 max-w-full shrink-0 flex-col border-l border-white/[0.07] bg-obsidian-light xl:w-96"
      aria-label="AI design assistant"
    >
      <div className="flex h-12 shrink-0 items-center justify-between border-b border-white/[0.07] px-4">
        <span className="flex items-center gap-2 text-xs font-semibold text-marble">
          <Sparkles className="h-3.5 w-3.5 text-gold" /> Ask AI
        </span>
        <span className="flex items-center gap-1">
          <button
            type="button"
            title="Open full assistant"
            aria-label="Open the full assistant"
            onClick={() => navigate("/ai-assistant")}
            className="rounded p-1.5 text-marble-dim transition-colors hover:bg-white/[0.06] hover:text-marble"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            title="Close"
            aria-label="Close the assistant panel"
            onClick={close}
            className="rounded p-1.5 text-marble-dim transition-colors hover:bg-white/[0.06] hover:text-marble"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </span>
      </div>

      <div ref={scrollRef} className="flex-1 space-y-3 overflow-y-auto p-4">
        {!currentProject && <p className="text-xs text-marble-dim">Open a project to talk about it.</p>}
        {currentProject && messages.length === 0 && (
          <p className="text-xs leading-relaxed text-marble-dim">
            Ask about the design, or ask the assistant to plan, create or inspect assets for {currentProject.name}.
          </p>
        )}
        {messages.map((m) => {
          const ai = m.role === "Assistant";
          const { proposals, toolRuns } = messageExtras(m.metadata);
          const text = ai ? visibleText(m.content) : m.content;
          return (
            <div key={m.id} className={`space-y-1.5 ${ai ? "" : "flex flex-col items-end"}`}>
              {toolRuns.map((run, i) => (
                <div
                  key={i}
                  className={`flex items-start gap-1.5 rounded-md border px-2.5 py-1.5 font-mono text-[11px] ${
                    run.success
                      ? "border-laurel/25 bg-laurel/5 text-marble-dim"
                      : "border-crimson-light/30 bg-crimson/10 text-crimson-light"
                  }`}
                >
                  <Wrench className="mt-0.5 h-3 w-3 shrink-0 text-gold" />
                  <span>{run.summary}</span>
                </div>
              ))}
              {(text || (ai && sending)) && (
                <div
                  className={`max-w-[95%] rounded-lg px-3 py-2 text-[13px] leading-relaxed ${
                    ai
                      ? "bg-obsidian text-marble/95 border border-white/[0.06]"
                      : "bg-obsidian-raised text-marble whitespace-pre-line"
                  }`}
                >
                  {ai ? (
                    text ? <Markdown text={text} /> : <span className="text-marble-dim">…</span>
                  ) : (
                    text
                  )}
                </div>
              )}
              {proposals.length > 0 && (
                <button
                  type="button"
                  onClick={() => navigate("/ai-assistant")}
                  className="text-[11px] font-medium text-gold-light hover:underline"
                >
                  {proposals.length} GDD update{proposals.length > 1 ? "s" : ""} proposed → Review in AI Assistant
                </button>
              )}
            </div>
          );
        })}
      </div>

      {error && <p className="break-words px-4 pb-2 font-mono text-xs text-crimson-light">{error}</p>}
      <form
        className="flex gap-2 border-t border-white/[0.07] p-3"
        onSubmit={(e) => {
          e.preventDefault();
          send();
        }}
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={!currentProject}
          placeholder={sending ? "Thinking…" : "Ask or tell the assistant…"}
          aria-label="Message to the assistant"
          className="field h-9 min-w-0 flex-1 text-xs"
        />
        <button
          type="submit"
          disabled={!input.trim() || sending || !currentProject}
          aria-label="Send"
          className="grid h-9 w-9 shrink-0 place-items-center rounded-md bg-gold text-obsidian transition-colors hover:bg-gold-light disabled:opacity-40"
        >
          <Send className="h-3.5 w-3.5" />
        </button>
      </form>
    </aside>
  );
}
