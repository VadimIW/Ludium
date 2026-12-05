import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Maximize2, Send, Sparkles, Wrench, X } from "lucide-react";
import { api, messageExtras, type ConversationMessage, type ToolRun } from "@/lib/api";
import { useProjectStore } from "@/stores/project";
import { useAssetStore } from "@/stores/asset";
import { useGenerationStore } from "@/stores/generation";
import { useChatDrawer } from "@/stores/chatDrawer";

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
      className="w-80 xl:w-96 max-w-full shrink-0 border-l border-bronze/20 bg-obsidian flex flex-col"
      aria-label="AI design assistant"
    >
      <div className="h-12 px-4 flex items-center justify-between border-b border-bronze/20">
        <span className="flex items-center gap-2 text-sm font-semibold text-gold">
          <Sparkles className="h-4 w-4" /> Ask AI
        </span>
        <span className="flex items-center gap-1">
          <button
            type="button"
            title="Open the full assistant"
            aria-label="Open the full assistant"
            onClick={() => navigate("/ai-assistant")}
            className="p-1.5 rounded text-marble-dim hover:text-gold"
          >
            <Maximize2 className="h-4 w-4" />
          </button>
          <button
            type="button"
            title="Close"
            aria-label="Close the assistant panel"
            onClick={close}
            className="p-1.5 rounded text-marble-dim hover:text-gold"
          >
            <X className="h-4 w-4" />
          </button>
        </span>
      </div>

      <div ref={scrollRef} className="flex-1 overflow-y-auto p-4 space-y-3">
        {!currentProject && <p className="text-xs text-marble-dim">Open a project to talk about it.</p>}
        {currentProject && messages.length === 0 && (
          <p className="text-xs text-marble-dim">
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
                  className={`flex items-start gap-1.5 text-[11px] font-mono px-2 py-1 rounded border ${
                    run.success ? "border-laurel/40 text-marble" : "border-crimson/40 text-crimson"
                  }`}
                >
                  <Wrench className="h-3 w-3 mt-0.5 shrink-0 text-gold" />
                  {run.summary}
                </div>
              ))}
              {(text || (ai && sending)) && (
                <div
                  className={`px-3 py-2 rounded-lg text-[13px] leading-relaxed whitespace-pre-line max-w-[95%] ${
                    ai ? "bg-obsidian-light text-marble" : "bg-obsidian-lighter border border-bronze/20 text-marble"
                  }`}
                >
                  {text || "…"}
                </div>
              )}
              {proposals.length > 0 && (
                <button
                  type="button"
                  onClick={() => navigate("/ai-assistant")}
                  className="text-[11px] text-gold hover:underline"
                >
                  {proposals.length} GDD update{proposals.length > 1 ? "s" : ""} proposed: review in AI Assistant
                </button>
              )}
            </div>
          );
        })}
      </div>

      {error && <p className="px-4 pb-2 text-xs text-crimson font-mono break-words">{error}</p>}
      <form
        className="p-3 border-t border-bronze/20 flex gap-2"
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
          className="flex-1 min-w-0 px-3 py-2 bg-obsidian-light border border-bronze/30 rounded text-sm text-marble focus:outline-none focus:border-gold"
        />
        <button
          type="submit"
          disabled={!input.trim() || sending || !currentProject}
          aria-label="Send"
          className="px-3 rounded bg-gold text-obsidian disabled:opacity-40"
        >
          <Send className="h-4 w-4" />
        </button>
      </form>
    </aside>
  );
}
