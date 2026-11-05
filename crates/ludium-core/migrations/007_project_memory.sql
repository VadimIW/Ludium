-- Project Memory (LLM runtime requirements §26): what survives the context window, model swaps
-- and restarts. Decisions are fed back into every assistant prompt.
CREATE TABLE IF NOT EXISTS project_decisions (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    title TEXT NOT NULL,
    rationale TEXT NOT NULL,
    alternatives TEXT NOT NULL DEFAULT '[]', -- JSON array
    impact TEXT,
    created_at DATETIME NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_project_decisions_project ON project_decisions(project_id, created_at);

-- Every tool the built-in assistant ran, with arguments and result
CREATE TABLE IF NOT EXISTS tool_executions (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    arguments TEXT NOT NULL, -- JSON
    result TEXT,             -- JSON
    success BOOLEAN NOT NULL,
    duration_ms INTEGER NOT NULL,
    created_at DATETIME NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_tool_executions_project ON tool_executions(project_id, created_at);
