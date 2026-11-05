use ludium_core::domain::{
    conversation::ConversationMessage, gdd::GameDesignDocument, project::Project,
    project_memory::ProjectMemory,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextBudget {
    pub total_context: u32,
    pub system_budget: u32,
    pub project_budget: u32,
    pub code_budget: u32,
    pub scenes_assets_budget: u32,
    pub conversation_budget: u32,
    pub errors_tools_budget: u32,
    pub output_reserve: u32,
}

impl Default for ContextBudget {
    fn default() -> Self {
        // Section 27 Budget breakdown for 262,144 tokens
        Self {
            total_context: 262_144,
            system_budget: 10_000,
            project_budget: 40_000,
            code_budget: 100_000,
            scenes_assets_budget: 25_000,
            conversation_budget: 25_000,
            errors_tools_budget: 20_000,
            output_reserve: 35_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiMemoryUsage {
    pub total_limit: u32,
    pub total_used: u32,
    pub project_tokens: u32,
    pub code_tokens: u32,
    pub conversation_tokens: u32,
    pub retrieved_tokens: u32,
    pub errors_tokens: u32,
    pub output_reserve: u32,
}

#[derive(Debug, Clone)]
pub struct AssembledPrompt {
    pub full_prompt: String,
    pub system_prompt: String,
    pub memory_usage: AiMemoryUsage,
}

pub struct ContextManager {
    budget: ContextBudget,
}

impl ContextManager {
    pub fn new(budget: ContextBudget) -> Self {
        Self { budget }
    }

    pub fn default_manager() -> Self {
        Self::new(ContextBudget::default())
    }

    /// Approximate token count using standard 4 chars per token heuristic
    pub fn estimate_tokens(text: &str) -> u32 {
        (text.len() as f64 / 4.0).ceil() as u32
    }

    /// Truncates or compresses text to fit within a given token budget
    pub fn compress_to_budget(text: &str, max_tokens: u32) -> String {
        let current = Self::estimate_tokens(text);
        if current <= max_tokens {
            return text.to_string();
        }

        let max_chars = (max_tokens * 4) as usize;
        if text.len() <= max_chars {
            return text.to_string();
        }

        let mut end = max_chars.saturating_sub(40);
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...\n[Context truncated to fit budget]", &text[..end])
    }

    /// Context-Aware Retrieval (Section 43 & 44):
    /// Scans scripts and systems in Project Memory matching query tokens
    pub fn retrieve_relevant_context(
        memory: &ProjectMemory,
        query: &str,
        max_tokens: u32,
    ) -> (String, u32) {
        let query_lower = query.to_lowercase();
        let query_words: HashSet<&str> = query_lower
            .split_whitespace()
            .filter(|w| w.len() > 2)
            .collect();

        let mut retrieved_lines = Vec::new();

        // 1. Match Scripts & Symbols
        for script in &memory.scripts {
            let matches_path = query_words
                .iter()
                .any(|w| script.file_path.to_lowercase().contains(w));
            let matches_symbol = script.symbols.iter().any(|s| {
                let s_lower = s.to_lowercase();
                query_words.iter().any(|w| s_lower.contains(w))
            });

            if matches_path || matches_symbol {
                let syms = script.symbols.join(", ");
                let deps = script.dependencies.join(", ");
                retrieved_lines.push(format!(
                    "Script [{}] ({}) - Symbols: [{}] - Deps: [{}]",
                    script.file_path, script.language, syms, deps
                ));
            }
        }

        // 2. Match Game Systems
        for sys in &memory.systems {
            let matches_name = query_words
                .iter()
                .any(|w| sys.name.to_lowercase().contains(w));
            if matches_name {
                let comps = sys.components.join(", ");
                retrieved_lines.push(format!(
                    "GameSystem [{}] - Components: [{}] - Details: {}",
                    sys.name, comps, sys.description
                ));
            }
        }

        // 3. Match Historical Decisions
        for dec in &memory.decisions {
            let matches_dec = query_words
                .iter()
                .any(|w| dec.title.to_lowercase().contains(w));
            if matches_dec {
                retrieved_lines.push(format!(
                    "Decision [{}]: {} (Rationale: {})",
                    dec.title,
                    dec.rationale,
                    dec.impact.as_deref().unwrap_or("None")
                ));
            }
        }

        let raw_text = retrieved_lines.join("\n");
        let compressed = Self::compress_to_budget(&raw_text, max_tokens);
        let tokens = Self::estimate_tokens(&compressed);
        (compressed, tokens)
    }

    /// Assembles Stable Prefix Prompt Structure (Sections 30 & 31):
    /// 1. System Prompt
    /// 2. Project Rules & Conventions
    /// 3. GameSpec
    /// 4. Stable Project Context
    /// 5. Retrieved Dynamic Context
    /// 6. Current Task
    pub fn build_stable_context(
        &self,
        project: Option<&Project>,
        gdd: Option<&GameDesignDocument>,
        memory: &ProjectMemory,
        recent_messages: &[ConversationMessage],
        current_query: &str,
    ) -> AssembledPrompt {
        // Block 1: Stable System Prompt
        let system_prompt = format!(
            "You are Ludium AI, lead technical game designer & engine architect for '{}' (Engine: {}).\n\
             Maintain strict consistency with existing game systems and conventions.",
            project.map(|p| p.name.as_str()).unwrap_or("Ludium Game"),
            project
                .map(|p| p.engine.to_string())
                .unwrap_or_else(|| "Godot".into())
        );
        let system_tokens = Self::estimate_tokens(&system_prompt);

        // Block 2: Project Rules & Conventions
        let project_rules = "\
Conventions:\n\
- Maintain clean, decoupled component architecture.\n\
- Target PBR materials (Albedo, Normal, Roughness, Metallic, AO).\n\
- For 3D meshes, prioritize clean manifold geometry and optimized polygon budgets.\n\
- Output structured specs for tools and modification plans using JSON schema format.";

        // Block 3: GameSpec / GDD
        let mut gdd_text = String::new();
        if let Some(doc) = gdd {
            gdd_text.push_str(&format!(
                "GameSpec: {}\nGenre: {:?}\nStyle: {:?}\n",
                doc.title, doc.genre, doc.style
            ));
            for sec in &doc.sections {
                gdd_text.push_str(&format!("### {}\n{}\n", sec.title, sec.content));
            }
        }
        let compressed_gdd = Self::compress_to_budget(&gdd_text, self.budget.project_budget);
        let project_tokens = Self::estimate_tokens(&compressed_gdd);

        // Block 4: Stable Project Context (scenes, characters, scripts summary)
        let mut stable_context = String::new();
        if !memory.scenes.is_empty() {
            let scenes_str = memory
                .scenes
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            stable_context.push_str(&format!("Active Scenes: {}\n", scenes_str));
        }
        if !memory.characters.is_empty() {
            let chars_str = memory
                .characters
                .iter()
                .map(|c| format!("{} ({})", c.name, c.archetype))
                .collect::<Vec<_>>()
                .join(", ");
            stable_context.push_str(&format!("Key Characters: {}\n", chars_str));
        }
        let code_tokens = Self::estimate_tokens(&stable_context);

        // Block 5: Retrieved Dynamic Context (Section 43)
        let (retrieved_text, retrieved_tokens) = Self::retrieve_relevant_context(
            memory,
            current_query,
            self.budget.code_budget.min(25_000),
        );

        // Block 6: Conversation History
        let mut convo_text = String::new();
        for m in recent_messages.iter().rev().take(10).rev() {
            let role_str = match m.role {
                ludium_core::domain::conversation::MessageRole::User => "User",
                ludium_core::domain::conversation::MessageRole::Assistant => "Assistant",
                ludium_core::domain::conversation::MessageRole::System => "System",
            };
            convo_text.push_str(&format!("{}: {}\n", role_str, m.content));
        }
        let compressed_convo =
            Self::compress_to_budget(&convo_text, self.budget.conversation_budget);
        let conversation_tokens = Self::estimate_tokens(&compressed_convo);

        // Errors & Diagnostics
        let mut error_text = String::new();
        for err in memory.errors.iter().filter(|e| !e.resolved).take(5) {
            error_text.push_str(&format!(
                "Unresolved Error: {} in {:?}\n",
                err.message, err.file_path
            ));
        }
        let errors_tokens = Self::estimate_tokens(&error_text);

        // Full assembled prompt adhering to Prefix Caching order
        let mut full_prompt = String::new();
        full_prompt.push_str("=== SYSTEM PROMPT ===\n");
        full_prompt.push_str(&system_prompt);
        full_prompt.push_str("\n\n=== PROJECT RULES ===\n");
        full_prompt.push_str(project_rules);
        full_prompt.push_str("\n\n=== GAMESPEC ===\n");
        full_prompt.push_str(&compressed_gdd);
        full_prompt.push_str("\n\n=== STABLE PROJECT CONTEXT ===\n");
        full_prompt.push_str(&stable_context);
        if !retrieved_text.is_empty() {
            full_prompt.push_str("\n\n=== RETRIEVED RELEVANT CONTEXT ===\n");
            full_prompt.push_str(&retrieved_text);
        }
        if !error_text.is_empty() {
            full_prompt.push_str("\n\n=== RECENT ERRORS ===\n");
            full_prompt.push_str(&error_text);
        }
        full_prompt.push_str("\n\n=== RECENT CONVERSATION ===\n");
        full_prompt.push_str(&compressed_convo);
        full_prompt.push_str("\n\n=== CURRENT TASK ===\n");
        full_prompt.push_str(current_query);

        let total_used = system_tokens
            + project_tokens
            + code_tokens
            + retrieved_tokens
            + conversation_tokens
            + errors_tokens;

        let memory_usage = AiMemoryUsage {
            total_limit: self.budget.total_context,
            total_used,
            project_tokens,
            code_tokens,
            conversation_tokens,
            retrieved_tokens,
            errors_tokens,
            output_reserve: self.budget.output_reserve,
        };

        AssembledPrompt {
            full_prompt,
            system_prompt,
            memory_usage,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ludium_core::domain::project_memory::{GameSystem, Script};
    use uuid::Uuid;

    #[test]
    fn test_context_budget_target_262k() {
        let budget = ContextBudget::default();
        assert_eq!(budget.total_context, 262_144);
        assert_eq!(budget.system_budget, 10_000);
        assert_eq!(budget.project_budget, 40_000);
        assert_eq!(budget.code_budget, 100_000);
        assert_eq!(budget.output_reserve, 35_000);
    }

    #[test]
    fn test_token_compression() {
        let long_str = "abcdefghij".repeat(50); // 500 chars -> ~125 tokens
        let compressed = ContextManager::compress_to_budget(&long_str, 20); // 20 tokens -> 80 chars
        assert!(compressed.len() < long_str.len());
        assert!(compressed.contains("truncated to fit budget"));
    }

    #[test]
    fn test_context_aware_retrieval() {
        let mut memory = ProjectMemory::default();
        memory.scripts.push(Script {
            id: Uuid::new_v4(),
            project_id: Uuid::new_v4(),
            file_path: "scripts/controllers/EnemyController.gd".into(),
            language: "GDScript".into(),
            symbols: vec!["take_damage".into(), "patrol".into(), "chase_player".into()],
            dependencies: vec!["HealthComponent".into(), "NavigationAgent".into()],
            content_summary: None,
            updated_at: chrono::Utc::now(),
        });

        memory.systems.push(GameSystem {
            id: Uuid::new_v4(),
            project_id: Uuid::new_v4(),
            name: "DamageSystem".into(),
            description: "Applies damage and calculates poise break".into(),
            components: vec!["HealthComponent".into(), "PoiseComponent".into()],
            dependencies: vec![],
            updated_at: chrono::Utc::now(),
        });

        let (retrieved, count) = ContextManager::retrieve_relevant_context(
            &memory,
            "After taking damage the enemy stops chasing player",
            10_000,
        );

        assert!(count > 0);
        assert!(retrieved.contains("EnemyController.gd"));
        assert!(retrieved.contains("DamageSystem"));
    }

    #[test]
    fn test_stable_prefix_block_ordering() {
        let manager = ContextManager::default_manager();
        let memory = ProjectMemory::default();

        let prompt = manager.build_stable_context(
            None,
            None,
            &memory,
            &[],
            "Design prologue chapter quest chain",
        );

        let s = prompt.full_prompt;
        let sys_pos = s.find("=== SYSTEM PROMPT ===").unwrap();
        let rules_pos = s.find("=== PROJECT RULES ===").unwrap();
        let gdd_pos = s.find("=== GAMESPEC ===").unwrap();
        let stable_pos = s.find("=== STABLE PROJECT CONTEXT ===").unwrap();
        let convo_pos = s.find("=== RECENT CONVERSATION ===").unwrap();
        let task_pos = s.find("=== CURRENT TASK ===").unwrap();

        // Check strict monotonic sequence for KV-cache reuse
        assert!(sys_pos < rules_pos);
        assert!(rules_pos < gdd_pos);
        assert!(gdd_pos < stable_pos);
        assert!(stable_pos < convo_pos);
        assert!(convo_pos < task_pos);

        assert_eq!(prompt.memory_usage.total_limit, 262_144);
    }
}
