# Ludium — Local LLM Runtime & Long Context Requirements

> **Historical runtime baseline:** this design draft describes the former TRELLIS geometry worker. The current 3D runtime is VecShape → Direct3D-V3. See [VecShape and Direct3D-V3 Runtime Requirements](<../Ludium — VecShape and Direct3D-V3 Runtime Requirements.md>) for current model pins, licenses, endpoints, and generation settings. The remaining LLM/runtime details below are retained as historical design context.

## 1. Цель

Ludium должен иметь возможность полностью локально запускать LLM для:

- диалога с пользователем;
- преобразования идеи игры в структурированный `GameSpec`;
- планирования разработки;
- генерации и редактирования кода;
- работы с Godot / Unity / Unreal;
- анализа структуры проекта;
- поиска и исправления ошибок;
- управления AI-инструментами Ludium;
- подготовки задач для генерации 3D-ассетов;
- работы с большим контекстом существующего проекта.

Основная функциональность Ludium не должна требовать обязательного подключения к облачному LLM API.

---

# 2. Целевая конфигурация MVP

Основная машина разработки:

- Windows 11;
- NVIDIA RTX 4080;
- 16 GB VRAM;
- WSL2;
- Docker Desktop;
- NVIDIA GPU passthrough в Docker.

Основная LLM:

**Qwen3.5-9B**

Baseline quantization:

**Q4_K_M**

Контекст:

**262 144 tokens**

KV-cache:

**Q8**

Inference runtime:

**Ollama в отдельном существующем Docker container.**

3D generation runtime:

**TRELLIS в отдельном Docker container Ludium.**

---

# 3. Основная GPU-архитектура

RTX 4080 используется совместно несколькими AI-компонентами.

```text
                    Ludium
                       │
                GPU Task Scheduler
                       │
          ┌────────────┴────────────┐
          │                         │
          ▼                         ▼
     LLM Runtime               3D Runtime
       Ollama                    TRELLIS
          │                         │
          └────────────┬────────────┘
                       │
                  RTX 4080 16GB
```

Ключевое ограничение MVP:

**две тяжёлые AI-модели не должны одновременно находиться в VRAM.**

Контейнеры могут работать одновременно.

Модели внутри контейнеров — нет.

---

# 4. LLM Runtime Architecture

Целевая схема:

```text
Ludium UI
    ↓
Ludium Backend
    ↓
LLMProvider
    ↓
OllamaProvider
    ↓
Ollama HTTP API
    ↓
Existing Ollama Container
    ↓
RTX 4080
```

Ludium не должен обращаться к Ollama напрямую из UI или бизнес-логики.

Все операции проходят через:

**LLMProvider**

Минимальный интерфейс:

```text
LLMProvider

generate()
chat()
stream()
structuredOutput()

loadModel()
unloadModel()

getStatus()
getModelStatus()

getContextUsage()
getMemoryUsage()
```

---

# 5. Model-Agnostic Architecture

Ollama является runtime MVP, но не частью доменной архитектуры Ludium.

Необходимо предусмотреть:

```text
LLMProvider
 ├── OllamaProvider
 ├── LlamaCppProvider
 ├── NativeRuntimeProvider
 └── CloudProvider
```

На первом этапе реализуется:

**OllamaProvider**

Это позволит заменить inference runtime без переписывания:

- Context Manager;
- Project Memory;
- Agent Scheduler;
- Tool System;
- UI;
- Game Engine integration;
- GPU Scheduler.

---

# 6. Ollama Deployment

Ollama уже развёрнут отдельно.

Новый `docker-compose.yml` Ludium не должен:

- запускать второй Ollama;
- дублировать Ollama volumes;
- управлять installation lifecycle существующего контейнера;
- хранить LLM внутри TRELLIS container.

Ollama остаётся отдельным AI runtime.

Целевая конфигурация Ollama:

```text
Model:
Qwen3.5-9B Q4_K_M

Context:
262144

KV:
Q8

Flash Attention:
enabled

Parallel generations:
1

Maximum loaded LLMs:
1
```

---

# 7. TRELLIS Docker Compose

Ludium использует отдельный compose для 3D runtime.

`stable-fast-3d` в MVP не используется.

Целевой `docker-compose.yml`:

```yaml
services:
  trellis:
    build:
      context: ../workers/trellis
      dockerfile: Dockerfile

    container_name: ludium-trellis

    ports:
      - "127.0.0.1:8001:8001"

    volumes:
      - trellis-models:/models
      - trellis-outputs:/outputs

    environment:
      CUDA_VISIBLE_DEVICES: "0"
      MODEL_CACHE_DIR: "/models"
      OUTPUT_DIR: "/outputs"
      PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True"

    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities:
                - gpu

    restart: unless-stopped

    healthcheck:
      test:
        [
          "CMD",
          "python",
          "-c",
          "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')"
        ]
      interval: 10s
      timeout: 5s
      retries: 5
      start_period: 30s


volumes:
  trellis-models:
  trellis-outputs:
```

---

# 8. Docker Networking

TRELLIS API по умолчанию публикуется только локально:

```text
127.0.0.1:8001
```

Нельзя без необходимости публиковать AI API:

```text
0.0.0.0:8001
```

в локальную сеть.

Ollama аналогично должен быть доступен Ludium через локальный интерфейс или внутреннюю Docker network.

Если Ludium Backend позднее также будет перенесён в Docker, networking решается через:

- Docker internal network;
- external shared network;
- либо `host.docker.internal` на development environment.

Архитектура Ludium не должна зависеть от конкретного варианта networking.

---

# 9. TRELLIS Container Lifecycle

Контейнер TRELLIS может оставаться запущенным постоянно.

Однако:

**TRELLIS model не должна автоматически загружаться в VRAM при старте контейнера.**

После:

```text
docker compose up
```

ожидаемое состояние:

```text
TRELLIS API        running
TRELLIS model      unloaded
CUDA VRAM usage    minimal
```

Контейнер выполняет роль lightweight API supervisor.

---

# 10. Lazy Model Loading

TRELLIS загружается в GPU только тогда, когда появляется реальная 3D generation task.

Запрещён вариант:

```text
Container start
↓
TRELLIS.from_pretrained(...)
↓
model.cuda()
↓
держим model в VRAM постоянно
```

Необходим вариант:

```text
Container start
↓
API supervisor
↓
idle
↓
generation requested
↓
load TRELLIS
↓
generate
↓
unload
```

---

# 11. Предпочтительная модель TRELLIS Worker

Для RTX 4080 предпочтительным является выполнение каждой тяжёлой генерации в отдельном процессе.

```text
TRELLIS API
     │
     ▼
spawn generation process
     │
     ▼
load TRELLIS
     │
     ▼
run generation
     │
     ▼
save result
     │
     ▼
process exit
     │
     ▼
CUDA context destroyed
```

Это предпочтительнее простого:

```python
del model
torch.cuda.empty_cache()
```

поскольку завершение процесса позволяет надёжнее освободить:

- CUDA context;
- model weights;
- temporary tensors;
- allocator pools;
- fragmented VRAM.

---

# 12. TRELLIS API

Минимальный API:

```text
GET  /health
GET  /status

POST /generate

POST /model/load
POST /model/unload
```

Для MVP `load/unload` могут быть внутренней реализацией `/generate`.

Например:

```text
POST /generate
↓
spawn process
↓
load
↓
generate
↓
save
↓
process exit
```

---

# 13. GPU Exclusive Execution

На RTX 4080 16 GB вводится режим:

**GPU Exclusive Task**

К нему относятся:

- TRELLIS;
- будущие тяжёлые 3D generators;
- тяжёлые image models;
- texture generation models;
- animation generation models.

Перед началом GPU Exclusive Task Ludium должен освободить VRAM от LLM.

---

# 14. VRAM Lock

GPU Task Scheduler должен иметь глобальный:

**VRAM Lock**

Одновременно только один heavy model runtime может владеть им.

Пример:

```text
Qwen active
    │
owns VRAM lock
    │
3D request
    │
release Qwen
    │
transfer VRAM lock
    ▼
TRELLIS
```

Это предотвращает race condition, когда Ollama и TRELLIS одновременно начинают загружать модели.

---

# 15. Полный lifecycle 3D Generation

При запросе:

> Сгенерируй 3D персонажа

должен выполняться следующий pipeline.

### Step 1 — LLM Planning

Qwen:

- анализирует пользовательский запрос;
- учитывает GameSpec;
- учитывает visual style;
- формирует structured `3DGenerationSpec`.

---

### Step 2 — Persist State

Перед выгрузкой LLM Ludium сохраняет:

- conversation state;
- generation request;
- current task;
- GameSpec changes;
- required continuation state.

KV-cache не является source of truth.

---

### Step 3 — Unload LLM

GPU Task Scheduler вызывает:

```text
OllamaProvider.unloadModel()
```

LLM должна быть фактически удалена из GPU.

---

### Step 4 — Verify VRAM Release

Scheduler не должен сразу запускать TRELLIS.

Сначала необходимо проверить реальный объём свободной VRAM.

```text
Unload requested
↓
wait
↓
query GPU
↓
VRAM released?
```

Только после освобождения необходимого объёма памяти разрешается следующий job.

---

### Step 5 — Acquire VRAM Lock

TRELLIS получает эксклюзивный доступ к GPU.

---

### Step 6 — Start TRELLIS Worker

TRELLIS API запускает отдельный generation process.

---

### Step 7 — Load TRELLIS

Model weights загружаются в GPU только внутри этого процесса.

---

### Step 8 — Generate

Выполняется 3D generation.

---

### Step 9 — Persist Result

Результат сохраняется в:

```text
trellis-outputs
```

и регистрируется в Ludium как Asset.

---

### Step 10 — Kill Worker

Generation process завершается полностью.

---

### Step 11 — Verify VRAM Release

Ludium повторно проверяет GPU.

TRELLIS считается выгруженным только после фактического освобождения VRAM.

---

### Step 12 — Release VRAM Lock

GPU снова становится доступным для других AI tasks.

---

### Step 13 — Reload LLM

Если пользователь продолжает interaction:

```text
OllamaProvider.loadModel()
```

Qwen возвращается в GPU.

---

### Step 14 — Restore Context

Context Manager восстанавливает необходимый рабочий контекст из Project Memory.

---

### Step 15 — Continue

LLM получает информацию о результате generation и продолжает работу.

---

# 16. VRAM State Machine

GPU Scheduler должен использовать явные состояния:

```text
IDLE

LLM_LOADING
LLM_ACTIVE
LLM_UNLOADING

GPU_RELEASING

TRELLIS_LOADING
TRELLIS_ACTIVE
TRELLIS_UNLOADING

GPU_ERROR
```

Недопустим переход:

```text
LLM_ACTIVE
→
TRELLIS_LOADING
```

Правильный переход:

```text
LLM_ACTIVE
↓
LLM_UNLOADING
↓
GPU_RELEASING
↓
IDLE
↓
TRELLIS_LOADING
↓
TRELLIS_ACTIVE
```

---

# 17. Actual VRAM Verification

Scheduler не должен полагаться только на статус API:

```text
"model unloaded"
```

Необходимо контролировать фактическое использование GPU.

Минимально:

- total VRAM;
- used VRAM;
- free VRAM;
- process ownership при возможности.

Источник может использовать NVML / `nvidia-smi` или соответствующий runtime API.

---

# 18. VRAM Admission Control

Перед запуском AI task Scheduler проверяет:

```text
available VRAM
required VRAM
temporary allocation reserve
safety reserve
```

Задача запускается только если:

```text
free_vram >=
required_vram
+ temporary_vram
+ safety_reserve
```

Иначе Scheduler сначала выгружает другую модель.

---

# 19. VRAM Safety Reserve

На RTX 4080 нельзя планировать постоянное использование всех 16 GB.

Целевой reserve:

**1–2 GB VRAM**

Reserve используется для:

- CUDA runtime;
- temporary tensors;
- memory fragmentation;
- desktop rendering;
- Godot / Unity / Unreal;
- unexpected inference allocations.

Конкретное значение должно быть configurable.

---

# 20. CUDA OOM Recovery

Если всё же возникает CUDA OOM:

1. текущий job останавливается;
2. worker process завершается;
3. GPU state проверяется;
4. VRAM освобождается;
5. Scheduler возвращается в safe state;
6. пользовательский project state не теряется;
7. задача может быть повторена с более экономным profile.

OOM не должен приводить к необходимости перезапускать весь Ludium.

---

# 21. LLM Context Requirement

Ludium должен поддерживать:

**минимум 256k tokens**

Целевое значение:

**262 144 tokens**

Пользователь не должен вручную выбирать `num_ctx`.

Runtime configuration определяется AI Runtime Manager.

Для RTX 4080 Balanced Profile:

```text
Qwen3.5-9B Q4_K_M

Context:
262144

KV:
Q8

Parallel requests:
1
```

---

# 22. Context Manager

Ludium должен иметь отдельный:

**Context Manager**

LLM не должна получать весь проект без разбора.

Context Manager собирает рабочее окно динамически.

---

# 23. Persistent Project Context

Включает:

- GameSpec;
- architecture;
- engine;
- coding conventions;
- game systems;
- scenes;
- characters;
- asset manifest;
- scripts;
- dependencies;
- Decisions;
- project constraints.

---

# 24. Dynamic Context

Включает:

- текущий запрос;
- активную сцену;
- связанные scripts;
- последние изменения;
- errors;
- runtime logs;
- tool results;
- recent conversation.

---

# 25. Retrieved Context

Динамически найденная информация:

- relevant files;
- functions;
- classes;
- assets;
- scenes;
- historical Decisions;
- related tasks;
- dependencies.

---

# 26. Project Memory

История проекта не должна существовать только внутри:

- context window;
- Ollama;
- KV-cache;
- текущего процесса LLM.

Минимальные сущности:

```text
Project
GameSpec
Scene
Character
Asset
Script
GameSystem
Decision
Task
Error
Generation
Conversation
ToolExecution
```

Project Memory является source of truth.

---

# 27. Context Budget

Примерный budget для 262k:

```text
System/runtime        ~10k
GameSpec/project      ~40k
Relevant code        ~100k
Scenes/assets         ~25k
Conversation          ~25k
Errors/tools          ~20k
Output reserve      ~30–40k
```

Значения динамические.

---

# 28. Output Reserve

Нельзя полностью заполнять context input.

Необходимо резервировать пространство для:

- reasoning;
- tool calling;
- generated code;
- structured outputs;
- ответа пользователю.

---

# 29. Context Compression

При нехватке context используются:

- relevance filtering;
- structured summaries;
- file summaries;
- scene summaries;
- conversation summaries;
- Decision extraction;
- retrieval исходников при необходимости.

Summary не заменяет оригинальные данные.

---

# 30. Prefix / KV Cache Reuse

Prompt должен иметь стабильную структуру:

```text
System Prompt
↓
Project Rules
↓
GameSpec
↓
Stable Project Context
↓
Retrieved Dynamic Context
↓
Current Task
```

Стабильные блоки не должны без необходимости изменяться.

---

# 31. Prompt Stability

Необходимо избегать ненужных изменений:

- порядка stable blocks;
- formatting;
- GameSpec representation;
- system prompt;
- immutable project metadata.

Это увеличивает вероятность повторного использования cache.

---

# 32. KV Cache

Основной режим:

**Q8 KV**

Fallback:

**Q4 KV**

Приоритет:

1. LLM помещается на GPU;
2. сохраняется необходимое context window;
3. используется Q8 KV;
4. сохраняется VRAM safety reserve.

---

# 33. AI Runtime Manager

Отдельный компонент:

**AI Runtime Manager**

Управляет:

- Ollama connection;
- TRELLIS runtime;
- model state;
- health checks;
- current context;
- KV configuration;
- model lifecycle;
- GPU availability.

---

# 34. Runtime Health Check

При запуске:

```text
NVIDIA GPU available?
↓
Docker available?
↓
Ollama reachable?
↓
Qwen available?
↓
TRELLIS container reachable?
↓
TRELLIS API healthy?
↓
GPU metrics available?
↓
Inference test successful?
```

---

# 35. GPU Offload Verification

Недостаточно проверить, что Ollama отвечает.

Необходимо контролировать:

- модель реально использует GPU;
- отсутствует нежелательный большой CPU offload;
- фактическое VRAM consumption соответствует profile.

---

# 36. GPU Task Scheduler

Все тяжёлые AI-задачи проходят через единый:

**GPU Task Scheduler**

Типы задач:

```text
LLM
3D generation
image generation
texture generation
animation generation
vision
embeddings
reranking
```

Каждая задача должна описывать:

```text
required_vram
temporary_vram
priority
exclusive_gpu
can_unload_llm
expected_runtime
```

---

# 37. Single LLM Generation

Для RTX 4080 MVP:

**одновременно выполняется только одна LLM generation session.**

Несколько агентов не должны создавать отдельные параллельные 256k KV caches.

---

# 38. Agent Scheduler

Multi-agent architecture остаётся возможной.

Например:

```text
Planner
Coder
Reviewer
Game Designer
```

используют одну модель последовательно:

```text
Agent Scheduler
      ↓
single inference worker
      ↓
Ollama
      ↓
RTX 4080
```

---

# 39. Structured Output

Программно обрабатываемые ответы должны использовать structured output.

Примеры:

- GameSpec;
- modification plan;
- tool calls;
- asset generation request;
- scene modifications;
- 3DGenerationSpec.

Предпочтительный формат:

**JSON Schema**

---

# 40. Tool Calling

Примеры tools:

```text
read_file
search_project
edit_file
create_file

run_game
compile_project
read_errors

modify_scene

generate_asset
generate_3d
inspect_asset
```

LLM принимает решение.

Ludium выполняет действие.

---

# 41. Automatic Hardware Detection

При первом запуске определить:

- GPU;
- VRAM;
- RAM;
- CPU;
- disk;
- CUDA;
- WSL2;
- Docker;
- GPU passthrough.

На основе hardware выбирается runtime profile.

---

# 42. AI Profiles

## Lite

- smaller LLM;
- smaller context;
- aggressive compression;
- Q4 KV при необходимости.

## Balanced — RTX 4080

```text
Qwen3.5-9B
Q4_K_M

262k context
Q8 KV

1 LLM generation

exclusive heavy GPU tasks
dynamic model swapping
```

## Quality

Для 24–32+ GB VRAM:

- larger LLM;
- higher precision;
- более свободный VRAM budget;
- возможность менее агрессивного model swapping.

---

# 43. Context-Aware Retrieval

Пользователь не должен вручную выбирать файлы.

Например:

> После получения урона враг перестал преследовать игрока.

Ludium автоматически ищет:

```text
EnemyController
HealthComponent
StateMachine
NavigationAgent
DamageSystem

recent errors
recent modifications
```

---

# 44. Dependency Graph

Ludium постепенно строит dependency graph:

```text
Enemy
 ├── EnemyController
 ├── HealthComponent
 ├── NavigationAgent
 └── StateMachine
          ↓
        Player
```

Graph используется Context Manager.

---

# 45. AI Memory UI

В интерфейсе можно показывать:

```text
AI Memory

184k / 262k
```

Раскрытие:

```text
Project        38k
Code           89k
Conversation   19k
Retrieved      26k
Errors          5k
Reserved       40k
```

---

# 46. Session Resume

После:

- закрытия Ludium;
- перезапуска ПК;
- restart Docker;
- очистки KV-cache;
- смены модели;
- временной выгрузки Qwen ради TRELLIS

пользователь должен продолжить работу без пересказа проекта.

Контекст восстанавливается из:

**Project Memory**

---

# 47. Model Swapping не должен ломать Conversation

Выгрузка Qwen для TRELLIS является нормальной штатной операцией.

Она не должна означать:

- конец conversation;
- потерю agent state;
- потерю текущей задачи;
- потерю project understanding.

После reload LLM Context Manager собирает новый prompt и продолжает выполнение workflow.

---

# 48. Runtime Telemetry

Необходимо измерять:

```text
TTFT

prompt tokens
output tokens

prompt tok/s
generation tok/s

context size
KV type

VRAM before load
VRAM after load
VRAM peak
VRAM after unload

model load time
model unload time

TRELLIS load time
TRELLIS generation time

GPU lock duration
```

---

# 49. LLM Benchmark

Внутренний benchmark:

- GameSpec generation;
- GDScript;
- C#;
- C++;
- structured output;
- tool calling;
- bug fixing;
- multi-file modification;
- long-context retrieval;
- project reasoning.

Метрики:

```text
Task success
Compile success
Tool success
JSON validity
Retrieval accuracy

TTFT
tok/s
Peak VRAM
```

---

# 50. Whole Project Features

Long Context + Project Memory позволяют реализовать:

### Project Q&A

> Где реализован inventory?

> Что зависит от PlayerController?

### Global Refactoring

> Переведи систему здоровья на component architecture.

### Project Consistency Check

Поиск:

- contradictory GameSpec rules;
- duplicated systems;
- unused assets;
- broken dependencies;
- inconsistent conventions.

### Project-Aware Generation

При генерации новых объектов AI учитывает существующую архитектуру проекта.

---

# 51. Главный архитектурный принцип Context

Запрещён подход:

```text
Project
↓
dump everything
↓
LLM
```

Целевая схема:

```text
Persistent Project Memory
          ↓
      Project Index
          ↓
     Dependency Graph
          ↓
        Retrieval
          ↓
    Context Manager
          ↓
     Prefix Caching
          ↓
      LLMProvider
          ↓
     OllamaProvider
          ↓
        Ollama
```

256k — рабочее пространство, а не замена Project Memory.

---

# 52. Главный архитектурный принцип GPU

Запрещён подход:

```text
Ollama always resident
+
TRELLIS always resident
+
RTX 4080 16 GB
```

Целевая схема:

```text
                 GPU Scheduler
                      │
              exclusive VRAM lock
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
        Qwen                  TRELLIS
          │                       │
          └────── not both ───────┘
                resident
```

Контейнеры могут работать постоянно.

Тяжёлые модели загружаются динамически.

---

# 53. MVP Mandatory Scope

Для MVP обязательны:

1. Existing Ollama Docker runtime.
2. `OllamaProvider`.
3. Общий `LLMProvider`.
4. Qwen3.5-9B Q4_K_M.
5. 262k context.
6. Q8 KV.
7. Flash Attention.
8. TRELLIS-only Docker Compose.
9. TRELLIS persistent model cache.
10. TRELLIS persistent outputs.
11. Lazy TRELLIS model loading.
12. Isolated TRELLIS generation process.
13. Automatic process termination after generation.
14. VRAM Manager.
15. GPU Task Scheduler.
16. Global VRAM lock.
17. Actual VRAM verification.
18. VRAM admission control.
19. Ollama unload before TRELLIS.
20. Verification of LLM VRAM release.
21. Verification of TRELLIS VRAM release.
22. Automatic Qwen reload.
23. Context Manager.
24. Persistent Project Memory.
25. Relevant file retrieval.
26. Structured outputs.
27. Tool calling.
28. Single concurrent LLM generation.
29. Session resume.
30. Runtime health checks.
31. Runtime telemetry.
32. CUDA OOM recovery.

---

# 54. Post-MVP

После MVP:

- native Ollama без Docker;
- embedded llama.cpp;
- additional LLM providers;
- Context Inspector;
- AI Memory UI;
- Pin to AI Memory;
- advanced Context Compression;
- Context checkpoints;
- dependency graph visualization;
- multiple model profiles;
- automatic model benchmark;
- automatic local model selection;
- additional GPU generation workers;
- cloud providers;
- concurrent inference для GPU с большим VRAM.

---

# 55. Зафиксированная MVP-конфигурация

```text
Hardware:
RTX 4080 16 GB


LLM Runtime:
Existing Ollama Docker Container

LLM:
Qwen3.5-9B Q4_K_M

Context:
262144

KV:
Q8

LLM parallelism:
1


3D Runtime:
Separate TRELLIS Docker Container

TRELLIS loading:
On demand

TRELLIS generation:
Isolated process

After generation:
Process terminated
CUDA context released


GPU Management:
VRAM Manager
+
GPU Task Scheduler
+
Exclusive VRAM Lock


Heavy model policy:
Only one heavy model resident
at a time


Long-term state:
Ludium Project Memory


Future production runtime:
Native Ollama / llama.cpp
```

Таким образом, контейнер Ollama и контейнер TRELLIS существуют независимо, но Ludium централизованно управляет тем, **какая модель в конкретный момент имеет право занимать VRAM RTX 4080**.
