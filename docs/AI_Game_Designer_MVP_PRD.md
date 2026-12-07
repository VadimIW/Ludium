# PRD — AI Game Designer & Asset Studio
## MVP

**Версия:** 0.1  
**Статус:** Draft  
**Фокус:** local-first AI-native приложение для проектирования игры и создания игровых 3D-ассетов.

---

## 1. Product Vision

Создать AI-native среду для разработки игр, в которой пользователь начинает не с пустого GDD, Blender или папки `Assets`, а с текстового описания идеи игры.

Система должна помочь превратить:

**идею игры → проработанный дизайн → перечень ассетов → спецификации ассетов → сгенерированные 3D-модели → game-ready ассеты → файлы внутри игрового проекта.**

Продукт должен одинаково хорошо управляться:

- человеком через GUI;
- встроенным AI-ассистентом;
- внешними AI-агентами: Codex, Claude Code, Antigravity и др.;
- локальной LLM.

Основной принцип:

> GUI — это один из клиентов системы. AI-агенты являются такими же полноценными клиентами продукта.

---

## 2. Target Users

MVP ориентирован одновременно на:

- solo indie developers;
- геймдизайнеров;
- небольшие игровые команды;
- 3D artists;
- AI-first разработчиков;
- разработчиков, использующих Codex / Claude Code / аналогичных агентов.

Основной initial use case — **создание новой игры с нуля**.

Приоритет — 3D-игры, но архитектура реестра ассетов сразу должна поддерживать и другие типы контента.

Поддерживаемые target engines:

- Godot;
- Unity;
- Unreal Engine.

Архитектура должна оставаться engine-agnostic.

---

## 3. Основной User Flow

```text
Create Project
      ↓
Describe Game Idea
      ↓
AI Game Design Interview
      ↓
Living Game Design Document
      ↓
Art Style Definition
      ↓
Asset Planning
      ↓
Asset Registry
      ↓
Asset Specification
      ↓
Generate Reference
      ↓
Generate 3D
      ↓
Asset Doctor
      ↓
Optimization / LOD / UV
      ↓
Preview
      ↓
Approve
      ↓
Export / Place into Game Project
```

Все этапы должны существовать как отдельные сущности и jobs.

Пользователь может остановиться на любом этапе, изменить результат и продолжить pipeline.

---

## 4. Главные модули MVP

### 4.1 Project Workspace

Проект является главным контейнером продукта.

Проект содержит:

- Game Design Document;
- Art Style Guide;
- Asset Registry;
- References;
- Generated Assets;
- Generation History;
- Asset Versions;
- AI conversation history;
- настройки LLM;
- настройки 3D generation providers;
- настройки engine;
- путь до игрового проекта.

Пример:

```text
Project
├── Design
├── Art Style
├── Assets
├── References
├── Generations
├── Jobs
└── Settings
```

---

## 5. AI Game Designer

### 5.1 Initial Input

Пользователь создаёт проект и вводит свободное текстовое описание.

Пример:

> Хочу сделать 3D survival management игру. Игрок управляет маленькой таверной возле опасного леса. Днём нужно развивать таверну, ночью защищаться от существ.

AI анализирует описание и начинает интервью.

### 5.2 AI Interview

AI должен самостоятельно определять отсутствующие элементы дизайна.

Пример областей:

- genre;
- player fantasy;
- core gameplay loop;
- secondary loops;
- progression;
- world;
- mechanics;
- characters;
- enemies;
- economy;
- crafting;
- combat;
- resource systems;
- quests;
- narrative;
- level structure;
- UI;
- controls;
- multiplayer;
- game states;
- win/lose conditions.

AI не должен задавать все вопросы одновременно.

Он выбирает наиболее важные неопределённости и постепенно раскрывает концепцию.

---

## 6. Living GDD

Game Design Document — не статический Markdown-файл, а структурированная модель данных.

Например:

```text
Game
├── Overview
├── Core Fantasy
├── Core Loop
├── Gameplay Systems
│   ├── Combat
│   ├── Economy
│   ├── Crafting
│   └── Progression
├── World
├── Characters
├── Enemies
├── Items
├── Locations
├── UI
└── Art Direction
```

При этом интерфейс может отображать GDD как обычный документ.

AI должен иметь возможность:

- создавать разделы;
- изменять их;
- дополнять;
- связывать сущности;
- обнаруживать пробелы;
- обнаруживать противоречия.

---

## 7. AI Critic

AI должен не только соглашаться с пользователем.

Он должен уметь сообщать:

- что механика не раскрыта;
- что две механики конфликтуют;
- что сущность появилась в GDD, но нигде не используется;
- что для реализации новой механики потребуются дополнительные ассеты;
- что определённая идея значительно увеличивает production scope.

Пример:

> В дизайне появился farming system, но пока не определены типы растений, цикл роста и способ взаимодействия игрока с ними. Без этого невозможно сформировать полный список необходимых ассетов.

AI не должен оценивать трудозатраты в человеко-часах в MVP.

---

## 8. Project Stage

Проекту задаётся стадия:

- Prototype;
- MVP;
- Vertical Slice;
- Production.

Она влияет на глубину asset planning.

Например, для Prototype система может предложить:

```text
1 generic tree
1 generic rock
1 enemy
1 weapon
```

Для Production:

```text
12 vegetation assets
8 rocks
5 enemy types
14 weapons
...
```

---

## 9. Art Style Guide

Для каждого проекта создаётся централизованный Art Style Guide.

Он должен содержать:

- textual style description;
- references;
- target visual style;
- realism level;
- proportions;
- shapes;
- materials;
- color principles;
- texture detail;
- lighting references;
- character principles;
- environment principles;
- forbidden visual traits.

Пользователь может прикреплять изображения.

Пример:

```text
Style:
Stylized dark fantasy

Geometry:
Medium-poly
Large readable shapes
Exaggerated silhouettes

Textures:
Hand-painted appearance
Moderate surface detail

Characters:
Slightly exaggerated proportions
Large hands and weapons

Avoid:
Photorealism
Anime proportions
Clean sci-fi surfaces
```

Все Asset Specs автоматически наследуют Art Style Guide.

---

## 10. Asset Planner

AI анализирует GDD и автоматически формирует перечень необходимых ассетов.

MVP не должен чрезмерно дробить составные объекты.

Например персонаж рассматривается как один ассет:

```text
Character / Blacksmith
```

а не:

```text
Blacksmith
├── body
├── trousers
├── boots
├── gloves
...
```

Декомпозиция должна происходить только там, где она действительно нужна.

---

## 11. Поддерживаемые типы ассетов

Data model сразу должен поддерживать:

```text
3D Model
Character
Environment
Prop
Weapon
Vehicle
Building

2D Sprite
Texture
Material
Icon
UI Element

Animation
VFX
Audio
Music
```

В MVP генерация фокусируется прежде всего на **3D**.

---

## 12. Asset Registry

Все необходимые игре ассеты попадают в единый реестр.

Пример таблицы:

| Поле | Пример |
|---|---|
| Asset ID | prop_barrel_wood_01 |
| Name | Wooden Barrel |
| Type | 3D Prop |
| Category | Environment |
| Status | Spec Ready |
| Source | AI Planned |
| Reusable | Yes |
| Style | Project Default |
| Current Version | v3 |

Основные статусы:

```text
Planned
↓
Needs Spec
↓
Spec Ready
↓
Ready to Generate
↓
Generating
↓
Generated
↓
Processing
↓
Review
↓
Approved
↓
Exported
```

---

## 13. Asset Reuse

AI должен искать возможность переиспользования.

Пример:

Вместо:

```text
barrel_01
barrel_02
barrel_03
barrel_04
```

он может предложить:

```text
barrel_base
+
material variants
+
texture variants
```

AI также проверяет уже существующую Asset Library до создания новой сущности.

---

## 14. Existing Asset Awareness

Продукт должен сканировать указанную пользователем папку игрового проекта.

Например:

```text
/project/assets
```

и индексировать существующие:

- GLB;
- GLTF;
- FBX;
- OBJ;
- textures;
- materials;
- animations.

AI получает возможность выполнять:

```text
find_assets("wooden barrel")
```

и понимать, что генерация нового объекта может быть не нужна.

---

## 15. Asset Specification

Каждый ассет должен иметь структурированную спецификацию.

Пример:

```yaml
id: prop_barrel_wood_01

type: 3d_prop

description:
  wooden medieval storage barrel

visual:
  style: project_default
  references: []

geometry:
  target: game_ready
  max_triangles: 8000
  manifold_preferred: true

dimensions:
  height_m: 1.1

textures:
  resolution: 2048
  pbr: true

engine:
  target:
    - godot
    - unity
    - unreal

generation:
  preferred_mode: image_to_3d
```

---

## 16. Prompt Compiler

Asset Specification является source of truth.

Сам prompt конкретной нейросети не хранит бизнес-логику ассета.

Система:

```text
Asset Spec
       ↓
Provider-specific Prompt Compiler
       ↓
Generator
```

Это позволяет менять модель генерации без переписывания Asset Registry.

---

## 17. Reference Generation

Предпочтительный pipeline:

```text
Text Asset Spec
        ↓
Reference Image Generation
        ↓
Approve / Regenerate
        ↓
Image-to-3D
```

Дополнительно должны поддерживаться:

- text → 3D;
- image → 3D;
- multi-image → 3D;
- existing asset → variation.

---

## 18. 3D Generation Provider Layer

Генерация не должна зависеть от одной модели.

Интерфейс:

```text
GenerationProvider
    generate()
    capabilities()
    requirements()
    cancel()
    get_progress()
```

Примеры providers:

```text
GeometryProvider
StableFast3DProvider
HunyuanProvider
FutureProvider
RemoteProvider
```

---

## 19. Базовая модель MVP

### VecShape + Direct3D-V3

Основная локальная модель генерации 3D в MVP.

Рекомендуемый pipeline:

```text
Asset Spec
    ↓
FLUX reference image selected in Asset Studio
    ↓
VecShape coarse mesh → Direct3D-V3 refinement at 512
    ↓
Raw 3D Asset
    ↓
Asset Doctor
    ↓
Blender Processing
    ↓
Game-ready GLB
```

Причины выбора:

- локальный запуск;
- поддержка image-to-3D;
- генерация концепта по спецификации ассета через FLUX;
- один утверждённый референс для восстановления геометрии;
- экспорт mesh/GLB;
- подходит для тестирования на RTX 4080 16 GB;
- модель можно заменить через provider abstraction без изменения основной архитектуры продукта.

### Stable Fast 3D

Используется как альтернативный fast image-to-3D provider.

### Hunyuan3D

Не используется как универсальный default provider. Может подключаться как дополнительный provider там, где это допустимо технически и юридически.

---

## 20. Benchmark моделей

До окончательной фиксации default provider провести внутренний benchmark.

Dataset:

```text
Characters
Weapons
Furniture
Buildings
Vegetation
Rocks
Mechanical props
Organic props
Stylized objects
Realistic objects
```

Оценивать:

- geometry fidelity;
- texture fidelity;
- topology quality;
- holes;
- non-manifold geometry;
- polycount;
- UV;
- visual consistency;
- reference adherence;
- generation time;
- VRAM;
- failure rate;
- Asset Doctor processing required.

---

## 21. Asset Doctor

После генерации ассет не считается готовым.

Он проходит автоматическую инспекцию.

Проверять:

```text
Geometry
✓ vertex count
✓ triangle count
✓ non-manifold edges
✓ holes
✓ duplicated vertices
✓ degenerate faces
✓ intersections

Normals
✓ inverted normals
✓ inconsistent normals

Transform
✓ scale
✓ rotation
✓ pivot

UV
✓ missing UV
✓ overlaps
✓ islands
✓ texel density

Materials
✓ texture resolution
✓ missing maps
✓ material count
```

Результат:

```text
Asset Health Score

Geometry     OK
Normals      FIXED
UV           WARNING
Polycount    FAIL
Materials    OK
```

---

## 22. Automatic Repair

Asset Doctor может автоматически выполнить:

- merge duplicate vertices;
- recalculate normals;
- cleanup geometry;
- decimate;
- remesh;
- retopology where technically possible;
- UV unwrap;
- texture resize;
- transform normalization.

Все преобразования должны сохраняться как отдельные processing steps.

---

## 23. Blender Worker

Blender допускается как обязательная зависимость 3D pipeline.

Используется headless:

```text
blender --background --python worker.py
```

Основные операции:

- import;
- export;
- mesh analysis;
- decimation;
- remesh;
- UV unwrap;
- modifiers;
- LOD generation;
- bake;
- preview rendering;
- format conversion.

Blender находится за абстракцией `MeshProcessingProvider`.

---

## 24. LOD

Для approved 3D asset система должна уметь генерировать:

```text
LOD0
LOD1
LOD2
LOD3
```

Количество уровней и target polycount задаются профилем проекта.

---

## 25. Baking

Pipeline должен архитектурно поддерживать:

```text
High Poly
   ↓
Low Poly
   ↓
Bake
├── Normal
├── AO
├── Base Color
├── Roughness
└── Metallic
```

В MVP допускается поддержка только сценариев, надёжно выполняемых через Blender.

---

## 26. Rigging

Rigging закладывается в data model и pipeline MVP, но не является обязательной частью первого production milestone.

Asset Registry должен иметь:

```text
rig_status
skeleton
rig_provider
```

Позже это позволит подключить auto-rigging без изменения модели данных.

---

## 27. Animation

Аналогично заранее закладываются:

```text
Animation Set
Animation Clip
Character Rig
Skeleton Mapping
```

Но полноценная AI animation generation относится к следующему этапу.

---

## 28. Asset Versions

Для каждого generation/processing run сохраняется версия:

```text
v1 generated
v2 regenerated
v3 optimized
v4 manual fix
```

Полноценная Git-подобная система не нужна.

Нужно:

- хранить историю;
- переключать current version;
- восстанавливать предыдущий asset.

---

## 29. Provenance

Для каждой версии хранится:

```text
generator
model
model_version
seed
prompt
asset_spec_version
reference_images
generation_parameters
created_at
processing_pipeline
```

Это необходимо для воспроизводимости.

---

## 30. Preview

Приложение должно иметь простой встроенный 3D viewer.

Функции:

- rotate;
- zoom;
- wireframe;
- material preview;
- LOD switch;
- basic lighting;
- display polycount.

Не требуется полноценный 3D editor.

---

## 31. Kanban

Asset Registry должен иметь Kanban view:

```text
Planned
Spec
Ready
Generating
Processing
Review
Approved
Exported
```

---

## 32. AI-native Interface

Критический компонент MVP — MCP Server.

Внешний агент должен иметь возможность подключить систему как tool provider.

Пример:

```text
game.get_project
game.get_design
game.update_design

asset.list
asset.get
asset.create
asset.update
asset.search

asset.generate_spec
asset.generate
asset.optimize
asset.inspect
asset.export

style.get
style.update

jobs.list
jobs.get
```

---

## 33. Agent Workflow

Пример работы Codex:

Пользователь:

> Используй Game Studio MCP. Давай продумаем систему кузницы.

Codex:

```text
get_design()
↓
discuss with user
↓
update_design()
↓
find_missing_assets()
↓
create_asset_specs()
↓
generate_assets()
```

После чего результаты сразу появляются в GUI приложения.

---

## 34. Agent Skill

Помимо MCP должен поставляться готовый Skill/Instruction Pack для AI coding agents.

Например:

```text
skills/
└── game-studio/
    └── SKILL.md
```

Skill объясняет агенту:

- структуру продукта;
- доступные MCP tools;
- workflow изменения GDD;
- правила создания assets;
- правила генерации;
- правила экспорта.

Это позволит пользователю написать:

> Используй Game Studio и помоги мне спроектировать игру.

Без необходимости вручную описывать протокол.

---

## 35. Изменение GDD агентами

Внешние агенты имеют право непосредственно:

- читать GDD;
- изменять GDD;
- создавать assets;
- менять specs;
- запускать generation.

Fine-grained permission model в MVP не требуется.

---

## 36. LLM Layer

Поддерживаем:

```text
Ollama
llama.cpp
OpenAI-compatible API
```

Кроме локальных моделей архитектура не должна запрещать подключение облачных LLM.

---

## 37. LLM Roles

LLM выполняет две задачи.

### Reasoning

```text
Game design
Asset planning
Specification generation
Critique
```

### Orchestration

LLM вызывает tools:

```text
create_asset()
generate_asset()
inspect_asset()
```

При этом непосредственно GPU/Blender команды выполняет backend, а не LLM.

---

## 38. UI

Основной интерфейс — **Project-centric**.

Навигация:

```text
Overview
Game Design
Art Direction
Assets
Generations
Jobs
Settings
```

Справа или снизу доступен постоянный AI Chat / Command Bar.

---

## 39. Technical Architecture

Рекомендуемая архитектура:

```text
                 ┌─────────────────┐
                 │ Desktop / Web UI│
                 └────────┬────────┘
                          │
                 ┌────────▼────────┐
                 │    Rust Core    │
                 │ Application API │
                 └───────┬─────────┘
                         │
          ┌──────────────┼─────────────┐
          │              │             │
      MCP Server      LLM Layer     Job Manager
          │                            │
    AI Agents                         │
                                      ▼
                              Python AI Workers
                                      │
                           ┌──────────┴──────────┐
                           │                     │
                       3D Models             Blender
```

---

## 40. Tech Stack

### Core

**Rust**

Использовать для:

- domain logic;
- project state;
- APIs;
- MCP server;
- job orchestration;
- filesystem;
- asset registry;
- provider management.

### AI Workers

**Python**

Используется рядом с inference слоем:

- PyTorch;
- CUDA;
- Hugging Face;
- 3D generation models.

Rust не должен пытаться заменять Python внутри ML runtime.

### Desktop

Предпочтительно:

**Tauri + web frontend**

Преимущества:

- Rust backend;
- небольшой desktop runtime;
- локальный filesystem access;
- возможность позже переиспользовать frontend для web deployment.

### Frontend

TypeScript.

Допустимо:

- React;
- Vue;
- Svelte.

Конкретный framework выбрать при техническом дизайне.

---

## 41. Storage

Local-first:

```text
SQLite
+
Filesystem
```

Например:

```text
/project.ai/
├── project.db
├── references/
├── generated/
├── processed/
├── previews/
└── cache/
```

Large binaries не складываются в БД.

---

## 42. Server-ready Architecture

Core не должен зависеть от desktop runtime.

В дальнейшем:

```text
Tauri Local
        │
        └── Rust Core

Web
        │
        └── Rust Core Server
```

GPU workers могут работать:

```text
local GPU
remote GPU
server GPU
```

---

## 43. Job System

Тяжёлые операции всегда выполняются как jobs.

Например:

```text
QUEUED
DOWNLOADING_MODEL
GENERATING_REFERENCE
GENERATING_GEOMETRY
GENERATING_TEXTURE
PROCESSING
VALIDATING
READY
FAILED
```

UI показывает текущий этап.

---

## 44. Export

Пользователь задаёт:

```text
Game Engine
Project Path
Assets Path
```

Например:

```text
D:/MyGame/assets/generated/
```

После `Export` система помещает asset непосредственно туда.

Поддерживаем минимум:

```text
GLB / GLTF
FBX
OBJ
```

Основной внутренний формат рекомендуется GLB.

---

## 45. Out of Scope MVP

Не включать как обязательные требования первой версии:

- multiplayer collaboration;
- advanced permission system;
- full 3D editor;
- procedural world generation;
- level editor;
- production-ready animation generation;
- advanced auto-rigging;
- audio generation;
- music generation;
- VFX generation;
- direct engine plugins;
- marketplace;
- cloud SaaS infrastructure.

---

## 46. Definition of MVP Success

Пользователь должен суметь выполнить полностью следующий сценарий:

> Создать новый проект → описать игру текстом → обсудить её с AI → получить структурированный GDD → получить список 3D-ассетов → выбрать ассет → получить автоматически созданную спецификацию → сгенерировать модель локально → автоматически проверить и оптимизировать mesh → посмотреть её → одобрить → положить GLB в папку проекта Godot/Unity/Unreal.

И тот же workflow должен быть доступен внешнему AI-агенту через MCP.

Это и является границей первой полноценной версии.
