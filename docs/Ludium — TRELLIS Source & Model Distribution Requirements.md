# TRELLIS Source & Model Distribution

## 1. Версия TRELLIS для MVP

Для MVP Ludium используется:

**Microsoft TRELLIS (original)**

Не использовать TRELLIS.2 как baseline MVP.

Причина: оригинальный TRELLIS официально рассчитан на NVIDIA GPU с минимум 16 GB VRAM, что соответствует целевой RTX 4080 16 GB. TRELLIS.2 — существенно более крупная 4B-модель, официально проверенная прежде всего на A100/H100, поэтому её можно рассматривать позже как Quality Profile.

---

# 2. Источник исходного кода

Исходный код TRELLIS загружается только из официального репозитория Microsoft:

`https://github.com/microsoft/TRELLIS`

Repository:

`microsoft/TRELLIS`

При сборке production/dev image запрещено использовать случайные fork-репозитории.

Официальная установка TRELLIS также предполагает clone с submodules:

`git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git`



---

# 3. Version Pinning

Запрещено постоянно собирать Ludium из:

`microsoft/TRELLIS@main`

Для воспроизводимой сборки необходимо зафиксировать конкретный Git commit:

`TRELLIS_GIT_COMMIT=<pinned commit SHA>`

После того как текущая интеграция успешно проходит Ludium benchmark, используемый commit становится частью версии runtime.

Обновление TRELLIS выполняется отдельно и требует повторного regression test.

---

# 4. Основная модель MVP

Для генерации 3D используется официальный checkpoint:

**microsoft/TRELLIS-image-large**

Hugging Face repository:

`microsoft/TRELLIS-image-large`

Это официальная image-conditioned модель Microsoft размером около 1.2B параметров. Репозиторий модели занимает около 3.3 GB.

---

# 5. Почему image-large

Для Ludium основной pipeline должен быть:

`Text description`
→
`reference image`
→
`TRELLIS image-to-3D`
→
`3D asset`

а не:

`Text`
→
`TRELLIS text-to-3D`

Microsoft прямо рекомендует для более качественной 3D-генерации сначала получать изображение, а затем использовать image-conditioned TRELLIS.

Таким образом основной 3D pipeline Ludium:

`User prompt`
→
`LLM creates asset specification`
→
`Image generation`
→
`TRELLIS-image-large`
→
`Mesh / textured 3D asset`

---

# 6. Model Download

Weights скачиваются с официального Hugging Face repository:

`microsoft/TRELLIS-image-large`

Через:

`TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")`

или предварительно через `huggingface_hub`.

Официальный TRELLIS поддерживает оба варианта:

- загрузка непосредственно с Hugging Face;
- загрузка модели из локальной директории.

---

# 7. Persistent Model Cache

Weights не должны находиться внутри Docker image.

Модель хранится в persistent volume:

`trellis-models:/models`

Целевая схема:

`Hugging Face`
→
`microsoft/TRELLIS-image-large`
→
`/models`
→
`trellis-models Docker volume`

Первый запуск:

- проверка наличия модели;
- download при отсутствии;
- сохранение в `/models`.

Последующие запуски:

- только локальная загрузка;
- повторное скачивание не требуется.

---

# 8. Model Revision Pinning

Hugging Face model также должен иметь фиксированную revision.

Не использовать бесконтрольно:

`revision="main"`

Runtime configuration должна содержать:

`TRELLIS_MODEL_ID=microsoft/TRELLIS-image-large`

`TRELLIS_MODEL_REVISION=<pinned revision>`

Это защищает Ludium от незаметного изменения checkpoint/config upstream.

---

# 9. Docker Environment

TRELLIS worker должен получать configuration через environment:

`TRELLIS_MODEL_ID=microsoft/TRELLIS-image-large`

`TRELLIS_MODEL_REVISION=<pinned revision>`

`MODEL_CACHE_DIR=/models`

`HF_HOME=/models/huggingface`

Пример:

```yaml
environment:
  CUDA_VISIBLE_DEVICES: "0"

  TRELLIS_MODEL_ID: "microsoft/TRELLIS-image-large"
  TRELLIS_MODEL_REVISION: "<pinned-revision>"

  MODEL_CACHE_DIR: "/models"
  HF_HOME: "/models/huggingface"

  OUTPUT_DIR: "/outputs"

  PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True"
```

---

# 10. Source Code vs Weights

Необходимо строго разделять:

**TRELLIS source code**

`github.com/microsoft/TRELLIS`

→ входит в Docker image.

**TRELLIS weights**

`huggingface.co/microsoft/TRELLIS-image-large`

→ хранятся в persistent Docker volume.

Таким образом:

```text
Docker Image
│
├── Ludium TRELLIS worker
├── Microsoft TRELLIS source
└── Python/CUDA dependencies


Docker Volume
│
└── microsoft/TRELLIS-image-large weights
```

---

# 11. Download Policy

Разрешённые источники TRELLIS в MVP:

1. **GitHub — Microsoft official repository**
   `microsoft/TRELLIS`

2. **Hugging Face — Microsoft official model**
   `microsoft/TRELLIS-image-large`

Не использовать автоматически:

- community forks;
- unofficial repacks;
- third-party checkpoints;
- modified Docker images;
- mirror repositories.

Такие варианты могут быть добавлены позже только как отдельные runtime profiles.

---

# 12. Зафиксированное решение

Для Ludium MVP:

`TRELLIS implementation`
→ `microsoft/TRELLIS`

`TRELLIS model`
→ `microsoft/TRELLIS-image-large`

`Source distribution`
→ `GitHub`

`Model distribution`
→ `Hugging Face`

`Model storage`
→ `/models` persistent volume

`GPU loading`
→ only on demand

`VRAM lifecycle`
→ isolated generation process

`Target GPU`
→ RTX 4080 16 GB