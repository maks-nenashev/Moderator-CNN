# STATE: General Visual Search Layer (`other` / 768D)

> Snapshot: **2026-12-25** | Repos: `Moderator-CNN` + `app_search` (Ruby 3.3.0 / Rails 7.0.8.7)  
> Status: **OPERATIONAL (calibrated baseline)** — специализированный (384D) и универсальный (768D) контуры работают параллельно.

---

## 1. Назначение и архитектура

Двухуровневый визуальный поиск для `things`:

1. **Профильный контур (`384D`, `bicycle | motorcycle | bag | jewelry`)**
   - Детектор + кроп + локальные признаки; устойчив к смене ракурса (фас ↔ профиль).
   - Использует таблицу `virs_signatures` и `VirsThingAdapter`.
   - Основной выбор, если категория известна.

2. **Универсальный контур (`768D`, `other`)**
   - Модель: **`DINOv2 ViT-B/14 reg4`**, глобальный вектор по кадру целиком (без профильного детектора).
   - Стратегия загрузки: **lazy initialization** (холодный старт на CPU ≈ `2.95 s`, не мешает старту `uvicorn`).
   - Использует таблицу `general_visual_signatures` и `GeneralVisualAdapter`.
   - Предназначен для любых предметов вне 4 профильных категорий.

---

## 2. Сторона `Moderator-CNN` (`http://127.0.0.1:8001`)

### Версия и эндпоинты
- Runtime: `uvicorn`, CNN Engine **v2.0.0**.
- `GET /api/v1/items/meta`
  - Возвращает `supported_categories: ['bicycle', 'motorcycle', 'bag', 'jewelry', 'other']`.
  - Метаданные `feature_spaces.other`:
    ```json
    {
      "namespace": "virs.other.global.v1.0f543f3eb4ec318e5414e7d8670a2b8ccd478cb18e18df88691b8dfb81952966",
      "dimensions": 768,
      "match_min_similarity": null
    }
    ```
- `POST /api/v1/items/analyze`
  - Form-data: `category=other`, `image=<binary>`.
  - Успешный ответ: `200 OK`, `status: "processed"`, `category: "other"`, `image: { sha256, width, height }`, `features[0]` с `embedding` (768 float, L2-нормализованный), `feature_type: "global_visual"`, `model_id`, `model_version`, `checkpoint_sha256`, `preprocessing_version`.

### Важно
- `match_min_similarity` на сервере сейчас **`null`** (калибровка на стороне `app_search` через `DEFAULT_MIN_SIMILARITY = 0.80`).
- При необходимости централизовать порог на стороне ML-сервиса достаточно начать отдавать число в `match_min_similarity` — `GeneralVisualAdapter` автоматически даст ему приоритет над локальным дефолтом.

---

## 3. Сторона `app_search` (Rails)

### Флаги `.env` (только включение/выключение, без калибровки)
```env
VIRS_SEARCH_ENABLED=true
ANIMAL_SEARCH_ENABLED=true
VIRS_GENERAL_ENABLED=true
