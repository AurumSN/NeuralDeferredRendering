# NeuralDeferredRendering

Микросервисная система к научной работе по компьютерной графике: **нейросеть, заменяющая финальный проход
отложенного освещения (deferred shading)**. По данным G-buffer (нормали, позиция, глубина, UV, тип материала)
и параметрам источника света сеть предсказывает итоговое изображение. Вместо цвета и параметров материала
сеть получает только **тип материала** (кирпич, трава, дерево), поэтому текстуру ей приходится восстанавливать самой.

Датасет синтетический: его генерирует `scripts/generate_dataset.py` (трассировка лучей с тенями и Blinn-Phong на numpy),
поэтому у каждого кадра есть точный эталон.

![Примеры кадров датасета](docs/dataset_preview.png)

## Архитектура

```mermaid
flowchart LR
    DS[(data/*.npz)] --> C[Collector]
    C -->|кадры| W[Web Master<br/>API gateway]
    W -->|файлы и записи| S[Storage]
    S --- PG[(PostgreSQL)]
    S --- FS[(файлы:<br/>кадры и веса)]
    W -->|train / render / ablation| M[ML Service]
    M -->|кадры, веса моделей| S
    V[Visualization<br/>веб-интерфейс] -->|/api/*| W
    U((Браузер)) --> V
    U -.->|curl, Swagger| W
```

| Сервис | Роль | Порт на хосте |
|---|---|---|
| **Collector** | отдаёт кадры датасета батчами, имеет курсор и сброс | нет (только внутри сети compose) |
| **Storage** | PostgreSQL (кадры, модели, эксперименты) и файловое хранилище (кадры, веса) | 8001 (для отладки) |
| **ML Service** | обучение, реестр моделей, применение, оценка (PyTorch) | нет |
| **Web Master** | единая точка входа: сценарии, история, проверка состояния системы | **8080** |
| **Visualization** | веб-интерфейс: сравнение результатов, обучение, ablation, данные | **8050** |
| PostgreSQL | база Storage | 5432 |

Сервисы общаются только по REST. Браузер ходит в Visualization, а она по `/api/*` пересылает запросы в Web Master.
Данные хранятся в томах Docker `pg_data`, `file_store` (кадры и веса моделей) и `ml_cache` (кэш ML Service).

## Быстрый старт

Нужны Docker с Docker Compose и Python 3.10+ (для генератора датасета и демо-скрипта).

```bash
pip install numpy pillow                 # для генератора (или: pip install -r requirements.txt)
python scripts/generate_dataset.py       # 300 кадров 128x128 в data/ (больше деталей: --size 256)
cp .env.example .env                     # параметры PostgreSQL (при необходимости измените пароль)
docker compose up -d --build             # первая сборка долгая: ставится PyTorch
```

Дождитесь статуса `healthy` у всех сервисов (`docker compose ps`), затем:

* веб-интерфейс: <http://localhost:8050>
* Swagger Web Master: <http://localhost:8080/docs>, Swagger Storage: <http://localhost:8001/docs>
* состояние системы: `curl localhost:8080/status`

Через интерфейс: вкладка **Data** → *Load batch into Storage* (повторять до загрузки всего датасета) →
вкладка **Train** → *Train* → *Open in Compare*.

### Демонстрация всех сценариев одной командой

```bash
scripts/demo.sh                 # поднимает систему и прогоняет сценарии (Git Bash, WSL, Linux, macOS)
scripts/demo.sh --ablation      # то же + ablation и HTML-отчёт
python scripts/demo.py --help   # если система уже запущена (работает и в PowerShell)
```

Скрипт загружает данные, обучает сеть, рендерит тестовый кадр (сохраняет `reference.png` и `prediction.png`
в `docs/demo_output/`), при `--ablation` строит отчёт и проверяет обработку ошибок.

### Остановка и перезапуск

```bash
docker compose up -d --build     # применить изменения кода (пересобираются только изменённые сервисы)
docker compose restart ml-service  # применить изменения в config.yaml (файлы конфигурации смонтированы в контейнеры)
docker compose down              # остановить; данные в томах сохраняются
docker compose down -v           # остановить и УДАЛИТЬ данные (Storage опустеет, датасет придётся загрузить заново)
```

## Сценарии использования

Все сценарии запускаются через Web Master (`http://localhost:8080`), каждый запуск записывается в таблицу
`experiments` Storage (`GET /experiments`).

| № | Сценарий | Запрос | Что происходит |
|---|---|---|---|
| 1 | **Загрузка данных** | `POST /scenarios/load_data?size=64&reset=false` | Web Master берёт батч у Collector, переносит файлы в Storage с проверкой sha256 и создаёт/обновляет записи о кадрах. Повторная загрузка безопасна (запись обновляется по пути файла). При частичном сбое ответ 207. |
| 2 | **Обучение (ML)** | `POST /scenarios/train`, затем `GET /scenarios/train/{id}?wait_sec=30` | ML Service забирает кадры `train`/`val` из Storage, обучает сеть в фоне, считает метрики на `val` и `test`, сохраняет веса в Storage и регистрирует версию модели. |
| 3 | **Рендер кадра** | `POST /scenarios/render` | Сеть применяется к G-buffer сохранённого кадра. В ответе метрики (PSNR, SSIM, MSE) и PNG предсказания и эталона. |
| 4 | **Ablation (ML)** | `POST /scenarios/ablation`, затем `GET /scenarios/ablation/{id}` | Обучает модель со всеми группами признаков и по разу без каждой группы (одинаковые гиперпараметры и seed). Все варианты регистрируются как модели. |
| 5 | **Отчёт** | `GET /scenarios/report/{id}` (`?format=json`) | HTML-отчёт по запуску `train` или `ablation`: таблица val/test метрик, Δ PSNR относительно полной модели, диаграмма. |

Примеры:

```bash
curl -X POST "localhost:8080/scenarios/load_data?size=64&reset=true"

curl -X POST localhost:8080/scenarios/train -H "content-type: application/json" \
     -d '{"name": "mlp", "epochs": 30, "groups": ["normal", "view", "light", "material", "uv", "depth"]}'
curl "localhost:8080/scenarios/train/1?wait_sec=30"

curl -X POST localhost:8080/scenarios/render -H "content-type: application/json" \
     -d '{"name": "mlp", "frame_id": 1, "include_images": false}'

curl -X POST localhost:8080/scenarios/ablation -H "content-type: application/json" -d '{"epochs": 10}'
```

В PowerShell у `curl` другой синтаксис; используйте `python scripts/demo.py` или Swagger (`/docs`).

## Веб-интерфейс (Visualization)

* **Compare**: эталон, выход сети и карта абсолютной ошибки для выбранных модели и кадра; PSNR, SSIM, MSE.
* **Compare models**: до 8 колонок, в каждой своя модель; можно загрузить сразу все варианты запуска ablation. Лучшая по PSNR модель отмечена.
* **Train**: запуск обучения (имя, архитектура `mlp` или `unet` с параметрами Base, Depth, Hybrid, число Fourier bands, seed, эпохи, lr, loss, группы признаков), прогресс и график потерь.
* **Ablation**: запуск (те же архитектура, Fourier bands и seed), таблица вариантов, история запусков и встроенный отчёт.
* **Data**: состояние Collector и Storage, загрузка батчей, журнал экспериментов.
* В шапке: состояние всех сервисов (обновляется каждые 10 секунд).

## API сервисов

Подробные описания и схемы запросов есть в Swagger (`/docs`) у Web Master и Storage; у остальных сервисов порты наружу не открыты.

**Web Master** (`:8080`): `GET /health`, `GET /status`, `GET /dataset`, `GET /frames`, `GET /experiments`,
`GET /models`, сценарии `POST /scenarios/{load_data,train,render,ablation}`, `GET /scenarios/{train,ablation,report}/{id}`.

**Collector**: `GET /health`, `GET /info`, `GET /batch?size=`, `GET /files/{name}`, `POST /reset`.
Курсор хранится в памяти сервиса; `GET /batch` после конца датасета отвечает 410, `POST /reset` начинает сначала.

**Storage**: CRUD с пагинацией и фильтрами для `/frames`, `/models` (плюс `GET /models/latest?name=`) и `/experiments`;
файловый API `PUT|GET|DELETE /files/{path}`, `GET /files?prefix=` (запись атомарная, целостность по `X-Content-SHA256`).

**ML Service**: `POST /train` (фоновая задача), `GET /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel`,
`GET /models`, `GET /models/{id}`, `DELETE /models/{id}`, `POST /predict`, `POST /evaluate`, `GET /info`, `GET /summary`.

Коды ответов используются единообразно: `200/201/202/204`, `207` (частичный успех), `404`, `409` (конфликт состояния:
занят обучением, датасет исчерпан, у модели нет весов), `413`, `422` (неверные параметры), `502` (сервис-зависимость
недоступна или вернула ошибку), `504` (таймаут).

## Конфигурация

У каждого сервиса есть `config.yaml`, смонтированный в контейнер только для чтения. После правки: `docker compose restart <сервис>`.

| Сервис | Основные параметры |
|---|---|
| все | `service_name`, `port`, `log_file` (логи также доступны в `./logs`) |
| Collector | `dataset_dir`, `file_pattern`, `batch_size`, `max_batch_size` |
| Storage | `db.*` (хост, число повторов подключения), `files_dir`, `max_file_mb` |
| ML Service | `storage_url`, `cache_dir`, `features.groups`, `features.fourier_bands`, `model_defaults.arch/params`, `training.epochs/batch_size/lr/loss/device/feature_cache_gb/seed` (`device` можно переопределить переменной окружения `ML_TRAIN_DEVICE`) |
| Web Master | `services.*` (адреса сервисов), `http.*` (таймауты), `scenarios.*` (период опроса, лимит времени задачи) |
| Visualization | `web_master_url`, `http.*` |

Параметры PostgreSQL задаются в `.env` (образец: `.env.example`).
Значения `training.*` и `features.*` из конфига ML Service используются по умолчанию, запрос `POST /train` может их переопределить.

## Обработка ошибок и надёжность

* Все сервисы отвечают `GET /health`; healthcheck'и в compose определяют порядок запуска. Health Storage проверяет БД,
  ML Service проверяет доступность Storage, статус всей системы показывает `GET /status` Web Master.
* Web Master переводит сбои зависимостей в `502`/`504`, повторяет идемпотентные `GET` при обрыве соединения и записывает
  неудачные запуски сценариев в историю (`status = failed` с текстом ошибки).
* Передача файлов проверяется по sha256 и размеру, запись файлов и весов атомарна (временный файл и переименование).
* Версия модели резервируется до загрузки весов; при сбое загрузки резервирование снимается, а запись без весов считается «не готовой».
* Входные данные проверяются (pydantic): неверные параметры дают `422`, не доходя до обучения.
* Каждый сервис логирует запросы с временем ответа; необработанные исключения превращаются в `500` с записью в лог.

## ML Service

* **Признаки** (38 каналов при `fourier_bands=4`; число каналов uv растёт с числом полос): `normal`, `view`, `light` (направление, затухание, цвет), `material` (one-hot),
  `uv` (с признаками Фурье), `position`, `depth`. Группы выбираются при обучении.
* **Модель**: попиксельный MLP (свёртки 1×1) или U-Net (см. «Архитектуры»); выход через sigmoid. Архитектуры регистрируются в `nets.ARCHITECTURES`.
* **Обучение**: Adam, MSE или L1 с маской геометрии, метрики PSNR и SSIM по пикселям геометрии, выбор лучшей эпохи по val PSNR,
  разбиение train/val/test по **сценам** (в тесте только незнакомые сцены), воспроизводимость по `seed`.
* **Реестр моделей**: метаданные в таблице `models` (версия назначается автоматически), веса в Storage по пути `models/<имя>/v<N>/model.pt`.
  Спецификация модели хранится в `metrics.spec`, поэтому схему БД менять не пришлось.
* **Фон**: одновременно выполняется одна задача обучения; отмена через `POST /jobs/{id}/cancel` внутри ML Service.

### Архитектуры

* `mlp`: попиксельная сеть (свёртки 1x1), параметры `hidden`, `layers`.
* `unet`: U-Net (энкодер-декодер 3x3 со skip-связями) как поставщик контекста, чтобы сеть могла выучить тени. Параметры: `base` (каналы первого уровня, 24), `depth` (число даунсэмплингов, 3), `context` (каналов контекста, 16), `hybrid` (true: голова из 1x1 получает исходные признаки пикселя плюс контекст; false: контекст сразу превращается в цвет), `hidden`, `head_layers`. Размер кадра любой: внутри добавляется padding до кратного 2^depth. `film` (`none` | `global` | `spatial`): FiLM-модуляция признаков U-Net условием, составленным из существующих каналов группы `light` и `position` (новых карт нет). `spatial`: gamma/beta считаются картами на каждом разрешении; `global`: один вектор на кадр (среднее по кадру) -> MLP. Старт тождественен обычному U-Net. Без группы `light` FiLM отключается сам (вариант `no-light` в абляции продолжает работать). Выбор в интерфейсе: вкладки Train и Ablation, поле Architecture. Тест: `python services/ml-service/tests/test_unet.py`.

### GPU

Настройки в `services/ml-service/config.yaml` (секция `training`):

* `device`: `cpu`, `cuda`, `cuda:N` или `auto` (видеокарта, если доступна). Если видеокарта запрошена, но недоступна или в сборке PyTorch нет ядер для неё, сервис не падает, а переходит на CPU и пишет причину в лог и в `GET /info` ML Service (`device_info.warning`).
* `feature_cache_gb`: признаки всех кадров считаются один раз и хранятся тензорами на выбранном устройстве (на GPU обучение больше не ждёт numpy). Если признаки не помещаются в указанный объём, используется медленный режим «на лету»; `0` отключает кэш. Оценка памяти: около `кадры * 41 * H * W * 4` байт для 38 каналов признаков (128x128, 210 кадров ~ 0.5 ГБ; 256x256 ~ 2.1 ГБ; 512x512 ~ 8.4 ГБ).

Запуск в Docker (Docker Desktop с WSL2 или NVIDIA Container Toolkit, актуальный драйвер NVIDIA):

```
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
docker compose exec ml-service python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
docker compose logs ml-service | grep "compute device"     # device, gpu, capability, memory_gb
```

`docker-compose.gpu.yml` собирает образ ML Service с CUDA-сборкой PyTorch (аргументы `TORCH_VERSION`, `TORCH_INDEX`, `PYTHON_VERSION`) и выдаёт контейнеру видеокарту. Для RTX 5080 (Blackwell, sm_120) нужна сборка PyTorch не ниже 2.7 с CUDA 12.8 и выше; версия CUDA Toolkit на хосте для pip-колёс значения не имеет, важен только драйвер. Проверка без Docker:

```
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
```

В списке должно быть `sm_120`. Тесты: `python services/ml-service/tests/test_gpu.py` (на машине с видеокартой дополнительно проверяет CUDA).

## Результаты экспериментов

Датасет 256x256, разбиение по сценам. Значения: PSNR на тестовых (незнакомых) сценах, дБ; запуски выполнены через вкладки Train и Ablation. Это результаты по одному seed (если не указано иное): разница меньше 0,3 дБ лежит в пределах разброса между запусками.

**Вклад групп признаков** (30 эпох, seed 0, в ablation убирается одна группа):

| Вариант | MLP | U-Net (hybrid) |
|---|---|---|
| все признаки | 25,04 | 25,93 |
| без `light` | 17,75 | 17,74 |
| без `material` | 23,18 | 23,62 |
| без `normal` | 22,66 | 24,88 |
| без `view` | 25,14 | 26,45 |
| без `uv` | 25,26 | 26,38 |
| без `position` | 25,11 | 26,42 |
| без `depth` | 25,15 | 26,37 |

Свет, материал и нормали существенно важны; `view`, `uv`, `position`, `depth` по отдельности значимого вклада не дают. U-Net лучше MLP примерно на 1 дБ при тех же условиях.

**Число полос Фурье у uv** (U-Net hybrid, 30 эпох, три seed, среднее PSNR): 0 полос: 26,40; 2: 26,30; 4: 26,11; 8: 26,19. На небольшой модели и 30 эпохах высокие полосы дают периодические артефакты на сфере и стене. При 100 эпохах и более ёмкой модели (`base=32, depth=4`) картина обратная: 10 полос дали 27,84 против 27,43 при 0 полосах, и часть швов кирпича стала воспроизводиться. Эффект зависит от ёмкости модели и длительности обучения.

**FiLM** (модуляция признаков U-Net светом, 100 эпох, `base=32, depth=4`, 10 полос): без FiLM 27,84; `global` 27,77; `spatial` 28,10 и 27,85 в двух запусках. Заметного эффекта на тени FiLM не показал: разница лежит в пределах разброса между запусками.

**Потеря**: L1 даёт заметно более резкие границы теней, чем MSE.

## Тесты

Тесты не требуют запущенных сервисов: зависимости заменены заглушками (`httpx.MockTransport`, SQLite). Зависимости: `pip install -r requirements.txt`.

```bash
python services/ml-service/tests/test_stage1.py       # признаки, клиент Storage, датасет, сеть
python services/ml-service/tests/test_stage2.py       # метрики, обучение, чекпоинты
python services/ml-service/tests/test_stage3.py       # реестр моделей
python services/ml-service/tests/test_stage4.py       # REST API ML Service
python services/ml-service/tests/test_gpu.py          # выбор устройства, кэш признаков (CUDA-часть только при наличии видеокарты)
python services/ml-service/tests/test_unet.py         # U-Net: формы, размеры, контекст, обучение, чекпоинт
(cd services/collector     && PYTHONPATH=. python tests/test_collector.py)
(cd services/storage       && PYTHONPATH=. python tests/test_files.py)
(cd services/web-master    && PYTHONPATH=. python tests/test_scenarios.py && PYTHONPATH=. python tests/test_ml_scenarios.py)
(cd services/visualization && PYTHONPATH=. python tests/test_visualization.py)
```

Тесты ML Service сами создают маленький датасет через `scripts/generate_dataset.py`. Успешный тест печатает `ALL OK`. В PowerShell вместо `PYTHONPATH=. python ...` используйте `$env:PYTHONPATH="."; python ...`.

## Структура репозитория

```
data/                    датасет (*.npz, не хранится в git)
docs/                    иллюстрации и результаты демонстрации
scripts/
  generate_dataset.py    генератор синтетического датасета
  demo.py, demo.sh       демонстрация всех сценариев
services/
  collector/             Collector      (app/, config.yaml, Dockerfile, requirements.txt, tests/)
  storage/               Storage
  ml-service/            ML Service     (app/: features, nets, training, registry, trainer, jobs, api, ...)
  web-master/            Web Master     (app/: scenarios, ml_scenarios, report, clients, data, ...)
  visualization/         Visualization  (app/static/index.html: интерфейс)
docker-compose.yml
docker-compose.gpu.yml      дополнение для обучения на видеокарте
.env.example
requirements.txt         зависимости для генератора и тестов вне Docker
```

## Ограничения и планы

* Попиксельный MLP не видит соседних пикселей и не воспроизводит тени от соседней геометрии. U-Net с контекстом воспроизводит мягкие тени, но резкие границы теней и тонкие швы кирпича остаются размытыми; потеря L1 даёт более резкие тени, чем MSE.
* Одновременно выполняется одна задача обучения и один запуск ablation. Фоновые задачи живут в памяти процесса и теряются при перезапуске сервиса.
* Реализованы: обучение на GPU, U-Net (`arch: unet`), датасет 256x256. Планы: зеркальный материал, обучаемый кодировщик материала, автоматический прогон нескольких seed.
