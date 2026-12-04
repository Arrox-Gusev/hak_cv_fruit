# Фруктовая корзина

Локальная проверка корзины для хакатона «Еда и напитки». Приложение считает каждый видимый плод в текущем кадре. Подтверждение сохраняется, когда непустая цель точно совпала с камерой на нескольких последовательных обработанных кадрах и удержалась заданное время.

| ID задания | Имя класса | Интерфейс |
|---|---|---|
| 1 | apple | Яблоки |
| 2 | banana | Бананы |
| 3 | pear | Груши |
| 4 | orange | Апельсины |

Индексы YOLO берутся из YAML и имён классов загруженной модели. Каждый различимый банан в связке размечается отдельно. Рамка охватывает видимую часть плода. Мандарины, лимоны, плоды на экране или упаковке не входят в счёт апельсинов и других базовых классов. Фактическое соблюдение этих правил моделью проверяется на данных.

## Запуск через Docker Compose

Положите обученный **best.pt** в **weights/best.pt**. Для воспроизведения рабочей точки из validation положите **frozen.json** в **weights/frozen.json**, затем добавьте в **.env** строку **INFERENCE_FROZEN=/models/frozen.json**. Приложение использует хеш и параметры из этого файла. В стандартной конфигурации сохраняется порог 0,25 из **config/baseline.json**.

~~~powershell
Copy-Item .env.example .env
New-Item -ItemType Directory -Force weights
docker compose up -d --wait postgres
docker compose build app inference
docker compose run --rm app alembic upgrade head
docker compose up -d app inference
~~~

Откройте **http://localhost:8000**. Первый build устанавливает зависимости и получает образы. На хост публикуется порт **app** на loopback. PostgreSQL хранит данные в томе **fruit_data**. Значения пароля в примере предназначены для локального запуска. При изменении пароля обновите также **DATABASE_URL** и URL-кодируйте специальные символы в пароле.

Для внешнего PostgreSQL укажите **DATABASE_URL** с адресом, доступным из контейнера, и выполняйте команды отдельно.

~~~powershell
docker compose build app inference
docker compose run --rm --no-deps app alembic upgrade head
docker compose up -d --no-deps app inference
~~~

Для камеры на телефоне откройте **app** через доступный телефону HTTPS-адрес с доверенным сертификатом и прокси к **app**. Браузеры разрешают захват на localhost и в защищённом контексте. Камера запрашивается после нажатия кнопки. Для телефона по умолчанию запрашивается задняя камера, если доступно несколько устройств, их можно переключать.

## Запуск с установленным PostgreSQL без контейнеров

Используйте Python 3.12. Создайте пустую БД **fruitbasket** и пользователя с правами на её схему. Эти команды запускаются вручную.

~~~powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt -r requirements-inference.txt
$env:DATABASE_URL = 'postgresql+psycopg://fruit:YOUR_PASSWORD@127.0.0.1:5432/fruitbasket'
$env:CORE_WEIGHTS = 'weights/best.pt'
$env:INFERENCE_FROZEN = 'weights/frozen.json'
python -m alembic upgrade head
python -m uvicorn fruitbasket.inference:api --host 127.0.0.1 --port 8001
~~~

Во втором терминале активируйте то же окружение, задайте ту же **DATABASE_URL** и запустите **app**.

~~~powershell
.venv\Scripts\Activate.ps1
$env:DATABASE_URL = 'postgresql+psycopg://fruit:YOUR_PASSWORD@127.0.0.1:5432/fruitbasket'
$env:INFERENCE_URL = 'http://127.0.0.1:8001'
python -m uvicorn fruitbasket.app:create_app --factory --host 127.0.0.1 --port 8000
~~~

Если **frozen.json** ещё отсутствует, оставьте **INFERENCE_FROZEN** пустой переменной для базовой конфигурации. Файл инференса можно задать отдельно через **INFERENCE_CONFIG**. Для диагностики **GET /health** показывает готовность модели и PostgreSQL. При остановке inference сохранённая история и экспорт доступны через работающий app и PostgreSQL.

## Пятиминутная защита

1. Нажмите **Загрузить фото** и выберите JPEG. Покажите рамки, класс, уверенность и четыре счётчика. При желании нажмите **Сохранить кадр**.
2. Задайте цель, например 2 яблока, 3 банана, 1 грушу и 0 апельсинов. Включите камеру и положите в кадр неполный набор. Покажите недостачу, затем кратко положите лишний фрукт, чтобы показать избыток.
3. Соберите точный состав и удерживайте его перед камерой. По умолчанию нужны минимум три обработанных кадра и секунда между первым и последним точным совпадением. После «Набор собран» подержите корзину в кадре ещё несколько секунд и покажите, что подтверждение одно.
4. Нажмите **Открыть подтверждение**. Покажите снимок, счёт, состав и модель. Скачайте JSON записи или всей истории. Изображение хранится в PostgreSQL, экспорт ссылается на него через **image_url** и содержит его SHA-256.
5. При наличии времени введите массы съедобных частей в КБЖУ и сохраните расчёт. Справочные значения на 100 г записаны локально, результат и ссылки на продукты входят в JSON. [USDA FoodData Central](https://fdc.nal.usda.gov/)

Изменение камеры, режима, цели или окна устойчивости начинает новую попытку. Кнопка **Новая проверка** сохраняет параметры цели и повторно разрешает автоснимок. **Рамки** и **Контуры** меняют отображение. Маски появляются после подключения сегментационных весов и не участвуют в основном подсчёте.

## Сервисы и HTTP-контракт

**app** обслуживает браузер и владеет схемой PostgreSQL. **inference** загружает настроенные модели один раз при старте процесса и не подключается к БД. Используйте один worker app для временного предпросмотра и состояния живой попытки.

| Вызов | Данные и результат |
|---|---|
| app → inference **GET /live**, **GET /ready**, **GET /models** | Процесс, готовность основного детектора, список профилей, классы и состояние сегментации. |
| app → inference **POST /v1/predict?frame_id=UUID&profile=core** | Тело **image/jpeg**. Ответ содержит **frame_id**, **sha256** тела, **width**, **height**, **model**, **classes**, **detections**, **contours**, **mask_model**. |
| Браузер → app **POST /api/frames** | JPEG или PNG как **application/octet-stream**. Для камеры также **attempt_id** и возрастающий **sequence**. |
| Браузер → app **POST /api/frames/{frame_id}/save** | Сохранение выбранного временного кадра. |
| Браузер → app **POST /api/attempts/{attempt_id}/save** | **{"frame_id":"…"}** для первого устойчивого совпадения. Повторы возвращают один ID снимка. |

**xyxy** и вершины полигонов в пикселях EXIF-нормализованного кадра. Палитра привязана к классам. **index** соответствует внутреннему индексу модели, **id** соответствует заданию и равен null у расширенных классов. Идентификатор модели содержит SHA-256 чекпойнта. App проверяет SHA-256, UUID и размеры результата перед сохранением. Кадр, метаданные, счётчики и цель записываются одной транзакцией. Уникальный ключ **auto:attempt_id** предотвращает дубли даже на уровне БД. Временные кадры хранятся ограниченным буфером в памяти. Сохранённые записи переживают перезапуск.

Для дополнительных профилей положите файлы в **weights/** и задайте **EXTENDED_WEIGHTS**, **CORE_SEG_WEIGHTS** или **EXTENDED_SEG_WEIGHTS**. **EXTENDED_DATASET_YAML** может указывать на YAML расширенного детектора, например **/models/detect_extended.yaml**. При наличии YAML сервис проверяет порядок всех его классов против весов и показывает реестр даже до подключения расширенного детектора. **ADMISSION_CONFIG** помечает допущенные классы. Расширенный профиль поставляется с пустым списком допуска до измерения качества.

Тестовая имитация включается только явной переменной **INFERENCE_TEST_MODE=1** в сервисе inference. Интерфейс и сохранённая модель помечаются как тестовые. Зелёный верхний левый угол образца даёт 2 яблока и 1 банан, красный даёт 1 яблоко и 1 банан, синий даёт 3 яблока и 1 банан. Для имитации с сохранением запускайте Compose с отдельным тестовым проектом и своим томом PostgreSQL.

## Kaggle

1. Импортируйте **fruit_yolo_kaggle.ipynb**. Через **Add Input** добавьте **gusevatr/fruit-4-class-dataset**. Для обучения отдельно подключите **yolo11n.pt** из релиза YOLO11 как Kaggle Model или Dataset Input. В ячейке настроек внесите точный **START_WEIGHTS** из панели файлов. [Датасет Kaggle](https://www.kaggle.com/datasets/gusevatr/fruit-4-class-dataset) · [Официальный релиз весов YOLO11](https://github.com/ultralytics/assets/releases/tag/v8.3.0)
2. Выполните ячейки с флагами **False**. Предпросмотр покажет структуру **detect**, экземпляры по классам и сцены с рамками. При неоднозначном расположении назначьте **DATASET_ROOT** и **DATA_YAML**. Сверьте **metadata/**. Для аудита серий укажите **SERIES_CSV**, таблицу с **image,series** и необязательными **source,label_status,tags**. Пути в **image** относительны корня датасета. Несколько тегов разделяются **|**. Для Kitchen, переданного отдельно, пути относительны **KITCHEN_IMAGES**. Флаг **RUN_SEGMENT_PREVIEW** показывает совмещённые фото и маски до и после синхронного отражения.
3. Включите **RUN_FULL_AUDIT**, чтобы прочитать и проверить кадры и пересечения. При отсутствующей или частичной разметке исправьте корпус до обучения. В версии, описанной в ТЗ, заявлено 3528 train, 295 val и 79 Kitchen. Используйте фактический отчёт подключённой версии для протокола защиты.
4. Для запуска включите GPU в настройках Kaggle и подготовьте окружение с **ultralytics==8.3.228**. При наличии локального набора wheel используйте **pip install --no-index --find-links /kaggle/input/… ultralytics==8.3.228** вручную. **RUN_SMOKE** запускает один epoch в отдельной папке. Затем снимите его и включите **RUN_TRAIN**. Базовый детектор YOLO11n запускается при 640 px, seed 42, максимум 60 эпох и patience 12. Отключены AMP-проверка стороннего чекпойнта, автозагрузка шрифтов, автоустановка и интеграции отслеживания.
5. После обучения снимите **RUN_TRAIN**, включите **RUN_VAL** и выполните ячейку оценки. Она подберёт порог уверенности, зафиксирует SHA-256 и сформирует **validation/frozen.json**. Для внешней проверки укажите проверенный Kitchen-каталог, если его путь отсутствует в YAML, и включите **RUN_KITCHEN**. Для отдельного порядка индексов задайте **KITCHEN_LABEL_YAML**. Kitchen оценивает только яблоки и апельсины. У груши и банана отдельной оценки Kitchen нет.
6. Возьмите из **/kaggle/working/baseline** файл **best.pt**, из **/kaggle/working/validation** файл **frozen.json**, положите их в **weights/** и включите **INFERENCE_FROZEN**. Сохраняются конфигурация, компактный лог, CSV эпох, метрики и до восьми небольших диагностических кадров. Исходные изображения продолжают читаться из **/kaggle/input**.
7. Для организаторского прогона зафиксируйте **best.pt** и **frozen.json** до просмотра теста. Укажите **ORGANIZER_IMAGES**, включите **RUN_ORGANIZER**. JSONL содержит строку для каждого изображения, включая пустые предсказания и помеченные ошибки чтения. Метрики отмечены **not_evaluated**.

После baseline запустите **EXPERIMENT** отдельно. Сравните 640 и 800 на одном validation при пропусках мелких или перекрытых объектов, затем отдельным прогоном IoU NMS 0,65 и 0,75. При наличии ресурсов сравните YOLO11n и YOLO11s. Для срезов используйте теги **banana_bunch**, **indoor_pear**, **similar_citrus**, **packaging**, **screen**, **background**, а также автоматически вычисляемые **multiple_bananas**, **overlapping_boxes**, **empty_annotation**. При отсутствии размеченного среза он отсутствует в отчёте. Сравните exact count, MAE и задержку до переноса новой конфигурации в приложение.

### Данные и измерения

- Open Images V7 задаёт основную разметку. Строки с **GroupOf** не трактуются как отдельный плод. При сохранении статуса в **metadata/** перенесите его в **label_status**. FruitSeg30 проверяйте на совпадение масок с фото и разделение соприкасающихся экземпляров. Johnatanvq Fruits добавляет яблоки и апельсины, Pear640 преимущественно показывает садовые груши, набор стадий спелости бананов преимущественно показывает одиночные экземпляры.
- Пустой существующий TXT учитывается как фон. Отсутствующие, повреждённые или помеченные как частичные аннотации выводятся отдельно. Неизвестные серии остаются отмечены в аудите. Пересечения серий считаются только там, где известен идентификатор. Для поиска точных дублей полный аудит сравнивает декодированные пиксели, дополнительно выводятся кандидаты по визуальному хешу. Подтвердите принадлежность связанных кадров и аугментаций одному сплиту по исходным сериям. Если балансируете классы, меняйте только train после разделения.
- Рабочий IoU сопоставления 0,50. NMS использует отдельный порог. Подбор confidence выполняется на validation по exact count, затем MAE и Macro F1. AP считается при confidence floor 0,001, по 101 точке PR и IoU 0,50–0,95 с шагом 0,05. Классы без GT исключаются из усреднения AP и явно помечаются. MAE количества усредняется по кадрам и оцениваемым классам, отдельно сохраняется суммарная ошибка на кадр.
- Этапы аудита, обучения и выгрузки вдохновлены примерами, перечисленными в ТЗ. [Пакетный инференс](https://www.kaggle.com/code/xhlulu/intro-to-tf-hub-for-object-detection) · [Ultralytics YOLO](https://www.kaggle.com/code/glennjocherultralytics/ultralytics-yolov8-notebook) · [Аудит датасета](https://www.kaggle.com/code/romaneyvazov/object-detection-with-yolo) · [FruitSeg30 EDA](https://www.kaggle.com/code/mohuaakter/eda-and-data-prep/notebook)

### CLI для подключённых локальных файлов

Ни одна команда не получает данные или веса автоматически. Для локального аудита используйте уже имеющийся экспорт, например **data/fruit-4-class-dataset**. **--segment** включает проверку полигонов для YAML из **segment** или **segment_extended**.

~~~powershell
python -m tools.ml audit --root data/fruit-4-class-dataset --data data/fruit-4-class-dataset/detect/data.yaml --full --output runs/data-audit.json
python -m tools.ml train --data data/fruit-4-class-dataset/detect/data.yaml --weights weights/yolo11n.pt --device cpu --smoke --output runs/smoke
python -m tools.ml evaluate --data data/fruit-4-class-dataset/detect/data.yaml --weights weights/best.pt --select-threshold --output runs/validation
python -m tools.ml evaluate --data data/fruit-4-class-dataset/detect/data.yaml --weights weights/best.pt --split kitchen --images data/Kitchen/images --frozen runs/validation/frozen.json --output runs/kitchen
python -m tools.ml predict --images data/organizer --weights weights/best.pt --frozen runs/validation/frozen.json --output runs/organizer/predictions.jsonl
~~~

## Тесты и статус

~~~powershell
python -m pip install -r requirements-light.txt
python -m unittest discover -s tests -v
node --test tests/camera.test.mjs
python -m tools.make_notebook --check
~~~

Для интеграционного прогона установите **requirements-app.txt**, создайте отдельную PostgreSQL БД с именем, заканчивающимся на **_test**, и задайте **TEST_DATABASE_URL**. Тест применяет Alembic и проверяет сохранение кадра, историю и экспорт после перезапуска, повторы HTTP-запросов и конкурентные записи с одним ключом PostgreSQL.

~~~powershell
$env:TEST_DATABASE_URL = 'postgresql+psycopg://fruit:YOUR_PASSWORD@127.0.0.1:5432/fruitbasket_test'
python -m unittest discover -s tests -p test_postgres.py -v
~~~

В Codex пройдены лёгкие тесты PNG и JPEG с EXIF, ID, счёта, недостачи и избытка, устойчивости, пустого заказа, привязки и единственного автокадра с детерминированным ответом. Проверены сериализация запросов камеры и отбрасывание устаревшего кадра, аудит мини-датасета, формулы метрик и хеш чекпойнта. Предпросмотр ноутбука выполнен на двух синтетических кадрах. Живая камера браузера в двухсервисной конфигурации с имитацией требует ручного прогона. Для камеры с реальными весами, обучения и метрик качества нужны входы Kaggle. Интеграция PostgreSQL пропущена в окружении без **TEST_DATABASE_URL** и установленного FastAPI/SQLAlchemy. Workflow **Light tests** запускается вручную из Actions и использует только лёгкие зависимости.

## Git

Рабочая ветка **codex/fruit-basket**. Когда известен адрес существующего репозитория и разрешён push, проверьте remote и состав коммита.

~~~powershell
git remote -v
git ls-tree -r --name-only HEAD
git remote add origin 'https://github.com/OWNER/REPO.git'
git push -u origin codex/fruit-basket
~~~

Для draft PR нужна существующая базовая ветка на GitHub. В описании PR перечислите реализованные сценарии, прошедшие проверки и ручные этапы Kaggle.
