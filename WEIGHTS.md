# Источники весов

## Основной чекпойнт

Файл `weights/best.pt` извлечён из локального архива `results.zip` вместе с `validation/frozen.json` и `validation/metrics.json`. Это YOLO11n detect после 60 эпох с классами `apple`, `banana`, `pear`, `orange`. Проверенный SHA-256 — `c9a9c23a28644beda249b31c0dbd0747c9531aa3a87803309c754c00375a767c`. Зафиксированные параметры — 640 px, confidence 0,60, NMS IoU 0,65, max_det 300. Методика прогона хранится в [ноутбуке проекта](fruit_yolo_kaggle.ipynb), входы описаны в [Kaggle-датасете](https://www.kaggle.com/datasets/gusevatr/fruit-4-class-dataset). Публичный URL именно этого файла весов не подтверждён.

Чтобы восстановить эти файлы из своего архива, выполните команды из корня проекта:

~~~powershell
$archive = Join-Path $env:USERPROFILE 'Downloads/results.zip'
New-Item -ItemType Directory -Force weights | Out-Null
tar -xf $archive -C weights --strip-components=1 baseline/best.pt validation/frozen.json validation/metrics.json
Get-FileHash weights/best.pt -Algorithm SHA256
~~~

## Внешние кандидаты

| Файл | Происхождение и условия | Классы |
| --- | --- | --- |
| `yolo11n-coco.pt` | Ultralytics YOLO11n detect, COCO. [Файл релиза](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) · [AGPL-3.0 / Enterprise](https://docs.ultralytics.com/models/yolo11/) | 80 классов COCO, из корзины `apple`, `banana`, `orange`. |
| `yolo11n-seg-coco.pt` | Ultralytics YOLO11n-seg, COCO-Seg. [Файл релиза](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt) · [AGPL-3.0 / Enterprise](https://docs.ultralytics.com/models/yolo11/) | 80 классов COCO, из корзины `apple`, `banana`, `orange`. |

~~~powershell
New-Item -ItemType Directory -Force weights/candidates | Out-Null
curl.exe -fL 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt' -o weights/candidates/yolo11n-coco.pt
curl.exe -fL 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt' -o weights/candidates/yolo11n-seg-coco.pt
Get-FileHash weights/candidates/*.pt -Algorithm SHA256
~~~

- `yolo11n-coco.pt` — `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.
- `yolo11n-seg-coco.pt` — `55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152`.

### Сравнение на локальной разметке

Три модели загрузились в Ultralytics 8.3.228. Инференс выполнен на 16 одних и тех же локальных кадрах `detect/val`, включая четыре кадра с пустой разметкой. Выборка собрана по имени файла до покрытия хотя бы трёх кадров на каждый класс и четырёх фоновых. Настройки общие — 640 px, confidence 0,60, NMS IoU 0,65, CPU с двумя потоками. Медиана измерена после первого инференса и включает обработку результата. Сопоставимые MAE и точный счёт рассчитаны для яблок, бананов и апельсинов.

| Чекпойнт | Детекции базовых классов | Маски базовых классов | MAE на класс и кадр | Точный счёт | Медиана, мс |
| --- | ---: | ---: | ---: | ---: | ---: |
| `best.pt` | 47 | 0 | 0,292 | 68,75% | 41,9 |
| `yolo11n-coco.pt` | 29 | 0 | 0,583 | 50,00% | 38,9 |
| `yolo11n-seg-coco.pt` | 26 | 26 | 0,604 | 50,00% | 65,3 |

Основной `best.pt` покрывает четыре класса. На этой же выборке его MAE по всем четырём классам составил 0,234, точный состав совпал на 10 из 16 кадров, mAP50 — 0,849, mAP50:95 — 0,699, Macro F1 — 0,749.

| Класс | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| `apple` | 0,750 | 0,500 | 0,600 |
| `banana` | 1,000 | 0,750 | 0,857 |
| `pear` | 0,750 | 0,600 | 0,667 |
| `orange` | 0,861 | 0,886 | 0,873 |

Отчёт из архива весов относится к 295 кадрам исходного validation. Официальный набор организаторов не использовался.

### Kaggle Output и репозитории авторов

| Ноутбук | Что удалось проверить |
| --- | --- |
| [Fruit Detection using YOLOV8s](https://www.kaggle.com/code/lojaaainmohaaamed/fruit-detection-using-yolov8s/output) | YOLOv8s по заголовку, Apache 2.0 для ноутбука. Файл и классы чекпойнта не подтверждены. |
| [fruits_detection_YOLO](https://www.kaggle.com/code/mousumisarkar94/fruits-detection-yolo/output) | 500 файлов в публичном описании, Apache 2.0 для ноутбука. Состав файлов и классы чекпойнта не подтверждены. |
| [YOLOv8 Object Detection](https://www.kaggle.com/code/sadiarajpootkhan/yolov8-object-detection/output) | YOLOv8, вход Fruits by YOLO – Fruits Detection, 97 файлов в публичном описании, Apache 2.0 для ноутбука. Файл весов и его классы не подтверждены. |
| [Fruit Ripeness Detector](https://www.kaggle.com/code/killa92/map-0-62-fruit-ripeness-detector-yolo26/output) | YOLO26, 22 выходных файла в публичном описании, Apache 2.0 для ноутбука. Список классов и совместимость весов не подтверждены. |

Output показывал CAPTCHA, а официальный `kaggle kernels files` потребовал авторизацию. Для повторной проверки после входа запросите список файлов и загрузите только выбранный чекпойнт. Уточните лицензию самого файла у автора. [Документация Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)

~~~powershell
kaggle kernels files sadiarajpootkhan/yolov8-object-detection --page-size 200
kaggle kernels output sadiarajpootkhan/yolov8-object-detection --file-pattern '^ПУТЬ_ИЗ_СПИСКА/имя\.pt$' -p weights/candidates
~~~

У [mark-360/Fruit-Detection](https://github.com/mark-360/Fruit-Detection) найдены два `.pt` в ветке main, у [Blink-emines/fruit_sorter](https://github.com/Blink-emines/fruit_sorter) — один, у обоих списки релизов пусты и лицензия весов не подтверждена. У [fruit-instance-segmentation-system](https://github.com/Soufiane-JADDA/fruit-instance-segmentation-system) указан AGPL-3.0, в Git-дереве и релизах файлов `.pt` нет. Эти файлы не использовались.

## Расширенный режим и контуры

- **`extended.pt`** — [Piyu12/fruit-veg-yolo11m-detector](https://huggingface.co/Piyu12/fruit-veg-yolo11m-detector), AGPL-3.0, YOLO11m на 35 классах овощей и фруктов. SHA-256 `499ccee2169731363de26146d9989942c27f3849f64509e0b5190cbd1c679c19`. Приложение показывает фруктовые классы из метаданных модели. Базовую корзину в этом режиме по-прежнему считает `best.pt`.
- **`mobile_sam.pt`** — [MobileSAM из Ultralytics Assets](https://github.com/ultralytics/assets/releases/download/v8.3.0/mobile_sam.pt). SHA-256 `6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f`. Маски получены по рамкам детектора. На контрольном фото построены четыре контура.
- **`johnatanvq-yolo11s.pt`** — [веса предложенного проекта](https://huggingface.co/johnatanvq/fruits-yolo-model), SHA-256 `7bb952a624a3d9577addab1df4b32088a035bc62934f4ed85591a5650797503d`. Фактические классы — яблоко, морковь и апельсин. На 100 локальных кадрах MAE для яблок и апельсинов составил 1,355 против 0,670 у `best.pt` с порогом 0,45. Из примера взят подход с независимым видеопотоком и обработкой свежих кадров. [Репозиторий автора](https://github.com/Johnatanvq/fruits_detection_model)

Для подбора рабочего порога использованы 100 размеченных кадров и их версии с уменьшением до 480 px, затемнением и лёгким размытием. На исходных кадрах порог 0,45 снизил MAE с 0,468 до 0,398 и изменил долю точного состава с 56% до 52%. На имитации камеры порог 0,35 снизил MAE с 0,512 до 0,422 и повысил долю точного состава с 53% до 55%. Эти цифры относятся к указанному поднабору.
