# Данные и воспроизводимость

## Актуальное состояние HaGRID

Текущий корпус: Original=4000, Manual=200 (203 BBox), Synthetic=4000:
1980 geometric + 1992 photometric + 28 generative с автоматическими YOLO-рамками.
Генеративная доля Synthetic — 0,7%. Классы Synthetic: like=1001, dislike=1013,
palm=973, fist=1013. Исторический корпус 2000+2000 классических аугментаций сохранён.

Финальные A–E завершены в `.local/repeats/hagrid_v2_pseudo_runs`;
Validation и Test A–F, устойчивость и общий bootstrap вычислены. Актуальная CV A–E отсутствует.
F импортирован: финальная модель и пять CV-фолдов по 40 эпох. Нельзя объединять историческую
CV A–E с текущим F. Замороженные каталоги, планы, manifests и веса не редактируются.

894 импортированных фото → 43 дубля → 851 кандидат → 42 после автоматического
контроля → 28 в итоговом snapshot. 26 принятых фото из SDXL-пилотов, 2 из Canny-партии.
У всех BBox автоматические. Две первоначально исключённые карточки возвращены
пользователем с сохранением исходных BBox и истории решений.
У 25 из 28 не подтверждён точный model revision; воспроизводить его предположениями нельзя.
SD 1.5/OpenPose подтверждён как подготовленный пилот, без локальных успешных выходов.
Более поздние реализации не заменяют отсутствующий журнал происхождения этих 28 изображений.

## Источники и базовая подготовка

| Набор | Источник | Объём | Сведения об использовании |
|---|---|---:|---|
| Fast Food Original | [Geo Reviews Dataset 2023](https://github.com/yandex/geo-reviews-dataset-2023) | 1000 отзывов из корпуса 500 000 | The MIT License (MIT), Copyright (c) 2023 YANDEX LLC |
| Fast Food Manual | [Otzyvru](https://www.otzyvru.com/) | 200 отзывов | Открытая лицензия не подтверждена; условия использования следует проверять у источника |
| HaGRID Original | [HaGRIDv2](https://github.com/hukenovs/hagrid) | 4000 фото четырёх жестов | [Вариант CC BY-SA 4.0 — условия HaGRID](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf) |
| HaGRID Manual | [CNGR/YOLO-GR](https://huggingface.co/datasets/CNGR/YOLO-GR) | 200 фото | Лицензия фотографий не указана; MIT upstream-кода не подтверждает лицензию фото |

Исходные лицензионные файлы сохранены локально. Рабочие классы HaGRID: `like`, `dislike`, `palm`, `fist`. Дополнительные руки `no_gesture` считаются фоном. Original содержит 4000 целевых рамок; финальное ручное дополнение — 200 фото / 203 рамки.

Разбиения Original: Fast Food — 700/150/150, HaGRID — 2775/610/615 (Train/Validation/Test). Дополнения попадают только в Train. Синтетика Fast Food: 500 синонимических + 500 LLM-текстов. Исторический HaGRID: 2000 геометрических + 2000 фотометрических изображений; текущий состав 3972+28 описан выше. Её родители находятся только в соответствующем Original Train.

### Просмотр и обычное выполнение

В `results/fastfood/` и `results/hagrid/` находятся компактные метаданные, метрики, координаты t-SNE, NLL/PPL, FID, предсказания Test и групповые идентификаторы. В `results/figures/examples/` — небольшие копии реальных изображений проекта для визуализации. Это выбранные примеры, а не новые или полные датасеты. В `annotation/` сохранены исходные экспорты участников и финальные bbox.

Ноутбуки читают эти материалы по умолчанию. При наличии полного Geo Reviews первый ноутбук дополнительно проверяет фактическое воспроизведение отбора. Ячейки запуска обучения имеют `RUN_TRAINING = False`; извлечение новых признаков и генерация автоматически не запускаются.

### Полные локальные входы

Большие файлы хранятся вне публичной части. Сохранены прежние относительные пути, чтобы не менять исходные манифесты и экспериментальные артефакты:

| Материал | Путь от корня проекта |
|---|---|
| Geo Reviews, Parquet | `data/raw/geo_reviews/data/*.parquet` |
| Рабочие тексты и окончательный Manual | `data/processed/fastfood_experiment/{original,manual}.csv` |
| Синтетические тексты и протокол | `data/synthetic/fastfood/` |
| Исходные фотографии HaGRID | `data/raw/hagrid/` |
| Дополнительные фотографии | `data/processed/hagrid_manual_enrichment/images/` |
| Производные фотографии и аннотации | `data/synthetic/hagrid/` |
| Полные каталоги и планы A–E | `data/processed/experiments/{fastfood,hagrid}/` |
| Исходные человеческие экспорты | `data/annotations/{fastfood,hagrid}/` |
| Fast Food: веса и полные предсказания | `.local/fastfood_main/` |
| HaGRID: веса и полные предсказания | `.local/hagrid_main_import/20261214_134855/results/main/` |

Первичные источники доступны по ссылкам выше; для точного повторения нужны зафиксированные отобранные файлы и планы проекта. Произвольная новая выгрузка не заменяет сохранённые разбиения. Для тяжёлых вычислений устанавливается `requirements-training.txt`; сборку PyTorch выбирают для имеющегося CPU/GPU.

### Повторный анализ

```bash
python -m scripts.compare --figures
python -m unittest discover -s tests -v
```

Сохранённые вероятности Fast Food и детекции HaGRID позволяют заново вычислить метрики и групповые bootstrap-интервалы без загрузки моделей:

```python
from scripts.fastfood.evaluate import bootstrap as text_bootstrap
from scripts.hagrid.evaluate import bootstrap as detection_bootstrap

text_intervals = text_bootstrap()
detection_intervals = detection_bootstrap()
```
