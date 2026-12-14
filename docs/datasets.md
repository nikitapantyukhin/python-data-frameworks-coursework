# Данные и воспроизведение

| Набор | Источник | Объём | Сведения об использовании |
|---|---|---:|---|
| Fast Food Original | [Geo Reviews Dataset 2023](https://github.com/yandex/geo-reviews-dataset-2023) | 1000 отзывов из корпуса 500 000 | The MIT License (MIT), Copyright (c) 2023 YANDEX LLC |
| Fast Food Manual | [Otzyvru](https://www.otzyvru.com/) | 200 отзывов | Не запрещает использовать отзывы по пользовательскому соглашению |
| HaGRID Original | [HaGRIDv2](https://github.com/hukenovs/hagrid) | 4000 фото четырёх жестов | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| HaGRID Manual | [CNGR/YOLO-GR](https://huggingface.co/datasets/CNGR/YOLO-GR) | 200 фото | MIT; revision `f553ccc7cc78c15f0c887f4212993b3ed2fbb786` |

Исходные лицензионные файлы сохранены локально. Рабочие классы HaGRID: `like`, `dislike`, `palm`, `fist`. Дополнительные руки `no_gesture` считаются фоном. Original содержит 4000 целевых рамок; финальное ручное дополнение — 200 фото / 203 рамки.

Разбиения Original: Fast Food — 700/150/150, HaGRID — 2775/610/615 (Train/Validation/Test). Дополнения попадают только в Train. Синтетика: 500 синонимических + 500 LLM-текстов; 2000 геометрических + 2000 фотометрических изображений. Её родители находятся только в соответствующем Original Train.

## Просмотр и обычное выполнение

В `results/fastfood/` и `results/hagrid/` находятся компактные метаданные, метрики, координаты t-SNE, NLL/PPL, FID, предсказания Test и групповые идентификаторы. В `results/figures/examples/` — небольшие копии реальных изображений проекта для визуализации. Это выбранные примеры, а не новые или полные датасеты. В `annotation/` сохранены исходные экспорты участников и финальные bbox.

Ноутбуки читают эти материалы по умолчанию. При наличии полного Geo Reviews первый ноутбук дополнительно проверяет фактическое воспроизведение отбора. Ячейки запуска обучения имеют `RUN_TRAINING = False`; извлечение новых признаков и генерация автоматически не запускаются.

## Полные локальные входы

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

## Повторный анализ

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
