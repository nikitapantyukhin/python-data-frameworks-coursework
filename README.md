# Сравнительный анализ методов обогащения данных

Курсовая работа по дисциплине «Фреймворки для анализа данных на Питоне».

**Тема:** «Сравнительный анализ влияния ручного и искусственного обогащения данных на качество и устойчивость обучения моделей машинного обучения».

**Участники:** Смирнов Константин Алексеевич, Пантюхин Никита Олегович. Группа М8О-201БВ-25.

## Цель

Проект сравнивает исходные выборки с ручным, искусственным и совместным обогащением при одинаковых разбиениях и правилах оценки. Рассматриваются русскоязычные отзывы и изображения жестов рук.

## Датасеты

| Датасет | Задача | Рабочая выборка | Ручное обогащение |
| --- | --- | ---: | ---: |
| [Geo Reviews Dataset 2023](https://github.com/yandex/geo-reviews-dataset-2023) | Бинарная тональность отзывов | 1 000 отзывов | 200 отзывов Otzyvru |
| [HaGRIDv2](https://github.com/hukenovs/hagrid) | Классификация и детекция жестов | 34 000 изображений | 200 изображений [CNGR/CN_Gesture_Recognition](https://huggingface.co/datasets/CNGR/CN_Gesture_Recognition) |

Основная текстовая выборка содержит отзывы о KFC, Burger King, «Вкусно — и точка» и Rostic's, сбалансированные по двум классам. Дополнительные изображения HaGRID относятся к классам `like`, `dislike`, `palm` и `fist` — по 50 каждого класса.

## Выполненные этапы

- подготовлена и проверена выборка Geo Reviews из 1 000 отзывов;
- сформированы разбиения `Original` 700/150/150 и `Manual` 900/150/150;
- проверены актуальные JSON-разметки 200 отзывов Otzyvru: согласие 199/200, Cohen's Kappa 0,990;
- проверены 34 000 изображений и аннотации подмножества HaGRIDv2;
- отобраны и проверены двумя участниками 200 дополнительных изображений;
- сопоставлены актуальные экспорты HaGRID: совпадение классов 200/200, Cohen's Kappa 1,000; средний IoU — 0,954169.
Искусственное обогащение и обучение моделей ещё не выполнялись.

## Структура

```text
configs/     параметры воспроизводимой подготовки
data/        локальные исходные/производные данные и публикуемые ручные разметки
docs/        описание датасетов, методология и два codebook
notebooks/   EDA исходных Geo Reviews и HaGRIDv2
reports/     итоговые Markdown-отчёты и основные графики
scripts/     подготовка, EDA и валидация данных
tests/       модульные тесты основных алгоритмов
```

## Основные материалы

- [Датасеты](docs/datasets.md)
- [Методология](docs/methodology.md)
- [Codebook отзывов](docs/fastfood_codebook.md)
- [Codebook жестов](docs/hagrid_codebook.md)
- [Разметки отзывов: участник 1](data/annotations/fastfood/fastfood_labeled_participant_1.json) и [участник 2](data/annotations/fastfood/fastfood_labeled_participant_2.json)
- [Разметки HaGRID: участник 1](data/annotations/hagrid/hagrid_labeled_participant_1.json) и [участник 2](data/annotations/hagrid/hagrid_labeled_participant_2.json)
- [Разведочный анализ](reports/eda_summary.md)
- [Контроль разметки отзывов](reports/fastfood_manual_annotation_quality.md)
- [Контроль качества Geo Reviews](reports/geo_brands_quality_audit.md)
- [Контроль разметки HaGRID](reports/hagrid_manual_annotation_quality.md)

## Воспроизводимость

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

После размещения локальных данных выполните:

```bash
python -m scripts.fastfood.prepare_fastfood_data all
python -m scripts.fastfood.validate_fastfood_brands
python -m scripts.fastfood.audit_fastfood_annotations --check-overlap
python -m scripts.hagrid.analyze_label_studio_exports
```

[Подробные инструкции](data/README.md) описывают загрузку исходных данных, EDA, подготовку HaGRID и отдельный ручной контроль. Промежуточные CSV/JSON сохраняются в `.local/annotation_analysis/`; в публичном репозитории остаются итоговые отчёты и графики.
