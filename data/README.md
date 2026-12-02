# Локальные данные

Исходные и тяжёлые производные датасеты исключены из Git. Исключение — четыре актуальных JSON-файла ручной разметки в `data/annotations/`, которые намеренно доступны для публикации.

```text
data/
├── annotations/
│   ├── fastfood/     # два актуальных JSON-экспорта
│   └── hagrid/       # два актуальных JSON-экспорта
├── raw/
│   ├── geo_reviews/
│   ├── hagrid/
│   └── cn_gesture_recognition/
├── processed/
└── synthetic/
```

## Geo Reviews и Otzyvru

Исходный Parquet ожидается в `data/raw/geo_reviews/data/`. Результаты подготовки записываются в `data/processed/geo_fastfood_brands/` и `data/processed/fastfood_experiment/`. Актуальные решения участников находятся в `data/annotations/fastfood/`. Локальный каталог `.local/fastfood_annotation/` хранит provenance и ранее выполненную ручную адъюдикацию единственного расхождения; при формировании режима `Manual` она программно сверяется с актуальными JSON.

```bash
python -m scripts.geo_reviews.download_geo_reviews
python -m scripts.geo_reviews.validate_geo_reviews
python -m scripts.fastfood.prepare_fastfood_data all
python -m scripts.fastfood.validate_fastfood_brands
python -m scripts.fastfood.eda_fastfood_brands
python -m scripts.fastfood.audit_fastfood_annotations --check-overlap
```

Материалы ручного контроля основной тысячи находятся в `.local/geo_brands_quality_checks/` и проверяются командами:

```bash
python -m scripts.fastfood.prepare_geo_brands_quality_checks
python -m scripts.fastfood.audit_geo_brands_quality_checks
```

## HaGRIDv2 и дополнительные изображения

Подмножество HaGRIDv2 ожидается в `data/raw/hagrid/`. Исходные дополнительные изображения [CNGR/CN_Gesture_Recognition](https://huggingface.co/datasets/CNGR/CN_Gesture_Recognition) при воспроизведении размещаются в `data/raw/cn_gesture_recognition/` с исходными папками классов. Подготовленные 200 изображений и служебные manifests находятся в `data/processed/hagrid_manual_enrichment/`, а актуальные экспорты участников — в `data/annotations/hagrid/`.

Каталог 200 фотографий занимает 546 766 532 байта (около 522 MiB) и исключён из обычного Git. Конфигурация проекта указывает upstream [CNGR/CN_Gesture_Recognition](https://huggingface.co/datasets/CNGR/CN_Gesture_Recognition) с меткой MIT, однако локальный provenance фактически использованных файлов указывает на производный архив `CNGR/YOLO-GR`, в карточке и архиве которого лицензия не была указана. MIT нельзя автоматически переносить на этот производный источник: до отдельного подтверждения условий фотографии не следует добавлять в Git или распространять; воспроизводимость обеспечивается локальным manifest с revision и контрольными суммами.

Локальный `manifests/manual_selection_manifest.csv` фиксирует ручной отбор, контрольные суммы и размеры файлов. Скрипт подготовки использует этот manifest и создаёт только пустые задачи Label Studio; готовая детекционная разметка источника не требуется.

```bash
python -m scripts.hagrid.validate_hagrid
python -m scripts.hagrid.prepare_manual_enrichment
python -m scripts.hagrid.validate_manual_enrichment
python -m scripts.hagrid.analyze_label_studio_exports
```

Конфигурации интерфейса Label Studio сохранены в `configs/label_studio_fastfood.xml` и `configs/label_studio_hagrid.xml`.

Каталог `data/synthetic/` зарезервирован для будущего этапа. Искусственные данные пока не создавались.

## Результаты анализа

Итоговые отчёты и основные графики сохраняются в `reports/`. JSON с подробными метриками и CSV расхождений/пересечений генерируются анализаторами в `.local/annotation_analysis/` и не публикуются: их содержимое воспроизводится из актуальных разметок. Старый путь `reports/tables/` также исключён из Git.

Команда `prepare_fastfood_data all` выполняет отбор и создание разбиений последовательно. Для нестандартных путей доступны `sample --help` и `splits --help`. Для повторного анализа разметок без полного поиска пересечений достаточно `python -m scripts.fastfood.audit_fastfood_annotations`.

Материалы в `.local/fastfood_annotation/` содержат ручные решения и provenance, а `.local/geo_brands_quality_checks/` — ответы независимого контроля; их нельзя заменять автоматически созданными шаблонами. На новом компьютере эти входные материалы и manifest отбора изображений нужно получить отдельно. В репозитории сохранён весь исполняемый код; скрытые локальные скрипты не вызываются.
