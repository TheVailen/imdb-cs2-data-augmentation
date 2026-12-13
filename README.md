# Обогащение данных на примере IMDb и CS2

Курсовая работа по дисциплине «Фреймворки для анализа данных».

В работе сравниваем, как добавление новых реальных и синтетических примеров влияет на качество моделей и разброс результатов между запусками. Для сравнения взяли две задачи: определение тональности отзывов о фильмах и обнаружение персонажей на кадрах из CS2.

## Датасеты

| Датасет | Задача |
|---|---|
| [IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) | Определить, положительный отзыв или отрицательный. |
| [CS2 Object Detection](https://universe.roboflow.com/nikimauzer-rscbx/cs2-shsmv) | Найти персонажей на кадре, обвести их рамками и определить команду (`T` или `Counter terrorist`). |


## Файлы данных

Архив `real_data_and_original_annotations.zip` содержит собранные вручную данные, исходные экспорты Label Studio и журналы источников. Архив хранится в [папке курсовой на Google Drive](https://drive.google.com/drive/folders/1OKsGrRuV0RsSuzpV58OTnGoBjWe0nWIn). Чтобы повторить расчёт согласованности, скачайте архив и распакуйте в корень локальной копии репозитория. Папки `data/` и `annotations/` восстановятся по путям, которые использует ноутбук.

Исходные базовые наборы скачиваются с Kaggle и Roboflow по ссылкам из таблицы.

## Партии синтетики для проверки

В папке Drive лежат `imdb_synthetic_3000.zip` с подготовленной базой и синтетическими отзывами, `cs2_synthetic_4857.zip` с изображениями, рамками YOLO и манифестом и `scibox_import.zip` с пакетами ручной разметки. Изображения CS2 выполнены процедурным рендером. Тексты собраны из оригинальных фрагментов, написанных с помощью Codex. Обе партии подготовлены для оценки перед обучением. [Промпты и протокол](docs/synthetic_prompts.md) · [Инструкция импорта в SciBox](docs/scibox_import.md).

Код генерации и проверки находится в `scripts/synthetic/`. Для генерации изображений достаточно NumPy и Pillow. Файл `requirements.txt` также включает библиотеки для FID, перплексии и t-SNE. Команды запуска из корня репозитория:

```bash
python3 scripts/synthetic/generate_imdb.py generated/imdb --original '/path/IMDB Dataset.csv' --manual data/imdb_label_studio_import.csv
python3 scripts/synthetic/render_cs2.py generated/cs2
python3 scripts/synthetic/verify_cs2.py generated/cs2 generated/cs2_sample_with_boxes.jpg
```

Для оценки CS2 намечены отдельные реальные выборки. Пилотный FID сравнивает по 51 кадру из синтетики и собранного вручную игрового материала. Проверка импорта в SciBox и согласование ручных CS2-рамок выполняются отдельно.
