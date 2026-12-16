# IMDb и CS2

Курсовая: сравнение ручного и синтетического обогащения данных. IMDb ведёт Андрей Лобачёв, CS2 ведёт Искандер Хамматов.

## Запуск

- [IMDb](notebooks/01_imdb_training.ipynb): классификация отзывов, достаточно CPU.
- [CS2](notebooks/02_cs2_training.ipynb): детекция игроков, нужен GPU.

Откройте ноутбук в Colab и выполните ячейки по порядку. Войдите в аккаунт с доступом к [общей папке входных файлов](https://drive.google.com/drive/folders/1oi67mzMpKwArpyWAAPCqJNC-9R0m6b9E). Ноутбук сам скачает данные и проверит контрольные суммы.

В CS2 `run_mode = "all"` запускает все 30 экспериментов. Для одной модели выберите `"single"`; настройки `full`, `R`, `1` дают исходный вариант на первом разбиении. Остальные параметры менять не нужно. Последняя ячейка сохраняет архив с весами и метриками на общий Диск.

## Материалы

- [Данные и отчёт](https://drive.google.com/drive/folders/1OKsGrRuV0RsSuzpV58OTnGoBjWe0nWIn).
- [Результаты](https://drive.google.com/drive/folders/1FWPa4i50tZ6uhaA54hV4ii1X_yo7WWz4).
- [Правила разметки](docs/codebook.md), [журнал работ](docs/work_log.md), [задания для синтеза](docs/synthetic_prompts.md).
- [FID итоговой синтетики CS2](docs/fid_cs2.md).
- `eda/`: анализ данных и сравнение разметки.

