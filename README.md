# СППР для оптимизации размещения велопарковок в Москве

Учебное исследование по дисциплине «Системы поддержки принятия решений». Сравниваются взвешенная сумма, нечёткая логика Мамдани, Greedy Maximum Coverage и комбинированный метод на данных OpenStreetMap.

## Материалы для проверки

| Материал | Ссылка |
|---|---|
| Отчёт PDF (оригинальный класс G7-32) | [Открыть отчёт](latex-report/rpz.pdf) |
| Исходники отчёта LaTeX | [latex-report/](latex-report/) |
| Выполненный Jupyter Notebook | [research.ipynb](code/research.ipynb) |
| Интерактивная карта | [Скачать HTML и открыть в браузере](code/outputs/moscow_bike_parking.html) |
| Сравнение методов | [comparison.csv](code/outputs/tables/comparison.csv) |
| Сравнение бюджетных сценариев | [budget_comparison.csv](code/outputs/tables/budget_comparison.csv) |
| Целевые уровни покрытия | [coverage_targets.csv](code/outputs/tables/coverage_targets.csv) |
| Графики | [figures/](code/outputs/figures/) |
| Подробное описание проекта | [code/README.md](code/README.md) |

## Основной эксперимент

500 новых велопарковок, радиус доступности 300 м, минимальная дистанция между новыми площадками 200 м, α = 0,5.

| Метод | Покрытие взвешенного потенциального спроса |
|---|---:|
| Исходное состояние | 40,55% |
| Взвешенная сумма | 53,64% |
| Мамдани | 53,33% |
| Greedy | 67,73% |
| Мамдани + Greedy | 67,44% |

Значения взяты из сохранённой таблицы `code/outputs/tables/comparison.csv`. Это оценка модельного спроса, а не измеренный пассажиропоток. По жадной траектории охват 80% достигается на 957-й площадке, 90% — на 1569-й; глобальная оптимальность не доказана.

## Структура

```text
moscow-bike-parking-dss/
├── README.md
├── .gitignore
├── code/
│   ├── main.py
│   ├── prepare_data.py
│   ├── config.yaml
│   ├── requirements.txt
│   ├── requirements-data.txt
│   ├── research.ipynb
│   ├── src/
│   ├── tests/
│   ├── data/
│   │   ├── raw/         # метаданные источника
│   │   ├── processed/   # проверенные данные и матрицы покрытия
│   │   └── smoke/       # данные малого тестового участка
│   └── outputs/
│       ├── figures/
│       ├── tables/
│       ├── results.json
│       ├── moscow_bike_parking.html
│       └── archive_K50/
└── latex-report/
    ├── rpz.tex
    ├── rpz.pdf
    ├── 00-title.tex
    ├── figures/
    ├── evidence/
    └── исходники разделов и оригинального класса G7-32
```

## Воспроизведение

Python 3.11–3.12. Из корня репозитория:

```bash
cd code
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py
```

В Windows PowerShell активация: `.venv\\Scripts\\Activate.ps1`. Ноутбук можно открыть командой `jupyter notebook research.ipynb` из папки `code/`.

Готовый обработанный набор включён. При соответствии манифеста конфигурации и коду `main.py` использует кеш. Повторное получение исходного снимка не требуется для использования этого набора. Два больших сырых файла (`moscow.osm.pbf`, `osm_layers.gpkg`) не включены; при необходимости см. [инструкции подготовки](code/README.md). Поставщик обновляет PBF, поэтому новый снимок может изменить результаты. Метаданные оригинального снимка: [source.json](code/data/processed/source.json).

Карту HTML нужно скачать и открыть в браузере; просмотр файла на GitHub не запускает интерактивный JavaScript. Для фоновых тайлов и внешних библиотек может понадобиться интернет.

## Отчёт

В `latex-report/` сохранён исходный класс [latex-g7-32](https://github.com/latex-g7-32/latex-g7-32), готовый PDF и материалы для сборки. Заполните ФИО, группу, организацию и преподавателя в `00-title.tex`. Компиляция — XeLaTeX (`latexmk -xelatex rpz.tex` в `latex-report/`). Подробнее: [latex-report/README.md](latex-report/README.md).

Готовый PDF сохранён без изменений. Для пересборки шрифты устанавливаются отдельно; при отсутствии PT Astra Serif используется CM Unicode.

## Источники и лицензии

Геоданные: © OpenStreetMap contributors, ODbL 1.0, [атрибуция и лицензия](https://www.openstreetmap.org/copyright). Выгрузка — OpenStreetMap France. Лицензии сторонних компонентов LaTeX сохранены в `latex-report/`. Отдельная лицензия на авторский код исследования в исходном архиве не указана.
