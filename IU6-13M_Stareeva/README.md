# Система поддержки принятия врачебных решений при мониторинге сердечного ритма

Стареева Наталья Вадимовна, группа ИУ6-13М.

## Содержимое проекта

- `latex-report/rpz.pdf` — расчётно-пояснительная записка; `latex-report/rpz.tex` — основной файл LaTeX.
- `presentation/presentation.pdf`, `presentation/presentation.pptx` — презентация (9 слайдов).
- `code/experiment.ipynb` — Jupyter Notebook с результатами; `code/experiment.py` — программа эксперимента.
- `results.json`, `figures/` — результаты вычислений и графики.
- `requirements.txt` — зависимости Python.

## Запуск эксперимента

Скачать [MIT-BIH Arrhythmia Database 1.0.0](https://physionet.org/content/mitdb/1.0.0/) и распаковать архив в каталог `data/` (поддерживается также путь непосредственно к каталогу `mit-bih-arrhythmia-database-1.0.0`). Исходные медицинские записи в репозиторий не включаются.

Из корневого каталога проекта:

```bash
python -m pip install -r requirements.txt
python code/experiment.py --data data
```

В Jupyter открыть `code/experiment.ipynb` и выполнить ячейки; путь к базе можно указать в переменной `DATA_DIR`. Используется локальное чтение формата 212 и экспертных аннотаций MIT без сетевого доступа. Сохранены пять разделений по пациентам (seed 42–46), отведение MLII, до 400 сокращений каждого класса на запись. Получено 19 879 сегментов из 43 записей от 42 пациентов (5 172 V). Записи 201 и 202 объединены в одну группу. Среднее F1: ЭКГ — 0,646, DWT — 0,739, DWT+PCA — 0,742. Для PCA получено 17–19 компонент. Значимость различий не проверялась; клиническая валидация не проводилась.

## Сборка РПЗ

Из каталога `latex-report`:

```bash
pdflatex rpz.tex
bibtex rpz
pdflatex rpz.tex
pdflatex rpz.tex
```

Для Overleaf достаточно загрузить файлы каталога `latex-report`, выбрать `rpz.tex` в качестве основного документа и pdfLaTeX в качестве компилятора.

## Иллюстрации презентации

- [PatientMonitor-1.jpg](https://commons.wikimedia.org/wiki/File:PatientMonitor-1.jpg) — 副局長, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); изображение масштабировано для размещения на слайде.
- [Holter monitor NIH.jpg](https://commons.wikimedia.org/wiki/File:Holter_monitor_NIH.jpg) — National Heart, Lung, and Blood Institute (NIH), общественное достояние.
