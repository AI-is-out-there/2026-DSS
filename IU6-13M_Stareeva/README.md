# Система поддержки принятия врачебных решений при мониторинге сердечного ритма

Стареева Наталья Вадимовна, группа ИУ6-13М.

## Содержимое проекта

- `latex-report/rpz.pdf` — расчётно-пояснительная записка; `latex-report/rpz.tex` — основной файл LaTeX.
- `presentation/presentation.pdf`, `presentation/presentation.pptx` — презентация (9 слайдов).
- `code/experiment.ipynb` — Jupyter Notebook с результатами; `code/experiment.py` — программа эксперимента.
- `results.json`, `figures/` — результаты вычислений и графики.
- `requirements.txt` — зависимости Python.

## Запуск эксперимента

Из корневого каталога проекта:

```bash
python -m pip install -r requirements.txt
python code/experiment.py
```

Ноутбук можно открыть в Jupyter или Google Colab и выполнить все ячейки. Эксперимент сравнивает три представления сегментов математической модели ЭКГ (исходные отсчёты, DWT, DWT + PCA) при классификации SVM. Дополнительный режим `python code/experiment.py --real` требует установки `wfdb` и доступа к PhysioNet; результаты этого режима сохраняются отдельно. Клиническая валидация не проводилась.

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
