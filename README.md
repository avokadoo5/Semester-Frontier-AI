# Детектор спама в комментариях YouTube

Автор: Трохимчук Иван Александрович, группа ВВТ-206  
Курс: Введение в фронтирные ИИ  
Дата: 2026-12-18

## Описание

Проект решает задачу бинарной классификации комментариев YouTube на `spam` и `ham`. Сравниваются лингвистический baseline TF-IDF + Logistic Regression и дообучение DistilBERT с адаптером LoRA.

## Данные

Используется YouTube Spam Collection. Загрузчик сначала обращается к `qgyd2021/spam_detect` на Hugging Face, затем автоматически переходит к архиву UCI. В тексте пропуски заменяются на пустые строки. Данные делятся стратифицированно на train/validation/test в пропорции 80/10/10. Подробности находятся в [data/README.md](data/README.md).

## Метод

`distilbert-base-uncased` получает классификационную голову и LoRA-адаптеры в модулях `q_lin` и `v_lin`. Конфигурация использует `r=16`, `lora_alpha=32`, dropout 0.1. Такой подход сохраняет большую часть предобученных весов замороженной и обучает малую долю параметров.

## Результаты

| Метрика | Baseline (TF-IDF + LogReg) | DistilBERT + LoRA |
|---|---:|---:|
| Accuracy | **97.16%** | 90.91% |
| Precision (spam) | **96.47%** | 86.96% |
| Recall (spam) | **97.62%** | 95.24% |
| F1 (spam) | **97.04%** | 90.91% |

Метрики рассчитаны на тестовой выборке из 176 комментариев. Baseline превзошёл LoRA по F1 spam на 6.13 процентного пункта. Для LoRA получены 12 false positive и 4 false negative. Точные значения находятся в [results/metrics.json](results/metrics.json), матрица ошибок — в [results/figures/confusion_matrix.png](results/figures/confusion_matrix.png).

## Установка

```bash
pip install -r requirements.txt
```

## Запуск

Локально выполните `python src/train.py`, затем `python src/evaluate.py`. В Google Colab откройте `notebooks/03_experiments.ipynb` и выберите Runtime → T4 GPU. EDA и baseline находятся в `notebooks/01_eda.ipynb` и `notebooks/02_baseline.ipynb`.

## Структура

```text
project/
├── README.md              # описание и инструкция
├── requirements.txt       # зависимости
├── data/                  # описание датасета
├── notebooks/             # EDA, baseline и LoRA-эксперимент
├── src/                   # переиспользуемые скрипты
├── results/               # метрики и графики
├── report/                # отчёт
└── presentation/          # презентация
```

## Отчёт и презентация

Структура отчёта приведена в `report/report.pdf`, структура 15 слайдов — в `presentation/slides.pdf`.

## Вклад авторов

Трохимчук Иван Александрович: подготовка данных, baseline, LoRA-обучение, оценка, анализ ошибок, отчёт и презентация.

## Лицензия

MIT.
