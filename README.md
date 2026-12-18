# Детектор спама в комментариях YouTube

Автор: студент семестрового проекта, ФИО и группа уточняются  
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
| Accuracy | см. `results/metrics.json` | см. `results/metrics.json` |
| Precision (spam) | см. файл результатов | см. файл результатов |
| Recall (spam) | см. файл результатов | см. файл результатов |
| F1 (spam) | см. файл результатов | см. файл результатов |

Результаты заполняются после запуска обучения. Анализ FP/FN и confusion matrix выполняются в главном ноутбуке и `src/evaluate.py`.

## Установка

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Файл зависимостей устанавливает CUDA-сборку PyTorch для NVIDIA GPU. Проверка доступности GPU:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## Запуск

Из корня проекта запустите обучение и оценку через Python из виртуального окружения.

```powershell
.\.venv\Scripts\python.exe src/train.py
.\.venv\Scripts\python.exe src/evaluate.py
```

В Google Colab откройте `notebooks/03_experiments.ipynb` и выберите Runtime → T4 GPU. EDA и baseline находятся в `notebooks/01_eda.ipynb` и `notebooks/02_baseline.ipynb`.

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

Один студент выполнил все этапы проекта: подготовку данных, baseline, LoRA-обучение, оценку, анализ ошибок, отчёт и презентацию.

## Лицензия

MIT.
