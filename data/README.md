# Данные

Проект использует **YouTube Spam Collection**. Основной источник — набор `qgyd2021/spam_detect` на Hugging Face (https://huggingface.co/datasets/qgyd2021/spam_detect), файл `youtube_spam_collection.jsonl`. При недоступности Hugging Face загрузчик скачивает архив UCI (https://archive.ics.uci.edu/ml/machine-learning-databases/00380/YouTube-Spam-Collection-v1.zip), объединяет пять CSV-файлов и приводит `CONTENT` и `CLASS` к полям `text` и `label`.

В наборе около 2000 англоязычных комментариев с двумя классами `ham` (0) и `spam` (1). Доля спама зависит от версии источника, поэтому точные значения выводятся в EDA. Разбиение выполняется стратифицированно в пропорции 80/10/10 с seed 42.
