import re
from collections import defaultdict

LOG_FILE = "./logs/my_project.log"

# 1. Исправлено: Ищем "Оценки: { ... }" вместо "METRICS { ... }"
regex_metrics_block = re.compile(
    r"Оценки:\s*(\{.*?\})",
    re.DOTALL
)

# 2. Исправлено: Учитываем кавычки вокруг ключей, например 'Faithfulness': 1.0
regex_metric_pair = re.compile(
    r"'([A-Za-z_]+)'\s*:\s*([0-9.]+)"
)

# Время из OpenWebUI (это регулярное выражение было верным, оставляем)
regex_openwebui_time = re.compile(
    r"OpenWebUI \(Standard JSON\) ответил за ([0-9.]+) сек"
)


def parse_log(path):
    metrics = defaultdict(list)
    openwebui_times = []

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = f.read()
    except FileNotFoundError:
        print(f"Ошибка: Файл {path} не найден.")
        return metrics, openwebui_times

    # Парсим блоки Оценок
    # findall вернет список строк, содержащих содержимое внутри фигурных скобок {}
    for block in regex_metrics_block.findall(data):
        for key, val in regex_metric_pair.findall(block):
            metrics[key].append(float(val))

    # Парсим время OpenWebUI
    for m in regex_openwebui_time.findall(data):
        openwebui_times.append(float(m))

    return metrics, openwebui_times


def compute_averages(metrics: dict, times: list):
    avg = {}
    for k, vals in metrics.items():
        if vals:
            avg[k] = sum(vals) / len(vals)

    avg_time = sum(times) / len(times) if times else None
    return avg, avg_time


def main():
    metrics, openwebui_times = parse_log(LOG_FILE)

    if not metrics and not openwebui_times:
        print("Данные не найдены. Проверьте путь к файлу или формат логов.")
        return

    avg_metrics, avg_openwebui_time = compute_averages(metrics, openwebui_times)

    print("\n===== СРЕДНИЕ ПО МЕТРИКАМ =====")
    if avg_metrics:
        # Сортируем для удобства чтения
        for k, v in sorted(avg_metrics.items()):
            print(f"{k:35s}: {v:.4f}")
    else:
        print("Метрики не найдены.")

    print("\n===== СРЕДНЕЕ ВРЕМЯ OpenWebUI =====")
    if avg_openwebui_time is not None:
        print(f"Среднее время ответа: {avg_openwebui_time:.3f} сек")
    else:
        print("Нет данных о времени ответа OpenWebUI")


if __name__ == "__main__":
    main()