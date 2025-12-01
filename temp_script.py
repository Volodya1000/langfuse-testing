import re
import json
from collections import defaultdict

LOG_FILE = "app.log"

# Регулярки
regex_metric = re.compile(
    r"\[Item\s+\d+\]\s+\[([A-Za-z0-9_]+)\]\s+Score:\s+([0-9.]+)"
)

regex_final_metrics = re.compile(
    r"Оценки:\s+(\{.*?\})"
)

regex_openwebui_time = re.compile(
    r"OpenWebUI \(Standard JSON\) ответил за ([0-9.]+) сек"
)


def parse_log(path):
    metrics = defaultdict(list)
    openwebui_times = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            # Метрики [Item X] [MetricName]
            m = regex_metric.search(line)
            if m:
                metric_name = m.group(1)
                value = float(m.group(2))
                metrics[metric_name].append(value)
                continue

            # Итоговые метрики в JSON
            m = regex_final_metrics.search(line)
            if m:
                raw_json = m.group(1)
                try:
                    parsed = json.loads(raw_json)
                    for k, v in parsed.items():
                        metrics[k].append(float(v))
                except Exception:
                    pass

            # Время ответа OpenWebUI
            m = regex_openwebui_time.search(line)
            if m:
                openwebui_times.append(float(m.group(1)))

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
    avg_metrics, avg_openwebui_time = compute_averages(metrics, openwebui_times)

    print("\n===== СРЕДНИЕ ПО МЕТРИКАМ =====")
    for k, v in sorted(avg_metrics.items()):
        print(f"{k:35s}: {v:.4f}")

    print("\n===== СРЕДНЕЕ ВРЕМЯ OpenWebUI =====")
    if avg_openwebui_time is not None:
        print(f"Среднее время ответа: {avg_openwebui_time:.3f} сек")
    else:
        print("Нет данных о времени ответа OpenWebUI")


if __name__ == "__main__":
    main()
