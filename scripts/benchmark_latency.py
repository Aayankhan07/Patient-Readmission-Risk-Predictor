import time
from concurrent.futures import ThreadPoolExecutor

import requests


def run_benchmark() -> None:
    api_url = "http://localhost:8000/predict"

    patient_payload = {
        "age": "[60-70)",
        "time_in_hospital": 5,
        "num_procedures": 2,
        "num_medications": 14,
        "number_diagnoses": 7,
        "A1Cresult": ">8",
        "insulin": "Steady",
        "diabetesMed": "Yes",
    }

    num_requests = 20
    num_threads = 3
    roundtrip_latencies = []
    internal_latencies = []

    def send_request():
        start_time = time.perf_counter()
        try:
            resp = requests.post(api_url, json=patient_payload, timeout=5.0)
            elapsed = (time.perf_counter() - start_time) * 1000.0  # convert to ms
            if resp.status_code == 200:
                data = resp.json()
                return elapsed, data.get("inference_ms", 0.0)
            return None
        except Exception:
            return None

    start_total = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(send_request) for _ in range(num_requests)]
        for fut in futures:
            res = fut.result()
            if res is not None:
                roundtrip_latencies.append(res[0])
                internal_latencies.append(res[1])

    time.perf_counter() - start_total
    (len(roundtrip_latencies) / num_requests) * 100.0

    if roundtrip_latencies:
        pass
    else:
        pass


if __name__ == "__main__":
    run_benchmark()
