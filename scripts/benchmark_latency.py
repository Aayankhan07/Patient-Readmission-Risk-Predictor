import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def run_benchmark(
    api_url: str = "http://localhost:8000/predict",
    num_requests: int = 20,
    num_threads: int = 3,
    timeout_s: float = 5.0,
    output_path: str = "benchmark_latency_results.json",
) -> dict:
    """Send concurrent requests to the /predict endpoint and report latency statistics.

    Results are printed to stdout and written to *output_path* as JSON so the numbers
    are not silently discarded.
    """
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

    roundtrip_latencies: list[float] = []
    internal_latencies: list[float] = []

    def send_request():
        start_time = time.perf_counter()
        try:
            resp = requests.post(api_url, json=patient_payload, timeout=timeout_s)
            elapsed = (time.perf_counter() - start_time) * 1000.0  # ms
            if resp.status_code == 200:
                data = resp.json()
                return elapsed, data.get("inference_ms", 0.0)
            return None
        except Exception:
            return None

    print(f"Starting benchmark: {num_requests} requests, {num_threads} threads")
    print(f"Target: {api_url}")

    start_total = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(send_request) for _ in range(num_requests)]
        for fut in futures:
            res = fut.result()
            if res is not None:
                roundtrip_latencies.append(res[0])
                internal_latencies.append(res[1])
    total_elapsed_s = time.perf_counter() - start_total

    success_count = len(roundtrip_latencies)
    success_rate = (success_count / num_requests) * 100.0

    summary: dict = {
        "api_url": api_url,
        "num_requests": num_requests,
        "num_threads": num_threads,
        "successful_requests": success_count,
        "failed_requests": num_requests - success_count,
        "success_rate_pct": round(success_rate, 2),
        "total_wall_time_ms": round(total_elapsed_s * 1000.0, 2),
        "roundtrip_latency_ms": {
            "mean": round(statistics.mean(roundtrip_latencies), 3),
            "median": round(statistics.median(roundtrip_latencies), 3),
            "min": round(min(roundtrip_latencies), 3),
            "max": round(max(roundtrip_latencies), 3),
            "stdev": round(statistics.stdev(roundtrip_latencies), 3)
            if len(roundtrip_latencies) > 1
            else 0.0,
        },
        "internal_inference_ms": {
            "mean": round(statistics.mean(internal_latencies), 3),
            "median": round(statistics.median(internal_latencies), 3),
            "min": round(min(internal_latencies), 3),
            "max": round(max(internal_latencies), 3),
            "per_request_times_ms": [round(v, 3) for v in internal_latencies],
        },
        "roundtrip_per_request_ms": [round(v, 3) for v in roundtrip_latencies],
    }

    print("\n=== Latency Benchmark Results ===")
    print(f"Successful requests: {success_count}/{num_requests} ({success_rate:.1f}%)")
    print(f"Total wall time: {total_elapsed_s*1000:.1f} ms")
    if roundtrip_latencies:
        print("\nRound-trip latency (ms):")
        for k, v in summary["roundtrip_latency_ms"].items():
            print(f"  {k}: {v}")
        print("\nInternal inference latency (ms):")
        for k, v in summary["internal_inference_ms"].items():
            if k != "per_request_times_ms":
                print(f"  {k}: {v}")
    else:
        print("\nNo successful requests — the API may not be running.")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nResults written to {out.resolve()}")

    return summary


if __name__ == "__main__":
    run_benchmark()
