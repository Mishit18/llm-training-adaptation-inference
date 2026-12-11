from llm_systems.serving import EchoBackend, MetricsStore, collect
from llm_systems.batching import BatchRequest, group_requests
from llm_systems.routing import choose_route


def test_request_metrics_capture_ttft_and_output():
    metrics = MetricsStore()
    output = collect(EchoBackend(), "hello", model="mini-gpt", adapter=None, max_new_tokens=20, temperature=0.7, metrics=metrics)
    assert "hello" in output
    summary = metrics.summary()
    assert summary["requests"] == 1
    assert summary["mean_latency_s"] >= summary["mean_ttft_s"] >= 0


def test_routing_and_compatible_micro_batches():
    assert choose_route("Write a short story", adapter_available=True).model == "mini-gpt"
    requests = [BatchRequest(str(i), "mistral-7b", "default", 32, .7, "x") for i in range(3)]
    assert [len(group) for group in group_requests(requests, 2)] == [2, 1]
