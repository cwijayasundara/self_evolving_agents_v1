# src/sera/backend.py
from sera.research.run import RunResult, Trace
from sera.tools.search import LiveBackend, MockBackend

_MOCK_CORPUS = {
    "default": [],
}


def make_backend(settings):
    if settings.mock:
        return MockBackend(dict(_MOCK_CORPUS))
    return LiveBackend()


def make_mock_runner():
    def runner(question, harness, model, tools):
        report = (f"# Report\n\nQuestion: {question}\n\n"
                  f"Findings address the key points. Source: https://example.org/ref")
        return RunResult(report=report, trace=Trace(1, 3, [question], ["https://example.org/ref"], {}))
    return runner
