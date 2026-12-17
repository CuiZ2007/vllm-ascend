from pathlib import Path

import pytest

from tools import aisbench


@pytest.mark.parametrize("reasoning_effort", [None, "low"])
def test_request_config_reasoning_effort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reasoning_effort: str | None):
    request_conf = tmp_path / "vllm_api_general_chat.py"
    request_conf.write_text(
        "model='test',\n"
        "host_port=8000,\n"
        "host_ip='localhost',\n"
        "max_out_len=1024,\n"
        "batch_size=1,\n"
        "trust_remote_code=True,\n"
        "generation_kwargs=dict(\n"
        "    temperature=0,\n"
        "    ignore_eos=False,\n"
        "),\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(aisbench, "REQUEST_CONF_DIR", str(tmp_path))
    runner = aisbench.AisbenchRunner.__new__(aisbench.AisbenchRunner)
    runner.__dict__.update(
        model="test-model",
        port=8001,
        host_ip="localhost",
        max_out_len=65536,
        batch_size=32,
        trust_remote_code=True,
        request_conf="vllm_api_general_chat",
        top_p=None,
        top_k=None,
        seed=None,
        min_p=None,
        presence_penalty=None,
        repetition_penalty=None,
        thinking=True,
        reasoning_effort=reasoning_effort,
        task_type="accuracy",
        temperature=None,
        no_pred=False,
    )

    runner._init_request_conf()

    content = (tmp_path / "vllm_api_general_chat_custom.py").read_text(encoding="utf-8")
    assert 'chat_template_kwargs={"thinking": True}' in content
    if reasoning_effort is None:
        assert "reasoning_effort=" not in content
    else:
        assert 'reasoning_effort="low"' in content


@pytest.mark.parametrize("stop_on_failure", [None, False, True])
def test_prerequisite_failure_controls_following_measurements(monkeypatch, stop_on_failure):
    calls = []
    failure = ValueError("prefix cache is cold")

    class Runner:
        def __init__(self, *, aisbench_config, **kwargs):
            name = aisbench_config["benchmark_name"]
            calls.append(name)
            if name == "check_prefix":
                raise failure
            self.result = name

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(aisbench, "AisbenchRunner", Runner)
    prerequisite = {"case_type": "curl_cmd", "benchmark_name": "check_prefix"}
    if stop_on_failure is not None:
        prerequisite["stop_on_failure"] = stop_on_failure
    cases = [
        {"case_type": "performance", "benchmark_name": "warmup"},
        prerequisite,
        {"case_type": "performance", "benchmark_name": "measurement"},
    ]
    expected_error = ValueError if stop_on_failure else AssertionError
    with pytest.raises(expected_error) as caught:
        aisbench.run_aisbench_cases("model", 8000, cases)
    if stop_on_failure:
        assert caught.value is failure
        assert calls == ["warmup", "check_prefix"]
    else:
        assert calls == ["warmup", "check_prefix", "measurement"]
