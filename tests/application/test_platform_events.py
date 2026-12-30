"""Exercise the GZY image layout without requiring a running notebook."""

from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from unituner.config.loading import load_training_config
from unituner.config.training import OutputConfig
from unituner.progress import progress
from unituner.training.output import prepare_training_output

EXAMPLE = Path(__file__).resolve().parents[2] / "docs/examples/flow.toml"


def test_gzy_tensorboard_default_is_scoped_and_respects_explicit_settings(tmp_path, monkeypatch):
    from unituner.training.contracts import RunState
    from unituner.training.telemetry import TrainingTelemetry

    monkeypatch.setattr("unituner.platform_events._WORKSPACE", tmp_path)
    logs = tmp_path / "tf-logs"
    logs.mkdir()
    base = load_training_config(EXAMPLE)

    def prepare(job, **options):
        config = base.model_copy(
            update={"output": OutputConfig(directory=str(tmp_path / job), name="model", **options)}
        )
        return prepare_training_output(config).output

    assert prepare("a").tensorboard is None
    (tmp_path / ".gzy/venvs/unituner").mkdir(parents=True)
    first = prepare("a")
    assert first.tensorboard == prepare("a").tensorboard != prepare("b").tensorboard
    assert prepare("c", tensorboard="custom").tensorboard == "custom"
    assert prepare("d", tensorboard=None).tensorboard is None
    writer = TrainingTelemetry(first.tensorboard, RunState(), name=first.name, run_name=first._run_name)
    writer.close()
    assert list(logs.glob("*/model/events.out.tfevents.*"))


def test_cache_events_without_a_terminal(tmp_path, monkeypatch):
    monkeypatch.setattr("unituner.platform_events._WORKSPACE", tmp_path)
    monkeypatch.setenv("UNITUNER_PROGRESS", "never")
    (tmp_path / ".gzy/venvs/unituner").mkdir(parents=True)
    logs = tmp_path / "tf-logs"
    logs.mkdir()
    assert list(progress([1], "ordinary")) == [1]
    assert not list(logs.iterdir())
    assert list(progress([1, 2], "[cache] images")) == [1, 2]
    stream = progress([1, 2], "[cache] images")
    next(stream)
    stream.close()
    runs = list((logs / "cache").iterdir())
    assert len(runs) == 2
    events = [EventAccumulator(str(run)).Reload() for run in runs]
    assert sorted(run.Scalars("cache/percent")[-1].value for run in events) == [0, 100]
    assert sorted(run.Scalars("cache/completed")[-1].value for run in events) == [0, 2]
