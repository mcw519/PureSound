"""Acoustic inspector uses actual renderer paths and linear energy."""

import io
import json
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from puresound.audio.rir.render.dynamic_analysis import _curves, _metrics
from puresound.audio.rir.scene.world_presets import world_preset
from puresound.web.server import WebService, WebServiceError


def data():
    spec = replace(
        world_preset("approach", duration_s=5),
        rir_algorithm="v2",
        max_order=1,
        late_reverb=False,
    )
    return dict(
        scene=spec.to_dict(),
        view="snapshot",
        time_s=0.0,
        source_id=spec.sources[0].source_id,
        frequency_hz=125,
    )


def test_path_and_solo(tmp_path):
    service = WebService(history_dir=tmp_path)
    payload = data()
    report = service.analyze_world(payload)
    json.dumps(report, allow_nan=False)
    assert len(report["receiver_pattern"]) == len(report["source_pattern"]) == 72
    assert np.all(np.diff(report["curves"]["edc_db"]) <= 1e-9)
    assert report["paths"][0]["path_type"] == "direct"
    reflection = report["paths"][1]
    points = np.asarray(reflection["points_m"])
    assert len(points) == 3
    distance = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    assert reflection["delay_ms"] == pytest.approx(distance * 1000 / 343, rel=0.02)
    url = service.analyze_world(
        dict(payload, view="path", event_id=reflection["event_id"])
    )["audio_url"]
    token, name = url.split("/")[-2:]
    audio, rate = sf.read(io.BytesIO(service.run_output(token, name).data))
    assert rate == 16000 and np.max(abs(audio)) == pytest.approx(0.8)
    # An audition is a throwaway clip: it takes no place in the run history.
    assert service.runs.get(token, name) is None
    assert not list((tmp_path / "runs").glob("*"))
    upload = service.uploads.put(b"not audio", "clip.wav")["upload_id"]
    asset = payload["scene"]["sources"][0]["asset_id"]
    with pytest.raises(WebServiceError, match="not readable audio"):
        service.analyze_world(
            dict(
                payload,
                view="path",
                event_id=reflection["event_id"],
                assets={asset: {"upload_id": upload}},
            )
        )
    moved = service.analyze_world(dict(payload, time_s=4.0))
    assert moved["paths"][0]["delay_ms"] < report["paths"][0]["delay_ms"]
    with pytest.raises(WebServiceError):
        service.analyze_world(dict(payload, view="path", event_id="unknown"))


def test_map_and_invalid_input(tmp_path):
    service = WebService(history_dir=tmp_path)
    payload = data()
    result = service.analyze_world(dict(payload, view="map"))
    assert np.asarray(result["levels_db"]).shape == (9, 9)
    for invalid in (
        dict(view="invalid"),
        dict(time_s=-0.1),
        dict(frequency_hz=8000),
        dict(source_id="missing"),
    ):
        with pytest.raises(WebServiceError):
            service.analyze_world({**payload, **invalid})


def test_energy_metrics_and_extrema():
    x = np.zeros(16000)
    x[[16, 976, 1616]] = [-2, 1, 1]
    metrics = _metrics(x, 16000, 16)
    assert metrics["d50"] == pytest.approx(4 / 6)
    assert metrics["c50_db"] == pytest.approx(10 * np.log10(2))
    assert metrics["c80_db"] == pytest.approx(10 * np.log10(5))
    curves = _curves(x, 16000)
    assert curves["rir"][0] == -2
    assert curves["edc_db"][0] == curves["etc_db"][0] == 0
    assert _metrics(x * 0, 16000, 0)["d50"] is None
