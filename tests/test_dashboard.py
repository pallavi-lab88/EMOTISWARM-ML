"""Automated Streamlit AppTest verification for the EMOTISWARM-ML dashboard."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def test_dashboard_startup_and_navigation():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.sidebar.radio) == 1

    # Navigate through all pages and verify no exceptions
    for page_name in (
        "3D Swarm Simulation",
        "Rational vs Emotional Comparison",
        "Emotion Monitoring",
        "Training and Experiments",
        "Research Methodology",
        "Dashboard Overview",
    ):
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception


def test_dashboard_3d_simulation_interaction():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value("3D Swarm Simulation").run()
    assert not at.exception

    # Trigger replay button and reset button
    buttons = {b.label: b for b in at.button}
    assert "Start / Replay Simulation" in buttons
    assert "Reset Simulation" in buttons
    buttons["Start / Replay Simulation"].click().run()
    assert not at.exception
    assert len(at.dataframe) >= 1


def test_dashboard_training_execution():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Training and Experiments").run()
    assert not at.exception

    # Set lightweight training episodes = 10 for fast verification
    at.number_input[0].set_value(10).run()
    run_btn = next(b for b in at.button if b.label == "Run Real Training & Evaluation")
    run_btn.click().run()
    assert not at.exception
    assert len(at.dataframe) >= 1
