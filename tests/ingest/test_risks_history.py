from airsenal.ingest import risks_history
from airsenal.ingest.risks_history import load_risks_history


def test_there_is_no_history_before_the_first_season():
    assert load_risks_history("2526") is None


def test_file_is_read(monkeypatch, tmp_path):
    path = tmp_path / "risks.csv"
    path.write_text(
        "timestamp,season,gameweek,player_id,opta_code,player,property,risk_gameweek\n"
        "2026-12-23T17:35:20.603573,2627,17,45,p1,Bob,suspension_risk,\n"
        "2026-12-23T17:35:20.603573,2627,17,160,p2,Alice,loan_ineligible,27\n"
    )
    monkeypatch.setattr(
        risks_history, "load_daily_history", lambda _name, _season, read: read(path)
    )
    load_risks_history.cache_clear()
    history = load_risks_history("2627")
    load_risks_history.cache_clear()
    assert history["timestamp"].dt.day.tolist() == [23, 23]
    assert history["risk_gameweek"].isna().tolist() == [True, False]
