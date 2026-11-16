from startrack.common.info import Info


def test_print_logo_outputs_logo_when_enabled(monkeypatch, capsys):
    monkeypatch.setattr(Info, "print_info", True)

    Info.print_logo()

    output = capsys.readouterr().out
    assert "Version: 0.4.0" in output
    assert "Author: Matthias Arndt" in output


def test_print_logo_is_silent_when_disabled(monkeypatch, capsys):
    monkeypatch.setattr(Info, "print_info", False)

    Info.print_logo()

    assert capsys.readouterr().out == ""
