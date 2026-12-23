import os
import subprocess
import sys
import textwrap
import time

import p2_run as R


def test_reads_this_laptop():
    n, why = R.allowed(5, set())
    assert 0 <= n <= 5 and why


def test_pauses_continues_and_finishes(tmp_path, monkeypatch, capsys):
    """Allowed jobs drop from 3 to 1 and go back to 3: two jobs stop, then all finish."""
    (tmp_path / "work.py").write_text(textwrap.dedent("""
        import sys, time
        for i in range(40):
            open(sys.argv[1] + '.ticks', 'a').write(f'{time.time()}\\n'); time.sleep(0.1)
        open(sys.argv[1], 'w').write('x')"""))
    monkeypatch.setattr(R, "HERE", str(tmp_path)), monkeypatch.setattr(R, "OUT", str(tmp_path)), monkeypatch.setattr(R, "CHECK", 1)
    t0 = time.time()
    monkeypatch.setattr(R, "allowed", lambda most, mine: (1, "heat limit") if 3 < time.time() - t0 < 9 else (3, "clear"))
    (tmp_path / "list").write_text("".join(f"{c} | work.py {{P2}}/{c}\n" for c in "abc") + "bad | work.py /nonexistent/x\n")
    monkeypatch.setattr(sys, "argv", ["p2_run.py", str(tmp_path / "list"), "3"])
    try:
        R.main()
    except SystemExit as e:
        assert e.code == 1  # the bad job is reported as failed
    out = capsys.readouterr().out
    assert "FAILED bad" in out and all(f"ok {c}" in out for c in "abc") and "heat limit" in out
    gap = lambda c: (lambda t: max(b - a for a, b in zip(t, t[1:])))([float(x) for x in open(tmp_path / f"{c}.ticks")])
    assert gap("a") < 2 and gap("b") > 2 and gap("c") > 2


def test_waits_for_dependencies_and_reports_blocked_jobs(tmp_path, monkeypatch, capsys):
    """'after=' jobs start only once their inputs exist; a job whose input can never appear is reported, not waited on."""
    (tmp_path / "work.py").write_text("import sys, time\ntime.sleep(0.3)\nopen(sys.argv[1], 'w').write(str(time.time()))\n")
    monkeypatch.setattr(R, "HERE", str(tmp_path)), monkeypatch.setattr(R, "OUT", str(tmp_path)), monkeypatch.setattr(R, "CHECK", 1)
    monkeypatch.setattr(R, "allowed", lambda most, mine: (3, "clear"))
    (tmp_path / "list").write_text("b | work.py {P2}/b | after=a\na | work.py {P2}/a\nc | work.py {P2}/c | after=never\n")
    monkeypatch.setattr(sys, "argv", ["p2_run.py", str(tmp_path / "list"), "3"])
    try:
        R.main()
    except SystemExit as e:
        assert e.code == 1
    out = capsys.readouterr().out
    assert "ok a" in out and "ok b" in out and "blocked" in out
    assert float((tmp_path / "b").read_text()) > float((tmp_path / "a").read_text())
