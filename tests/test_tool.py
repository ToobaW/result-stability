import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from result_stability import cli, plan, report, results, runner, verdict
from result_stability.plan import CheckError
from result_stability.tables import TableError, read_table

PYTHON = Path(sys.executable).as_posix()


def rng(seed=0):
    return np.random.default_rng(seed)


@pytest.fixture
def study(tmp_path):
    """Make a small study: study(script, result settings) returns a loaded check."""

    def make(script, result, rows=None, **more):
        rows = rows or [f"s{i},{'ab'[i % 2]},{i * 0.37 % 5:.3f}" for i in range(40)]
        (tmp_path / "data.csv").write_text("id,arm,x\n" + "\n".join(rows) + "\n")
        (tmp_path / "study.py").write_text("import csv, json, random, sys\nfrom pathlib import Path\n"
                                           "rows = list(csv.DictReader(open(sys.argv[1])))\nseed = int(sys.argv[3])\n" + script)
        settings = {"runs": 12, "command": f'"{PYTHON}" study.py {{input}} {{output}} {{seed}}', "input": "data.csv"} | more
        data = settings.pop("data", {})
        text = "\n".join(f"{k} = {json.dumps(v)}" for k, v in settings.items())
        for name, table in (("result", result), ("data", data)):
            text += f"\n[{name}]\n" + "\n".join(f"{k} = {json.dumps(v)}" for k, v in table.items())
        (tmp_path / "check.toml").write_text(text)
        return plan.load(tmp_path / "check.toml")

    return make


def findings(check, **options):
    judgement = verdict.judge(check, runner.run(check, jobs=2, **options))
    return judgement, {f.change: f for f in judgement.findings}


SAVE = "json.dump({'v': v}, open(sys.argv[2], 'w'))"
MEAN = "v = round(sum(float(r['x']) for r in rows) / len(rows), 9)\n" + SAVE
VALUE = {"kind": "number", "value": "v"}


# Changing the input

def test_row_order_keeps_every_row(tmp_path):
    (tmp_path / "a.csv").write_text('id,note\n1,"a, b"\n2,c\n3,d\n')
    table = read_table(tmp_path / "a.csv")
    table.take([2, 0, 1]).write(tmp_path / "b.csv")
    assert (tmp_path / "b.csv").read_text() == 'id,note\n3,d\n1,"a, b"\n2,c\n'


def test_writing_a_table_back_changes_nothing(tmp_path):
    text = "id;value\nä;0,10\nö;1e-9\nå;NA\n"
    (tmp_path / "a.csv").write_text(text, encoding="utf-8")
    read_table(tmp_path / "a.csv").write(tmp_path / "b.csv")
    assert (tmp_path / "b.csv").read_text(encoding="utf-8") == text


def test_new_names_are_unique_and_can_be_undone(tmp_path):
    (tmp_path / "a.csv").write_text("from,to\na,b\nb,c\nc,a\n")
    table, back = read_table(tmp_path / "a.csv").rename(["from", "to"], rng())
    assert [[back[cell] for cell in row] for row in table.body] == [["a", "b"], ["b", "c"], ["c", "a"]]
    assert len(back) == 3


def test_names_that_are_numbers_stay_numbers(tmp_path):
    (tmp_path / "a.csv").write_text("id,x\n10,1\n9,2\n8,3\n")
    table, back = read_table(tmp_path / "a.csv").rename(["id"], rng())
    assert all(row[0].isdigit() for row in table.body) and sorted(back.values()) == ["10", "8", "9"]


def test_line_breaks_inside_a_cell_survive(tmp_path):
    text = 'id,note\n1,"two\nlines"\n2,b\n'
    (tmp_path / "a.csv").write_text(text)
    read_table(tmp_path / "a.csv").write(tmp_path / "b.csv")
    assert (tmp_path / "b.csv").read_text() == text


def test_last_digits_leaves_counts_codes_and_gaps_alone(tmp_path):
    (tmp_path / "a.csv").write_text("id,count,x\na,3,0.5\nb,10,\nc,7,2.25\n")
    table = read_table(tmp_path / "a.csv").nudge(1e-6, rng())
    assert [row[:2] for row in table.body] == [["a", "3"], ["b", "10"], ["c", "7"]]
    assert table.body[1][2] == "" and table.body[0][2] != "0.5"
    assert float(table.body[0][2]) == pytest.approx(0.5, rel=1e-5)


def test_shuffle_by_unit_keeps_patients_whole(tmp_path):
    (tmp_path / "a.csv").write_text("patient,ill\n" + "".join(f"p{i // 3},{int(i < 15)}\n" for i in range(30)))
    table = read_table(tmp_path / "a.csv")
    shuffled = table.shuffle("ill", "patient", rng(1))
    by = {}
    for patient, ill in shuffled.body:
        by.setdefault(patient, set()).add(ill)
    assert all(len(v) == 1 for v in by.values())
    assert sorted(r[1] for r in shuffled.body) == sorted(r[1] for r in table.body)
    assert shuffled.body != table.body


def test_shuffle_refuses_an_outcome_that_varies_within_a_unit(tmp_path):
    (tmp_path / "a.csv").write_text("patient,ill\np1,0\np1,1\np2,0\n")
    with pytest.raises(TableError, match="not the same in every row of patient p1"):
        read_table(tmp_path / "a.csv").shuffle("ill", "patient", rng())


def test_ply_points_can_be_reordered_and_nudged(tmp_path):
    points = np.array([(1, 2, 3), (4, 5, 6), (7, 8, 9)], dtype=[(n, "<f4") for n in "xyz"])
    head = b"ply\nformat binary_little_endian 1.0\nelement vertex 3\n" + b"".join(b"property float %c\n" % c for c in b"xyz")
    (tmp_path / "a.ply").write_bytes(head + b"end_header\n" + points.tobytes())
    table = read_table(tmp_path / "a.ply")
    table.take([2, 0]).write(tmp_path / "b.ply")
    assert read_table(tmp_path / "b.ply").body["x"].tolist() == [7, 1]
    nudged = table.nudge(1e-3, rng()).body["x"]
    assert not np.array_equal(nudged, points["x"]) and np.allclose(nudged, points["x"], rtol=1e-2)


def test_a_table_with_uneven_rows_is_refused(tmp_path):
    (tmp_path / "a.csv").write_text("a,b\n1,2\n3\n")
    with pytest.raises(TableError, match="different lengths"):
        read_table(tmp_path / "a.csv")


# Comparing results

def test_group_names_carry_no_meaning():
    first = dict(zip("abcdef", [0, 0, 0, 1, 1, 1]))
    assert results.moved(first, dict(zip("abcdef", [5, 5, 5, 2, 2, 2]))) == set()
    assert results.moved(first, dict(zip("abcdef", [5, 5, 2, 2, 2, 2]))) == {"c"}


def test_a_split_group_counts_the_smaller_part_as_moved():
    first = dict(zip("abcde", [0, 0, 0, 0, 0]))
    assert results.moved(first, dict(zip("abcde", [1, 1, 1, 2, 2]))) == {"d", "e"}


def test_adjusted_rand_index_matches_known_values():
    first = dict(enumerate([0, 0, 0, 1, 1, 1]))
    assert results.adjusted_rand(first, dict(enumerate([1, 1, 1, 0, 0, 0]))) == 1
    assert results.adjusted_rand(first, dict(enumerate([0, 0, 1, 1, 2, 2]))) == pytest.approx(0.2424242, abs=1e-6)


@pytest.mark.parametrize("rule, value, answer", [("< 0.05", 0.049, True), ("< 0.05", 0.05, False), (">= 1e-3", 0.001, True), ("> -2", -3, False)])
def test_conclusions(rule, value, answer):
    assert results.holds(rule, value) is answer


def test_labels_of_reordered_rows_find_their_way_back(tmp_path):
    np.save(tmp_path / "r.npy", np.array([7, 8, 9]))
    assert results.read(tmp_path / "r.npy", {"kind": "groups"}, order=[2, 0, 1]) == {2: 7, 0: 8, 1: 9}


def test_a_result_that_is_not_a_number_is_an_error(tmp_path):
    (tmp_path / "r.json").write_text('{"v": NaN}')
    with pytest.raises(results.ResultError, match="not a finite number"):
        results.read(tmp_path / "r.json", VALUE)


# Finding mistakes

def test_a_sound_analysis_passes(study):
    judgement, found = findings(study(MEAN, VALUE, data={"names": ["id"]}))
    assert not judgement.problems
    assert found["row order"].level == found["names"].level == "ok"
    assert judgement.headline.startswith("The result changes with a few rows left out")


def test_a_forgotten_row_limit_is_found(study):
    judgement, found = findings(study("rows = rows[:10]\n" + MEAN, VALUE))
    assert [f.change for f in judgement.problems] == ["row order"]


def test_a_random_step_without_a_seed_is_found(study):
    _, found = findings(study("v = random.random()\n" + SAVE, VALUE))
    assert found["again"].level == "problem"


def test_dependence_on_names_is_found(study):
    script = "v = sum(sorted({r['id'] for r in rows}).index(r['id']) * float(r['x']) for r in rows)\n" + SAVE
    _, found = findings(study(script, VALUE, data={"names": ["id"]}))
    assert found["names"].level == "problem" and found["row order"].level == "ok"


def test_row_order_that_acts_like_a_seed_is_not_called_a_mistake(study):
    script = ("random.Random(seed).shuffle(rows)\n"
              "with open(sys.argv[2], 'w') as out:\n    out.write('id,group\\n')\n"
              "    out.writelines(f\"{r['id']},{i % 2}\\n\" for i, r in enumerate(rows))")
    _, found = findings(study(script, {"kind": "groups", "item": "id", "group": "group"}))
    assert found["seed"].level == "note" and found["row order"].level == "note"
    assert "no more than it does with another random seed" in found["row order"].text


def test_an_analysis_that_breaks_is_a_finding(study):
    script = "assert rows[0]['id'] == 's0', 'first row must be s0'\n" + MEAN
    _, found = findings(study(script, VALUE))
    assert found["row order"].level == "problem" and "first row must be s0" in found["row order"].text


def test_finding_something_in_shuffled_data_is_a_problem(study):
    script = "v = 0.01\n" + SAVE
    result = VALUE | {"conclusion": "< 0.05"}
    judgement, found = findings(study(script, result, data={"outcome": "arm"}))
    assert found["shuffle"].level == "problem"
    assert judgement.headline == "The analysis finds something even when there is nothing to find."


def test_a_fair_coin_is_not_a_problem(study):
    script = "v = random.Random(str([r['arm'] for r in rows])).random()\n" + SAVE
    _, found = findings(study(script, VALUE | {"conclusion": "< 0.05"}, runs=60, data={"outcome": "arm"}))
    assert found["shuffle"].level == "ok"


def test_a_score_on_shuffled_data_is_compared_with_chance(study):
    script = "v = 0.8 + random.Random(str([r['arm'] for r in rows])).random() / 50\n" + SAVE
    _, found = findings(study(script, VALUE | {"chance": 0.5}, data={"outcome": "arm"}))
    assert found["shuffle"].level == "problem" and "where chance is 0.5" in found["shuffle"].text


WELCH = ("from scipy.stats import ttest_ind\na, b = ([float(r['x']) for r in rows if r['arm'] == k] for k in 'ab')\n"
         "v = float(ttest_ind(a, b).pvalue)\n")
PLANT = {"outcome": "arm", "measure": "x"}


def test_a_sound_test_finds_the_planted_difference(study):
    _, found = findings(study(WELCH + SAVE, VALUE | {"conclusion": "< 0.05"}, runs=20, changes=["plant"], data=PLANT))
    assert found["plant"].level == "ok"


def test_a_test_that_is_too_weak_is_found(study):
    judgement, found = findings(study(WELCH + "v = min(1.0, v * 10**6)\n" + SAVE, VALUE | {"conclusion": "< 0.05"}, runs=20, changes=["plant"], data=PLANT))
    assert found["plant"].level == "problem"
    assert judgement.headline == "The analysis misses a clear difference that a simple test finds."


def test_too_few_rows_are_not_blamed_on_the_code(study):
    rows = [f"s{i},{'ab'[i % 2]},{i * 0.37 % 5:.3f}" for i in range(8)]
    _, found = findings(study(WELCH + SAVE, VALUE | {"conclusion": "< 0.05"}, rows=rows, runs=30, changes=["plant"], data=PLANT))
    assert found["plant"].level == "note" and "too few" in found["plant"].text


def test_planting_leaves_codes_for_missing_values_alone(tmp_path):
    (tmp_path / "a.csv").write_text("arm,x\n" + "".join(f"{'ab'[i % 2]},{-999 if i == 5 else i % 7 + 0.5}\n" for i in range(40)))
    table, plain = read_table(tmp_path / "a.csv").plant("arm", None, "x", 1.0, rng())
    values = [float(row[1]) for row in table.body]
    assert values.count(-999) == 1 and 0 <= plain <= 1


def test_a_python_function_can_be_checked_directly(study):
    check = study(MEAN, VALUE)

    def call(source, output, seed):
        Path(output).write_text(json.dumps({"v": len(read_table(source))}))

    judgement = verdict.judge(check, runner.run(check, call=call))
    assert {f.change: f for f in judgement.findings}["row order"].level == "ok"


def test_a_ranking_reports_who_else_came_first(study):
    script = ("g = random.Random(seed)\nwith open(sys.argv[2], 'w') as out:\n"
              "    out.write('method,score\\n')\n    out.writelines(f'{m},{g.random()}\\n' for m in 'AB')")
    _, found = findings(study(script, {"kind": "ranking", "item": "method", "score": "score"}, runs=30))
    assert found["seed"].level == "note" and "In most of the others it was" in found["seed"].text


# Running

def test_saved_runs_are_used_again_until_the_code_changes(study):
    check = study(MEAN, VALUE)
    runner.run(check)
    stamp = (check.folder / "reference-0000" / "run.json").stat().st_mtime_ns
    runner.run(check)
    assert (check.folder / "reference-0000" / "run.json").stat().st_mtime_ns == stamp
    script = check.path.parent / "study.py"
    script.write_text(script.read_text() + "\n# changed\n")
    assert len(runner.saved(check)[1]) == len(check.plan())


def test_parts_of_a_cluster_job_add_up_to_the_whole(study):
    check = study(MEAN, VALUE)
    for i in (1, 2, 3):
        assert len(runner.saved(check)[1]) > 0
        runner.run(check, part=(i, 3))
    records, missing = runner.saved(check)
    assert not missing and {r["key"] for r in records} == {r.key for r in check.plan()}


def test_a_run_that_takes_too_long_is_stopped(study):
    check = study("import time; time.sleep(30)", VALUE, timeout=0.5, changes=["again"])
    with pytest.raises(CheckError, match="still running after 0.5 seconds"):
        findings(check)


def test_changed_inputs_are_removed_and_the_original_is_untouched(study):
    check = study(MEAN, VALUE)
    before = check.input.read_bytes()
    runner.run(check)
    assert check.input.read_bytes() == before
    assert not list(check.folder.glob("*/input*"))


@pytest.mark.skipif(os.name == "nt", reason="needs a Unix shell")
def test_any_language_works(study, tmp_path):
    check = study(MEAN, VALUE, data={"names": ["id"]})
    (tmp_path / "mean.sh").write_text("awk -F, 'NR > 1 { for (i = 1; i <= NF; i++) if (h[i] == \"x\") s += $i; n++ }\n"
                                      "NR == 1 { for (i = 1; i <= NF; i++) h[i] = $i }\n"
                                      "END { printf \"{\\\"v\\\": %.6f}\", s / n }' \"$1\" > \"$2\"\n")
    text = check.path.read_text().splitlines()
    text = ['command = "sh mean.sh {input} {output}"' if line.startswith("command") else line for line in text]
    check.path.write_text("\n".join(text))
    judgement, found = findings(plan.load(check.path))
    assert not judgement.problems and "seed" not in found


# The check file, the command line and the report

@pytest.mark.parametrize("change, message", [
    ('command = "x"', "must contain {output}"),
    ('command = "x {output}"\ninput = "data.csv"', "Give both"),
    ('command = "x {output}"\nrnus = 3', 'unknown setting "rnus"'),
    ('command = "x {output}"\nchanges = ["sed"]', 'Unknown change "sed"'),
])
def test_mistakes_in_the_check_file_are_explained(tmp_path, change, message):
    (tmp_path / "c.toml").write_text(change + '\n[result]\nkind = "number"\nvalue = "v"\n')
    with pytest.raises(CheckError, match=message):
        plan.load(tmp_path / "c.toml")


def test_what_is_not_tested_is_said(study):
    check = study(MEAN, VALUE)
    assert check.skipped["names"] == "[data] names is not set"
    assert check.skipped["shuffle"] == "[data] outcome is not set"


def test_the_command_line_writes_a_report_and_a_machine_readable_copy(study, capsys):
    check = study("rows = rows[:10]\n" + MEAN, VALUE, title="<b>Trial</b>")
    assert cli.main(["run", str(check.path)]) == 1
    page = check.path.with_name("check_report.html").read_text(encoding="utf-8")
    assert "&lt;b&gt;Trial&lt;/b&gt;" in page and "<b>Trial" not in page
    assert "depends on something that should not matter" in page
    data = json.loads(check.path.with_name("check_report.json").read_text())
    assert data["passed"] is False and data["findings"][1]["level"] == "problem"
    assert str(check.path.parent) not in page.replace(PYTHON, "")


def test_a_report_needs_all_runs(study, capsys):
    check = study(MEAN, VALUE)
    assert cli.main(["run", str(check.path), "--part", "1/4"]) == 0
    assert cli.main(["report", str(check.path)]) == 2
    assert "runs are not done yet" in capsys.readouterr().err


def test_the_cluster_script_covers_every_part(study, capsys):
    cli.main(["slurm", str(study(MEAN, VALUE).path), "--tasks", "8"])
    text = capsys.readouterr().out
    assert "--array=1-8" in text and '"$SLURM_ARRAY_TASK_ID/8"' in text
    assert "--account" not in text and "--partition" not in text


def test_the_cluster_script_takes_the_settings_of_the_cluster(study, capsys):
    cli.main(["slurm", str(study(MEAN, VALUE).path), "--account", "project_1", "--partition", "small", "--memory", "16G", "--setup", "module load python"])
    text = capsys.readouterr().out
    assert all(line in text.splitlines() for line in ("#SBATCH --account=project_1", "#SBATCH --partition=small", "#SBATCH --mem=16G", "module load python"))
    assert text.index("#SBATCH --partition") < text.index("module load") < text.index("result-stability run")


def test_machines_with_more_or_fewer_processors_make_the_same_plan(study, monkeypatch):
    check, plans = study(MEAN, VALUE), []
    for count in (1, 2, 128):
        monkeypatch.setattr("os.cpu_count", lambda: count)
        plans.append([run.key for run in check.plan()])
    assert plans[0] == plans[1] == plans[2]


def test_the_starting_file_is_valid(tmp_path):
    cli.main(["new", str(tmp_path / "check.toml")])
    (tmp_path / "data.csv").write_text("a,recovered\n1,0\n2,1\n3,1\n")
    assert plan.load(tmp_path / "check.toml").result["conclusion"] == "< 0.05"


@pytest.mark.parametrize("share, text", [(1, "100%"), (0.9999, "over 99%"), (0.5, "50%"), (0.0001, "under 1%"), (0, "0%")])
def test_percentages_do_not_hide_exceptions(share, text):
    assert verdict.percent(share) == text


# Labels, people and other choices

LABEL = ("import os\nout = open(sys.argv[2], 'w'); out.write('id,label\\n')\nfor r in rows:\n"
         "    n = int(r['id'][1:]); word = 'good' if n % 2 else 'bad'\n"
         "    if n < 8 and random.Random(f'{seed}{n}').random() < 0.5: word = 'unclear'\n"
         "    out.write(f\"{r['id']},{word}\\n\")\n")
LABELS = {"kind": "labels", "item": "id", "label": "label"}


def test_labels_are_compared_by_name_and_not_paired_up():
    one, two = {"a": "x", "b": "y"}, {"a": "y", "b": "x"}
    assert results.moved(one, two) == set() and results.moved(one, two, labels=True) == {"a", "b"}


def test_kappa_matches_known_values():
    a = np.array(["y"] * 25 + ["n"] * 25)
    b = np.array(["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15)
    assert results.kappa(a, b) == pytest.approx(0.4)  # the example in Cohen's textbook case: 70% agreement, 50% by chance
    assert results.kappa(a, a) == 1 and results.kappa(a, a[::-1]) == pytest.approx(-1)


def test_labels_are_compared_with_people(study, tmp_path):
    (tmp_path / "people.csv").write_text("id,anna,ben\n" + "".join(f"s{i},{'good' if i % 2 else 'bad'},{'bad' if i in (9, 11) else 'good' if i % 2 else 'bad'}\n" for i in range(40)))
    check = study(LABEL, LABELS | {"people": "people.csv", "coders": ["anna", "ben"]}, changes=["again", "seed"])
    judgement, found = findings(check)
    assert found["again"].level == "ok" and found["seed"].held == pytest.approx(32 / 40)
    assert judgement.headline == "80% of the items keep their label with another random seed."
    people = judgement.people
    assert people["between_people"] == pytest.approx(0.9) and people["interval"][0] < people["kappa"] < people["interval"][1]
    page = report.build(check, judgement, runner.run(check))
    assert "Compared with people" in page and "Which labels are uncertain" in page


def test_people_need_enough_shared_items(study, tmp_path):
    (tmp_path / "people.csv").write_text("id,anna\ns1,good\n")
    with pytest.raises(results.ResultError, match="at least 10"):
        findings(study(LABEL, LABELS | {"people": "people.csv", "coders": ["anna"]}, changes=["again"]))


def test_other_choices_are_tried_one_at_a_time(study):
    script = "v = float(sys.argv[4]) * (2 if sys.argv[5] == 'b' else 1)\n" + SAVE
    check = study(script, VALUE | {"conclusion": "< 0.05"}, changes=["again"])
    text = check.path.read_text().replace("{seed}", "{seed} {size} {way}").replace('["again"]', '["choices"]')
    check.path.write_text(text + '\n[choices]\nsize = [0.04, 0.03, 0.9]\nway = ["a", "b"]\n')
    check = plan.load(check.path)
    assert [r.choice for r in check.plan() if r.change == "choices"] == [("size", 0.03), ("size", 0.9), ("way", "b")]
    judgement, found = findings(check)
    assert found["choices"].level == "note" and found["choices"].values == [0.03, 0.9, 0.08]
    assert "With size = 0.03 it is 0.03; with size = 0.9 it is 0.9; with way = b it is 0.08." in found["choices"].text


@pytest.mark.parametrize("extra,wrong", [("[choices]\nsize = [1]", "at least two"), ("[choices]\nsize = [1, 2]", "must appear in command")])
def test_mistakes_in_choices_are_explained(study, extra, wrong):
    path = study(MEAN, VALUE).path
    path.write_text(path.read_text() + "\n" + extra)
    with pytest.raises(CheckError, match=wrong):
        plan.load(path)


def test_a_run_can_be_stopped_and_continued(study):
    check, done = study(MEAN, VALUE), []
    runner.run(check, jobs=1, progress=lambda n, total, record: done.append(n), stop=lambda: len(done) >= 3)
    assert 3 <= len(runner.saved(check)[0]) < len(check.plan())
    assert len(runner.run(check)) == len(check.plan())


# The app and the connection for AI assistants

def call(link, path, body=None, key=None, host=None):
    import urllib.error
    import urllib.request
    base, own = link.split("/?key=")
    request = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"X-Key": own if key is None else key} | ({"Host": host} if host else {}))
    try:
        with urllib.request.urlopen(request, timeout=20) as reply:
            return reply.status, reply.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


@pytest.fixture
def opened(study):
    import threading

    from result_stability import app
    check = study("v = 0.5\n" + SAVE, VALUE)
    check.path.unlink()
    server, link, state = app.serve(check.path.parent, cli.finish)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield link, state, check.path.parent
    server.shutdown()


FORM = {"title": "My first check", "input": "data.csv", "script": "study.py", "way": "seed last", "kind": "number", "value": "v", "conclusion": "< 0.05", "outcome": "arm", "runs": 10}


def test_the_app_makes_runs_and_reports_a_check(opened):
    import time
    link, state, folder = opened
    data = json.loads(call(link, "/files")[1])
    assert data["data"] == [{"name": "data.csv", "columns": ["id", "arm", "x"]}] and data["scripts"] == ["study.py"]
    assert json.loads(call(link, "/save", FORM)[1])["check"] == "my_first_check.toml"
    assert json.loads(call(link, "/save", FORM)[1]) == {"exists": "my_first_check.toml"}
    path = folder / "my_first_check.toml"
    path.write_text(path.read_text().replace('"python ', f'"\'{PYTHON}\' ' if os.name != "nt" else '"python '))
    assert call(link, "/run", {"check": path.name})[0] == 200
    for _ in range(300):
        if not state.state["running"]:
            break
        time.sleep(0.1)
    assert state.state["error"] is None and state.state["headline"]
    status, page = call(link, "/report?check=my_first_check.toml")
    assert status == 200 and "My first check" in page


def test_the_app_refuses_strangers_and_other_folders(opened):
    link, state, folder = opened
    assert call(link, "/files", key="wrong")[0] == 403 and call(link, "/files", key="")[0] == 403
    assert call(link, "/files", host="evil.example")[0] == 403
    (folder.parent / "outside.toml").write_text("title = 'x'")
    for name in ("../outside.toml", str(folder.parent / "outside.toml"), "study.py", ""):
        assert call(link, "/run", {"check": name})[0] == 400
        assert call(link, f"/report?check={name}")[0] == 400
    assert call(link, "/save", FORM | {"script": "../../bin/sh"})[0] == 400
    assert call(link, "/save", FORM | {"title": '"; evil', "conclusion": "maybe"})[0] == 400
    assert not list(folder.glob("*.toml"))


def test_an_assistant_can_run_a_check(study):
    import io

    from result_stability import mcp
    check = study(MEAN, VALUE, changes=["again"])
    ask = lambda n, method, **params: json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": params}) + "\n"
    lines = (ask(1, "initialize", protocolVersion="2025-06-18") + '{"jsonrpc": "2.0", "method": "notifications/initialized"}\n'
             + ask(2, "tools/list") + ask(3, "tools/call", name="list_checks") + ask(4, "tools/call", name="run_check", arguments={"check": "check.toml"})
             + ask(5, "tools/call", name="read_findings", arguments={"check": "../check.toml"}) + ask(6, "nothing") + "not json\n")
    out = io.StringIO()
    mcp.main(check.path.parent, cli.finish, io.StringIO(lines), out)
    first, tools, listed, ran, refused, unknown, broken = map(json.loads, out.getvalue().splitlines())
    assert first["result"]["protocolVersion"] == "2025-06-18" and len(tools["result"]["tools"]) == 3
    assert json.loads(listed["result"]["content"][0]["text"])[0]["check"] == "check.toml"
    assert json.loads(ran["result"]["content"][0]["text"])["passed"] is True and refused["result"]["isError"]
    assert unknown["error"]["code"] == -32601 and broken["error"]["code"] == -32700
