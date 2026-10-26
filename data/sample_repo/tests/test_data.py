from src.data import summarize

def test_summarize(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("a,b\n1,2\n3,4\n")
    out = summarize(str(p))
    assert out["rows"] == 2
