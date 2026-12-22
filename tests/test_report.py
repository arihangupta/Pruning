"""Error report: secrets out, the whole traceback in. All secrets below are made up."""
import pytest

from runner import report


@pytest.mark.parametrize("text,secret", [
    ("export AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "wJalrXUtnFEMI"), ("key AKIAIOSFODNN7EXAMPLE used", "AKIAIOSFODNN7EXAMPLE"),
    ("token: hf_abcdefghijklmnopqrstuv", "hf_abcdef"), ("Authorization: Bearer abc.def.ghi12345", "abc.def"), ("https://bob:hunter22@host/x", "hunter22"),
    ('{"api_key": "abcd1234efgh"}', "abcd1234"), ("password = 'correct horse'", "correct horse"), ("run --api-key s3cr3tvalue --x", "s3cr3tvalue"),
    ("GET https://b.s3.amazonaws.com/f?X-Amz-Signature=deadbeef99&a=1", "deadbeef99"), ("mail someone@example.org", "someone@example.org"),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----", "MIIabc")])
def test_redaction(text, secret):
    assert secret not in report.redact(text)


def test_secret_environment_values_are_removed_anywhere(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "zz-very-private-zz")
    assert "very-private" not in report.redact("the log printed zz-very-private-zz here")


def test_normal_text_survives():
    t = "RuntimeError: shape '[2, 3]' is invalid\n  resnet50__pruning0.5__fp32__tensorrt__s42 /home/ubuntu/medcomp 24.5 J"
    assert report.redact(t) == t


def test_full_chained_traceback(tmp_path):
    p = tmp_path / "l.log"
    p.write_text("noise\nTraceback (most recent call last):\n  File \"a.py\", line 1, in <module>\n    f()\nKeyError: 'x'\n\nDuring handling of the above exception, another exception occurred:\n\n"
                 "Traceback (most recent call last):\n  File \"b.py\", line 2, in <module>\n    g()\nRuntimeError: broken\nafter\n")
    t = report.tracebacks(p)
    assert t.startswith("Traceback") and "KeyError" in t and "RuntimeError: broken" in t and "a.py" in t
