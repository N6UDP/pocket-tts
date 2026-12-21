"""The tokenizer.json backend must reproduce the SentencePiece ids exactly."""

from pathlib import Path

import pytest

from pocket_tts.modules.text_conditioner import (
    DEFAULT_TOKENIZER_N_BINS,
    JsonTokenizer,
    SentencePieceTokenizer,
    build_tokenizer,
)

SP_PATH = (
    "hf://kyutai/pocket-tts-without-voice-cloning/"
    "tokenizer.model@d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3"
)
JSON_PATH = (
    "hf://kyutai/pocket-tts-without-voice-cloning/"
    "tokenizer.json@00eac05ed3d16bdc3f6b5d598874019c34a89214"
)
# Leading and repeated whitespace exercise SentencePiece's add_dummy_prefix, the
# one place the two implementations can disagree.
TEXTS = [
    "Hello, world!",
    "café",
    " Hello, world!",
    "  hello  ",
    " ",
    "",
    "14½-13½",
    "Donkey kong uses the front lever to dodge the smash attack from fox.",
]


@pytest.mark.parametrize("text", TEXTS)
def test_json_matches_sentencepiece(text: str) -> None:
    sp = SentencePieceTokenizer(DEFAULT_TOKENIZER_N_BINS, SP_PATH)
    js = JsonTokenizer(DEFAULT_TOKENIZER_N_BINS, JSON_PATH)
    assert js.encode(text) == sp.encode(text)
    assert js.decode(js.encode(text)) == sp.decode(sp.encode(text))


def test_json_tokenizer_falls_back_when_native_api_is_broken(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json
    from types import SimpleNamespace

    from pocket_tts.modules import text_conditioner

    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text(json.dumps({"model": {"vocab": {"a": 0, "b": 1}}}))
    broken_tokenizer = SimpleNamespace()
    fallback_path = str(tokenizer_path).removesuffix(".json") + ".model"
    fallback = SimpleNamespace(
        encode=lambda text: [1], decode=lambda tokens: "fallback", serialize=lambda: ("sp", b"")
    )
    monkeypatch.setattr(text_conditioner, "download_if_necessary", lambda path: path)
    monkeypatch.setattr(
        text_conditioner,
        "tokenizers",
        SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda path: broken_tokenizer)),
    )
    fallback_paths = []

    def build_fallback(nbins: int, path: str) -> SimpleNamespace:
        fallback_paths.append((nbins, path))
        return fallback

    monkeypatch.setattr(text_conditioner, "SentencePieceTokenizer", build_fallback)

    tokenizer = JsonTokenizer(2, str(tokenizer_path))
    assert fallback_paths == [(2, fallback_path)]
    assert tokenizer.encode("testing") == [1]
    assert tokenizer.decode([1]) == "fallback"
    assert tokenizer.serialize() == ("sp", b"")


def test_build_tokenizer_picks_the_backend() -> None:
    assert isinstance(build_tokenizer(DEFAULT_TOKENIZER_N_BINS, JSON_PATH), JsonTokenizer)
    # A community model trained before this change keeps working.
    assert isinstance(build_tokenizer(DEFAULT_TOKENIZER_N_BINS, SP_PATH), SentencePieceTokenizer)
    assert isinstance(
        build_tokenizer(DEFAULT_TOKENIZER_N_BINS, SP_PATH, "sentencepiece"), SentencePieceTokenizer
    )


@pytest.mark.parametrize("path", [SP_PATH, JSON_PATH])
def test_serialize_round_trips_through_a_worker_payload(path: str) -> None:
    from pocket_tts.modules.text_conditioner import encoder_from_serialized

    tokenizer = build_tokenizer(DEFAULT_TOKENIZER_N_BINS, path)
    encode = encoder_from_serialized(*tokenizer.serialize())
    for text in TEXTS:
        assert encode(text) == tokenizer.encode(text)


def test_convert_tokenizer_reproduces_sentencepiece() -> None:
    """The shipped tokenizer.json is what training/scripts/convert_tokenizer.py emits."""
    import sentencepiece as spm

    from pocket_tts.utils.utils import download_if_necessary
    from training.scripts.convert_tokenizer import CHECKS, build

    model = download_if_necessary(SP_PATH)
    tokenizer = build(Path(model))
    sp = spm.SentencePieceProcessor(model_file=str(model))
    for text in CHECKS + TEXTS:
        assert tokenizer.encode(text).ids == sp.encode(text, out_type=int), text
