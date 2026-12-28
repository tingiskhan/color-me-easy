"""The Gemini image backend, and what happens when it cannot draw.

No network: a fake client stands in for the SDK, so these run offline and cost nothing.
"""

import base64
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from app import generative, pipeline
from app.config import Settings
from app.generative import (
    FAILURE_MESSAGES,
    STYLE_RULES,
    Example,
    FailureReason,
    GenerationError,
    LineArtRequest,
    Options,
    _aspect_ratio,
    _example_parts,
    build_prompt,
    classify,
    load_examples,
)
from app.generative import to_line_art as generate_line_art

from .conftest import decode_pbm, fake_client, ink, line_art_png, photo


@pytest.fixture
def configured() -> Settings:
    """Settings with credentials, so the generative path is taken."""
    return Settings(gemini_api_key="test-key")


def write_pairs(directory: Path, names: tuple[str, ...] = ("a", "b")) -> Path:
    """Synthesised source/target pairs. No third-party images are committed, so tests make their own."""
    for name in names:
        (directory / f"{name}.source.jpg").write_bytes(photo())
        (directory / f"{name}.target.png").write_bytes(line_art_png())
    return directory


@pytest.fixture
def with_examples(tmp_path: Path) -> Settings:
    """Credentials plus a two-pair harness in a temporary directory."""
    return Settings(gemini_api_key="test-key", gemini_example_dir=write_pairs(tmp_path), gemini_max_examples=2)


def request_for(size: tuple[int, int] = (800, 600), **kwargs: Any) -> LineArtRequest:
    """A LineArtRequest with sensible defaults."""
    return LineArtRequest(size=size, options=Options(**kwargs))


def test_returns_p4_pbm(configured: Settings) -> None:
    """Potrace needs a binary PBM, whatever the model sent back."""
    client = fake_client(line_art_png())
    pbm = generate_line_art(photo(), request_for(), configured, client)
    assert pbm.startswith(b"P4")


def test_grey_fringes_are_binarised(configured: Settings) -> None:
    """Anti-aliased edges become solid black, not dropped."""
    client = fake_client(line_art_png())
    pbm = generate_line_art(photo(), request_for(), configured, client)
    page = decode_pbm(pbm)
    assert page.getpixel((30, 22)) == 0  # the stroke
    assert page.getpixel((30, 24)) == 0  # its grey fringe
    assert page.getpixel((0, 0)) != 0  # the page stays white


def test_request_carries_photo_prompt_and_format(configured: Settings) -> None:
    """The model gets the image, an instruction, and an explicit output format."""
    client = fake_client(line_art_png())
    generate_line_art(photo(), request_for(size=(1024, 768)), configured, client)

    sent = client.interactions.calls[0]
    assert sent["model"] == configured.gemini_model
    kinds = [part["type"] for part in sent["input"]]
    # instruction, then the worked examples, then the photo to convert last
    assert kinds[0] == "text"
    assert kinds[-1] == "image"
    assert sent["response_format"]["type"] == "image"
    assert sent["response_format"]["aspect_ratio"] == "4:3"
    assert sent["timeout"] == configured.gemini_timeout_seconds


def test_preview_asks_for_a_smaller_image(configured: Settings) -> None:
    """Previews are cheaper and faster; downloads get the full size."""
    preview_client = fake_client(line_art_png())
    generate_line_art(photo(), request_for(preview=True), configured, preview_client)

    final_client = fake_client(line_art_png())
    generate_line_art(photo(), request_for(preview=False), configured, final_client)

    assert preview_client.interactions.calls[0]["response_format"]["image_size"] == (
        configured.gemini_preview_image_size
    )
    assert final_client.interactions.calls[0]["response_format"]["image_size"] == (configured.gemini_image_size)


def test_heavy_thickness_widens_the_strokes(configured: Settings) -> None:
    """Thickness still applies to what the model drew."""
    thin = generate_line_art(photo(), request_for(thickness=1), configured, fake_client(line_art_png()))
    thick = generate_line_art(photo(), request_for(thickness=5), configured, fake_client(line_art_png()))
    assert ink(thick) > ink(thin)


@pytest.mark.parametrize(
    ("size", "expected"),
    [((1000, 1000), "1:1"), ((1600, 900), "16:9"), ((600, 900), "2:3"), ((1024, 768), "4:3")],
)
def test_aspect_ratio_snaps_to_a_supported_value(size: tuple[int, int], expected: str) -> None:
    """The API takes a fixed set, so we pick the nearest rather than let it crop."""
    assert _aspect_ratio(size) == expected


@pytest.mark.parametrize(("detail", "marker"), [(2, "toddler"), (5, "young child"), (9, "older child")])
def test_prompt_scales_with_detail(detail: int, marker: str) -> None:
    """Detail is a statement about the drawing, so it belongs in the instruction."""
    assert marker in build_prompt(Options(detail=detail))


@pytest.mark.parametrize(("thickness", "marker"), [(1, "fine"), (3, "medium"), (5, "thick")])
def test_prompt_scales_with_thickness(thickness: int, marker: str) -> None:
    """Stroke weight is asked for, not filtered in afterwards."""
    assert marker in build_prompt(Options(thickness=thickness))


def test_prompt_forbids_filled_black() -> None:
    """A solid black mane leaves nothing to colour."""
    prompt = build_prompt(Options())
    assert "no shading" in prompt
    assert "white" in prompt


def test_missing_image_in_response_is_an_error(configured: Settings) -> None:
    """A refusal or empty response must not be handed to potrace."""
    with pytest.raises(GenerationError, match="no image"):
        generate_line_art(photo(), request_for(), configured, fake_client(None))


def test_transport_failure_is_wrapped(configured: Settings) -> None:
    """SDK errors surface as our own type so callers can report a reason."""
    client = fake_client(error=RuntimeError("connection reset"))
    with pytest.raises(GenerationError, match="connection reset"):
        generate_line_art(photo(), request_for(), configured, client)


def test_pipeline_uses_the_model_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    """With credentials present, the image model draws the page and potrace vectorises it."""
    monkeypatch.setattr(pipeline, "settings", Settings(gemini_api_key="test-key"))
    client = fake_client(line_art_png())

    result = pipeline.convert(photo(), options=Options(preview=True), client=client)
    assert b"<svg" in result.data[:512]
    # The shape asked for is the source's, so the model neither crops nor letterboxes it.
    assert client.interactions.calls[0]["response_format"]["aspect_ratio"] == "1:1"


def test_the_model_receives_real_png_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The part is labelled image/png, so it must be a PNG - an iPhone MPO upload is not."""
    monkeypatch.setattr(pipeline, "settings", Settings(gemini_api_key="test-key"))
    client = fake_client(line_art_png())
    source = Image.open(BytesIO(photo()))
    buf = BytesIO()
    source.save(buf, format="MPO", save_all=True, append_images=[source])

    pipeline.convert(buf.getvalue(), options=Options(preview=True), client=client)

    parts = client.interactions.calls[0]["input"]
    sent = base64.standard_b64decode(parts[-1]["data"])
    assert Image.open(BytesIO(sent)).format == "PNG"


def test_convert_fails_when_the_model_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing else can draw the page, so a failed generation is the request's failure."""
    monkeypatch.setattr(pipeline, "settings", Settings(gemini_api_key="test-key"))
    client = fake_client(error=FakeStatusError(429))

    with pytest.raises(pipeline.GenerationUnavailableError) as caught:
        pipeline.convert(photo(), options=Options(preview=True), client=client)
    assert caught.value.reason is FailureReason.QUOTA


def test_convert_needs_the_image_model() -> None:
    """No key configured means no network call, and a reason that says so."""
    assert not pipeline.settings.gemini_enabled
    with pytest.raises(pipeline.GenerationUnavailableError) as caught:
        pipeline.convert(photo(), options=Options(preview=True))
    assert caught.value.reason is FailureReason.NOT_CONFIGURED


def test_examples_are_shown_as_photo_then_page(with_examples: Settings) -> None:
    """The harness interleaves each pair so the model sees input and correct output together."""
    client = fake_client(line_art_png())
    generate_line_art(photo(), request_for(), with_examples, client)

    parts = client.interactions.calls[0]["input"]
    images = [i for i, part in enumerate(parts) if part["type"] == "image"]
    # Two example pairs (4 images) plus the real photo, which must come last.
    assert len(images) == 2 * with_examples.gemini_max_examples + 1
    assert images[-1] == len(parts) - 1


def test_shipped_examples_dir_loads_cleanly() -> None:
    """The bundled directory is wired up and parses, whether or not any pairs have been added yet.

    Only the README and CREDITS live there until licensed pairs are generated, so zero pairs is a
    valid state; anything that is there must be a complete image pair.
    """
    settings = Settings()
    assert settings.gemini_example_dir is not None
    assert settings.gemini_example_dir.is_dir()
    for example in load_examples(settings.gemini_example_dir, settings.gemini_max_examples):
        assert example.source
        assert example.target
        assert example.source_mime.startswith("image/")


def test_empty_example_dir_sends_the_instruction_and_photo_alone(tmp_path: Path) -> None:
    """Few-shot off: an existing but empty directory degrades to the plain prompt."""
    (tmp_path / "README.md").write_text("not an example")
    empty = Settings(gemini_api_key="test-key", gemini_example_dir=tmp_path)
    client = fake_client(line_art_png())
    pbm = generate_line_art(photo(), request_for(), empty, client)

    assert pbm.startswith(b"P4")
    assert [part["type"] for part in client.interactions.calls[0]["input"]] == ["text", "image"]


def test_example_limit_is_respected(tmp_path: Path) -> None:
    """Each pair costs input tokens on every request, so the cap has to bite."""
    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.source.png").write_bytes(line_art_png())
        (tmp_path / f"{name}.target.png").write_bytes(line_art_png())
    assert len(load_examples(tmp_path, 2)) == 2


def test_unpaired_example_is_skipped(tmp_path: Path) -> None:
    """A source with no matching target degrades the prompt; it must not raise."""
    (tmp_path / "lonely.source.png").write_bytes(line_art_png())
    (tmp_path / "paired.source.png").write_bytes(line_art_png())
    (tmp_path / "paired.target.png").write_bytes(line_art_png())
    assert len(load_examples(tmp_path, 5)) == 1


def test_missing_example_dir_is_not_an_error(tmp_path: Path) -> None:
    """Unset or absent means instruction-only, not a crash."""
    assert load_examples(None, 2) == ()
    assert load_examples(tmp_path / "nope", 2) == ()


def test_no_examples_means_no_harness_parts() -> None:
    """With nothing to show, the request carries the instruction alone."""
    assert _example_parts(()) == []


def test_unknown_extension_falls_back_to_png(tmp_path: Path) -> None:
    """An unguessable MIME type must still produce a valid image part."""
    (tmp_path / "x.source.weird").write_bytes(line_art_png())
    (tmp_path / "x.target.weird").write_bytes(line_art_png())
    example = load_examples(tmp_path, 1)[0]
    assert example.source_mime == "image/png"


def test_client_is_built_from_settings_when_not_injected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Production passes no client, so the SDK one is constructed from the configured key."""
    built: dict[str, object] = {}

    def fake_ctor(api_key: str) -> object:
        built["api_key"] = api_key
        return fake_client(line_art_png())

    monkeypatch.setattr(generative.genai, "Client", fake_ctor)
    pbm = generate_line_art(photo(), request_for(), Settings(gemini_api_key="secret-key"))
    assert built["api_key"] == "secret-key"
    assert pbm.startswith(b"P4")


def test_example_dataclass_is_hashable_for_the_cache() -> None:
    """load_examples is lru_cached, so its return value must be safely reusable."""
    example = Example(source=b"a", source_mime="image/png", target=b"b", target_mime="image/png")
    assert hash(example)


class FakeStatusError(Exception):
    """Stands in for the SDK's APIStatusError, which carries a status_code."""

    def __init__(self, status_code: int) -> None:
        """Record the HTTP status the provider returned."""
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (429, FailureReason.QUOTA),
        (401, FailureReason.AUTH),
        (403, FailureReason.AUTH),
        (400, FailureReason.INVALID_REQUEST),
        (503, FailureReason.UNAVAILABLE),
        (504, FailureReason.TIMEOUT),
        (418, FailureReason.UNKNOWN),
    ],
)
def test_status_codes_classify(status: int, expected: FailureReason) -> None:
    """Classification is on the SDK's status code, not on parsing its message text."""
    assert classify(FakeStatusError(status)) == expected


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (TimeoutError("slow"), FailureReason.TIMEOUT),
        (ConnectionError("reset"), FailureReason.UNAVAILABLE),
        (ValueError("odd"), FailureReason.UNKNOWN),
    ],
)
def test_transport_errors_classify(exc: Exception, expected: FailureReason) -> None:
    """Errors without a status code still get a useful reason."""
    assert classify(exc) == expected


def test_quota_error_reaches_the_caller_as_a_reason(configured: Settings) -> None:
    """The 429 that blocked the first live run must arrive as a code, not a wall of JSON."""
    client = fake_client(error=FakeStatusError(429))
    with pytest.raises(GenerationError) as caught:
        generate_line_art(photo(), request_for(), configured, client)
    assert caught.value.reason is FailureReason.QUOTA


def test_empty_response_is_a_refusal(configured: Settings) -> None:
    """No image back is a refusal, distinct from a transport failure."""
    with pytest.raises(GenerationError) as caught:
        generate_line_art(photo(), request_for(), configured, fake_client(None))
    assert caught.value.reason is FailureReason.REFUSED


def test_every_reason_has_a_message() -> None:
    """A code with no wording would surface as a blank explanation in the UI."""
    for reason in FailureReason:
        assert FAILURE_MESSAGES[reason].strip()


def test_user_instructions_reach_the_prompt() -> None:
    """The point of the box: a request the sliders cannot express."""
    prompt = build_prompt(Options(instructions="remove the text in the background"))
    assert "remove the text in the background" in prompt
    # Last, so it can override the general guidance where the two disagree.
    assert prompt.index("Additional instructions") > prompt.index("colouring book page")


def test_blank_instructions_add_nothing() -> None:
    """Whitespace must not append an empty, confusing clause."""
    assert "Additional instructions" not in build_prompt(Options(instructions="   "))
    assert "Additional instructions" not in build_prompt(Options())


def test_instructions_are_labelled_not_merged() -> None:
    """Marked as a user request so the model does not read it as part of the style spec."""
    assert "Additional instructions from the user:" in build_prompt(Options(instructions="no fence"))


def test_a_description_is_sent_without_a_photograph(with_examples: Settings) -> None:
    """No source means no source part: the only images are the style references."""
    client = fake_client(line_art_png())
    pbm = generate_line_art(None, request_for(instructions="a dragon on a bicycle"), with_examples, client)

    assert pbm.startswith(b"P4")
    parts = client.interactions.calls[0]["input"]
    images = [part for part in parts if part["type"] == "image"]
    # Finished pages only - the example photographs would be noise with nothing to redraw.
    assert len(images) == with_examples.gemini_max_examples
    assert parts[-1] == {"type": "text", "text": "Now draw the requested subject in the same style."}
    assert "a dragon on a bicycle" in parts[0]["text"]


def test_a_description_without_examples_is_the_prompt_alone() -> None:
    """With the harness switched off, the request is a single text part."""
    bare = Settings(gemini_api_key="test-key", gemini_example_dir=None)
    client = fake_client(line_art_png())
    generate_line_art(None, request_for(instructions="a cat"), bare, client)

    assert [part["type"] for part in client.interactions.calls[0]["input"]] == ["text"]


def test_description_prompt_names_the_subject_not_a_photograph() -> None:
    """The text is the subject here, not an amendment to a photo the model was never sent."""
    prompt = build_prompt(Options(instructions="  a dragon on a bicycle  ", detail=2), from_photo=False)
    assert prompt.endswith("Subject described by the user: a dragon on a bicycle")
    assert STYLE_RULES in prompt
    assert "toddler" in prompt
    assert "photograph" not in prompt
    assert "Additional instructions" not in prompt


def test_photo_prompt_keeps_the_shared_style_rules() -> None:
    """Both prompts carry the same rules, so the two paths cannot drift apart."""
    assert STYLE_RULES in build_prompt(Options())


@pytest.mark.parametrize(("orientation", "ratio"), [("portrait", "3:4"), ("landscape", "4:3")])
def test_generate_draws_from_a_description(monkeypatch: pytest.MonkeyPatch, orientation: str, ratio: str) -> None:
    """The page shape is the caller's choice, since there is no photograph to take it from."""
    monkeypatch.setattr(pipeline, "settings", Settings(gemini_api_key="test-key"))
    client = fake_client(line_art_png())

    result = pipeline.generate(Options(instructions="a cat", preview=True), orientation, client=client)

    assert result.data.startswith(b"<?xml") or b"<svg" in result.data
    assert client.interactions.calls[0]["response_format"]["aspect_ratio"] == ratio


def test_generate_needs_the_image_model() -> None:
    """Without credentials there is nothing to draw with."""
    assert not pipeline.settings.gemini_enabled
    with pytest.raises(pipeline.GenerationUnavailableError) as caught:
        pipeline.generate(Options(instructions="a cat"))
    assert caught.value.reason is FailureReason.NOT_CONFIGURED


def test_generate_fails_when_the_model_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed generation is the request's failure, reported with the classified reason."""
    monkeypatch.setattr(pipeline, "settings", Settings(gemini_api_key="test-key"))
    client = fake_client(error=FakeStatusError(429))

    with pytest.raises(pipeline.GenerationUnavailableError) as caught:
        pipeline.generate(Options(instructions="a cat"), client=client)
    assert caught.value.reason is FailureReason.QUOTA
