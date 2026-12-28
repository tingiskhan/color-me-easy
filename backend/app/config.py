"""Application settings.

Everything is overridable from the environment so the container needs no code changes. The
`COLORME_` prefix keeps our knobs out of the way of other software; `GEMINI_API_KEY` is read
under its conventional name because that is what the Google tooling already sets.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from the environment once at import."""

    model_config = SettingsConfigDict(
        env_prefix="COLORME_",
        env_file=".env",
        extra="ignore",
        frozen=True,
        # Lets tests construct Settings(gemini_api_key=...) despite the env alias.
        populate_by_name=True,
    )

    # --- Uploads ----------------------------------------------------------------------------
    # Enforced by reading in chunks, never by trusting Content-Length.
    max_upload_bytes: int = 15 * 1024 * 1024
    upload_chunk_bytes: int = 64 * 1024
    # Multipart boundaries and the other form fields, allowed on top of the file itself.
    max_form_overhead_bytes: int = 64 * 1024
    # The only decoders Pillow may try, whatever MIME type the client claims.
    # JPEG covers MPO too, the multi-picture container iPhones write for HDR and portrait shots:
    # Pillow opens it through the JPEG plugin, and the first frame is an ordinary JPEG.
    allowed_formats: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP"})
    # Decompression-bomb guard. Room for a 48 MP phone photo; decoding one takes ~0.2 GB.
    max_image_pixels: int = 50_000_000

    # --- Render size ------------------------------------------------------------------------
    target_px_final: int = 1800
    target_px_preview: int = 900

    # --- Gemini (the line-art backend) ------------------------------------------------------
    # Every page is drawn by the image model; without a key nothing can be generated.
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "COLORME_GEMINI_API_KEY"),
    )
    gemini_model: str = "gemini-3.1-flash-image"
    gemini_image_size: str = "2K"
    gemini_preview_image_size: str = "1K"
    gemini_timeout_seconds: float = 90.0
    # Few-shot harness: a directory of `<name>.source.<ext>` / `<name>.target.<ext>` pairs shown
    # to the model before the real photo. Telling it "no shading" is weaker than showing it a
    # finished page. Set to None to send the instruction alone.
    gemini_example_dir: Path | None = Path(__file__).resolve().parent / "style_examples"
    gemini_max_examples: int = 2
    # Free-text instructions from the user, appended to the prompt. Capped because the whole
    # request is billed by input tokens and there is no reason for an essay here.
    max_instruction_chars: int = 500
    # The API accepts only JPEG for generated output (response_format.mime_type), so line art
    # arrives lossy: hard black strokes on white are exactly what JPEG rings around.
    gemini_output_mime: str = "image/jpeg"
    # The model returns anti-aliased greys; potrace wants a hard bilevel image.
    gemini_binarize_threshold: int = 128

    # --- potrace ----------------------------------------------------------------------------
    potrace_timeout_seconds: int = 30
    potrace_alphamax: str = "1.2"
    potrace_opttolerance: str = "0.4"
    pdf_margin: str = "0.5in"
    pdf_page_portrait: str = "a4"
    pdf_page_landscape: str = "297x210mm"  # potrace has no orientation flag

    @property
    def gemini_enabled(self) -> bool:
        """Whether the generative backend has credentials to run."""
        return self.gemini_api_key is not None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings instance. Tests clear the cache to override the environment."""
    return Settings()


settings = get_settings()
