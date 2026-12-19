
"""
RTF document loader.

Uses striprtf to convert Rich Text Format content into readable text.
"""

from pathlib import Path

from striprtf.striprtf import rtf_to_text

from plugrag.domain.models import Document
from plugrag.infrastructure.loaders._utils import (
    create_document,
    validate_source_file,
)


class RTFLoader:
    """Extract readable text from RTF documents."""

    SUPPORTED_EXTENSIONS = (".rtf",)

    def load(self, file_path: Path) -> list[Document]:
        """Convert an RTF file into one normalized Document."""

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        try:
            rtf_content = path.read_text(encoding="utf-8-sig")
            content = rtf_to_text(rtf_content)
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Unable to decode RTF file '{path.name}'."
            ) from exc
        except OSError as exc:
            raise ValueError(
                f"Unable to read RTF file '{path.name}'."
            ) from exc
        except Exception as exc:
            raise ValueError(
                f"Unable to extract text from RTF file '{path.name}'."
            ) from exc

        document = create_document(
            file_path=path,
            content=content,
            format_name="rtf",
        )

        return [document]
