"""Build cached page evidence for digital and scanned PDFs."""

import argparse
from functools import cache, partial
from pathlib import Path

from src.loader.pdf import DEFAULT_PDF_DPI, load_pdf, merge_text_layer
from src.perception.build_evidence_cache import _load_generator
from src.perception.evidence import PROMPT_VERSIONS, ROOT, TWO_PASS_PROMPT_VERSION, perceive


def perceive_pdf(
    path: Path, *, generate, cache_root: Path, dpi: int = DEFAULT_PDF_DPI,
    doc_id: str | None = None, prompt_version: str = TWO_PASS_PROMPT_VERSION,
    retries: int = 2,
):
    """Yield one cached evidence record per page."""
    for page in load_pdf(path, dpi=dpi, doc_id=doc_id):
        with page.image:
            record = perceive(
                image_id=page.image_id, source_path=page.source["path"], source=page.source,
                load_image=lambda: page.image, generate=generate, cache_root=cache_root,
                refine_regions=partial(merge_text_layer, page),
                prompt_version=prompt_version, retries=retries, split_failed_views=True,
            )
        yield record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", type=Path, nargs="+", help="Input PDFs. Their stems become document IDs.")
    parser.add_argument("--doc-id", help="Document ID override for one input PDF.")
    parser.add_argument("--dpi", type=int, default=DEFAULT_PDF_DPI, help="DPI for the page evidence.")
    parser.add_argument("--cache-root", type=Path, default=ROOT / "cache/evidence")
    parser.add_argument("--prompt-version", default=TWO_PASS_PROMPT_VERSION, choices=PROMPT_VERSIONS)
    parser.add_argument("--model-dir", type=Path, help="Local Qwen3-VL-4B-Instruct checkpoint.")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    args = parser.parse_args(argv)
    if args.dpi <= 0 or args.max_new_tokens <= 0 or args.gpu < 0:
        parser.error("DPI and max-new-tokens must be positive, and GPU must be non-negative.")
    if args.doc_id is not None and len(args.pdfs) != 1:
        parser.error("--doc-id requires exactly one PDF.")
    if len({pdf.stem for pdf in args.pdfs}) != len(args.pdfs):
        parser.error("Use distinct document IDs for PDFs that share a filename stem.")

    @cache
    def get_generator():
        return _load_generator(args)

    def generate(image, prompt):
        return get_generator()(image, prompt)

    for pdf in args.pdfs:
        for record in perceive_pdf(
            pdf, generate=generate, cache_root=args.cache_root, dpi=args.dpi,
            doc_id=args.doc_id, prompt_version=args.prompt_version,
        ):
            native = sum(region["origin"] == "pdf_text_layer" for region in record["regions"])
            print(f"{record['image_id']}: {native}/{len(record['regions'])} text-layer regions", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
