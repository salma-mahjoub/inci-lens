"""Send the models and the test page to Hugging Face (three private repositories).

    uv run --with huggingface_hub python deploy/huggingface/publish.py --user NAME --dry-run
    uv run --with huggingface_hub python deploy/huggingface/publish.py --user NAME

Log in first, in your own terminal, with `hf auth login`: the token stays on your computer and is
never read or printed here. The repositories are created private; make them public from their
settings page when the project goes public. They are:
    - the reader (TrOCR) with its model card;
    - the ingredient-list detector (Faster R-CNN) with its model card;
    - the Space (ZeroGPU, free for accounts in good standing): `app.py`, the `inci_lens` package,
      the official INCI glossary and the CosIng table; it reads the two models through the
      variables READER_ID and DETECTOR_ID and needs the secret HF_TOKEN (a read token) while they
      are private. `--models-only` sends only the two models.
"""

import argparse
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
READER_FOLDER = Path("models/trocr-base/best")
DETECTOR_WEIGHTS = Path("models/rcnn-baseline/best.pt")
DATA_FILES = [
    Path("data/raw/inci_glossary_2025.mhtml"),
    Path("data/raw/cosing/cosing_inventory.csv"),
]
READER_NAME, DETECTOR_NAME, SPACE_NAME = (
    "inci-lens-trocr-base",
    "inci-lens-list-detector",
    "inci-lens-demo",
)


def stage_space(target: Path) -> None:
    """Gather the files of the Space in `target`."""
    shutil.copytree(
        "src/inci_lens", target / "inci_lens", ignore=shutil.ignore_patterns("__pycache__")
    )
    for name in ("app.py", "requirements.txt"):
        shutil.copy(HERE / name, target / name)
    shutil.copy(HERE / "SPACE_README.md", target / "README.md")
    shutil.copytree(HERE / "examples", target / "examples")
    for path in DATA_FILES:
        (target / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target / path)


def card(name: str, user: str) -> bytes:
    return (HERE / name).read_text(encoding="utf-8").replace("REPLACE_USER", user).encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--user", required=True, help="your Hugging Face user name")
    parser.add_argument("--dry-run", action="store_true", help="list what would be sent")
    parser.add_argument("--models-only", action="store_true", help="do not create the Space")
    parser.add_argument("--public", action="store_true", help="make the Space public")
    args = parser.parse_args()
    for path in [READER_FOLDER / "model.safetensors", DETECTOR_WEIGHTS, *DATA_FILES]:
        if not path.exists():
            raise SystemExit(f"{path} not found.")
    reader_id, detector_id = f"{args.user}/{READER_NAME}", f"{args.user}/{DETECTOR_NAME}"
    space_id = f"{args.user}/{SPACE_NAME}"

    with tempfile.TemporaryDirectory() as folder:
        space = Path(folder)
        stage_space(space)
        if args.dry_run:
            print(f"reader {reader_id}:")
            for path in sorted(READER_FOLDER.iterdir()):
                print(f"  {path.name}  ({path.stat().st_size / 1e6:.1f} MB)")
            print("  README.md  (model card)")
            print(f"detector {detector_id}:")
            print(f"  best.pt  ({DETECTOR_WEIGHTS.stat().st_size / 1e6:.1f} MB)")
            print("  README.md  (model card)")
            if not args.models_only:
                print(f"space {space_id}:")
                for path in sorted(p for p in space.rglob("*") if p.is_file()):
                    if "inci_lens/" not in str(path.relative_to(space)):
                        print(f"  {path.relative_to(space)}")
                n_files = sum(1 for _ in (space / "inci_lens").rglob("*.py"))
                print(f"  inci_lens/  ({n_files} files)")
            return

        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(reader_id, private=True, exist_ok=True)
        api.upload_folder(repo_id=reader_id, folder_path=str(READER_FOLDER))
        api.upload_file(
            path_or_fileobj=card("MODEL_CARD.md", args.user),
            path_in_repo="README.md",
            repo_id=reader_id,
        )
        print(f"reader: https://huggingface.co/{reader_id}")
        api.create_repo(detector_id, private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(DETECTOR_WEIGHTS), path_in_repo="best.pt", repo_id=detector_id
        )
        api.upload_file(
            path_or_fileobj=card("DETECTOR_CARD.md", args.user),
            path_in_repo="README.md",
            repo_id=detector_id,
        )
        print(f"detector: https://huggingface.co/{detector_id}")
        if args.models_only:
            return
        api.create_repo(
            space_id,
            repo_type="space",
            space_sdk="gradio",
            space_hardware="zero-a10g",  # free for accounts in good standing (2 Spaces max)
            private=not args.public,
            exist_ok=True,
        )
        api.add_space_variable(space_id, "READER_ID", reader_id)
        api.add_space_variable(space_id, "DETECTOR_ID", detector_id)
        api.upload_folder(repo_id=space_id, repo_type="space", folder_path=str(space))
    print(f"space: https://huggingface.co/spaces/{space_id}")
    print("If the repositories are private, the Space needs the secret HF_TOKEN (a read token).")


if __name__ == "__main__":
    main()
