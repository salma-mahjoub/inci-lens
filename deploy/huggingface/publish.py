"""Send the reader and its test page to Hugging Face (two private repositories).

    uv run --with huggingface_hub python deploy/huggingface/publish.py --user NAME --dry-run
    uv run --with huggingface_hub python deploy/huggingface/publish.py --user NAME

Log in first, in your own terminal, with `hf auth login`: the token stays on your computer and is
never read or printed here. Both repositories are created private; make them public from their
settings page when the project goes public. The model repository gets the files of
`models/trocr-base/best` and the model card; the Space gets `app.py`, its requirements, the
`inci_lens` package and the Space card.
"""

import argparse
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
MODEL_FOLDER = Path("models/trocr-base/best")
MODEL_NAME, SPACE_NAME = "inci-lens-trocr-base", "inci-lens-demo"


def stage_space(target: Path, user: str) -> None:
    """Gather the files of the Space in `target`."""
    shutil.copytree(
        "src/inci_lens", target / "inci_lens", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copy(HERE / "app.py", target / "app.py")
    shutil.copy(HERE / "requirements.txt", target / "requirements.txt")
    shutil.copy(HERE / "SPACE_README.md", target / "README.md")


def model_card(user: str) -> str:
    return (HERE / "MODEL_CARD.md").read_text(encoding="utf-8").replace("REPLACE_USER", user)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--user", required=True, help="your Hugging Face user name")
    parser.add_argument(
        "--dry-run", action="store_true", help="list what would be sent, send nothing"
    )
    args = parser.parse_args()
    if not (MODEL_FOLDER / "model.safetensors").exists():
        raise SystemExit(f"{MODEL_FOLDER}/model.safetensors not found.")
    model_id, space_id = f"{args.user}/{MODEL_NAME}", f"{args.user}/{SPACE_NAME}"

    with tempfile.TemporaryDirectory() as folder:
        space = Path(folder)
        stage_space(space, args.user)
        if args.dry_run:
            print(f"model {model_id}:")
            for path in sorted(MODEL_FOLDER.iterdir()):
                print(f"  {path.name}  ({path.stat().st_size / 1e6:.1f} MB)")
            print("  README.md  (model card)")
            print(f"space {space_id}:")
            for path in sorted(space.rglob("*")):
                if path.is_file() and path.parent == space:
                    print(f"  {path.name}")
            print(f"  inci_lens/  ({sum(1 for _ in (space / 'inci_lens').rglob('*.py'))} files)")
            return

        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(model_id, private=True, exist_ok=True)
        api.upload_folder(repo_id=model_id, folder_path=str(MODEL_FOLDER))
        api.upload_file(
            path_or_fileobj=model_card(args.user).encode(),
            path_in_repo="README.md",
            repo_id=model_id,
        )
        api.create_repo(
            space_id, repo_type="space", space_sdk="gradio", private=True, exist_ok=True
        )
        api.add_space_variable(space_id, "MODEL_ID", model_id)
        api.upload_folder(repo_id=space_id, repo_type="space", folder_path=str(space))
    print(f"model: https://huggingface.co/{model_id}")
    print(f"space: https://huggingface.co/spaces/{space_id}")
    print("Last step, on the Space settings page: add the secret HF_TOKEN (a read token).")


if __name__ == "__main__":
    main()
