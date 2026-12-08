import argparse
import json
import sys
from pathlib import Path

from clients.langfuse_client import connect_langfuse, upload_dataset
from experiment.results import write_json
from metrics.async_metric_runner import error_text
from settings import Settings
from utils.dataset_utils import read_dataset


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Validate a question CSV and optionally import it into Langfuse")
    parser.add_argument("--csv", type=Path, help="overrides DATASET_CSV")
    parser.add_argument("--dataset", help="overrides DATASET_NAME")
    parser.add_argument("--manifest", type=Path, help="override the path of the dataset manifest")
    parser.add_argument("--validate-only", action="store_true", help="write the manifest without connecting to Langfuse")
    args = parser.parse_args(argv)

    try:
        settings = Settings()
        dataset = read_dataset(args.csv or settings.dataset_csv, args.dataset or settings.dataset_name)
        manifest = dataset.manifest()
        path = args.manifest or settings.results_dir / "datasets" / f"{manifest['dataset_sha256']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, manifest)
        if not args.validate_only:
            with connect_langfuse(settings) as langfuse:
                upload_dataset(langfuse, dataset)
        print(json.dumps({**manifest, "manifest": str(path)}, ensure_ascii=True))
        return 0
    except Exception as error:
        print(error_text(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
