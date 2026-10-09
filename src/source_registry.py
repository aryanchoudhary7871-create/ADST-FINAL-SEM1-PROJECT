"""Require an auditable source entry before training on imported records."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def source_metadata_issues(bundle, root=ROOT, data_dir=None):
    has_data=any(not frame.empty for frame in bundle.values())
    if not has_data: return []
    data_dir=Path(data_dir) if data_dir is not None else Path(root)/"data"
    sources_path=data_dir/"sources.json"
    manifest_path=data_dir/"metadata"/"dataset_manifest.json"
    try:
        sources=json.loads(sources_path.read_text(encoding="utf-8"))
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError,json.JSONDecodeError) as exc:
        return [f"Source registry or dataset manifest cannot be read: {exc}"]
    datasets=manifest.get("datasets",[])
    if not datasets: return ["No dataset entries in data/metadata/dataset_manifest.json; record the source before using match rows."]
    errors=[]
    for item in datasets:
        missing=[k for k in ["dataset_id","source_id","game","tournament","collection_method","license_status","files"] if not item.get(k)]
        if missing: errors.append(f"Dataset manifest entry is missing: {', '.join(missing)}.")
        src=sources.get(item.get("source_id"),{})
        for key in ["source_name","source_url","accessed_date","data_type"]:
            if not src.get(key): errors.append(f"Source {item.get('source_id')} is missing {key} in data/sources.json.")
        if src and not src.get("contains_structured_match_statistics",False):
            errors.append(f"Source {item.get('source_id')} is a reference/listing, not structured match statistics.")
        if src and src.get("used_for_bgmi_training") is False and str(item.get("game","BGMI")).casefold()=="bgmi":
            errors.append(f"Source {item.get('source_id')} is explicitly excluded from BGMI training.")
    return errors
