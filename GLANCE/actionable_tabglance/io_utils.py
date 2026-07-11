from __future__ import annotations

import json
import math
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def make_output_dir(base_dir: Path | str, prefix: str = "actionable_tabglance") -> Path:
    base = Path(base_dir)
    out = base / f"{prefix}_{timestamp_slug()}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, pd.Series):
        return {str(k): to_jsonable(v) for k, v in obj.to_dict().items()}
    if isinstance(obj, pd.DataFrame):
        return [to_jsonable(row) for row in obj.to_dict(orient="records")]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return None if math.isnan(value) else value
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items() if k != "action"}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def write_json(path: Path | str, data: Any) -> None:
    Path(path).write_text(
        json.dumps(to_jsonable(data), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def collect_environment_info() -> str:
    lines = [
        f"python: {sys.version}",
        f"platform: {platform.platform()}",
        f"cwd: {Path.cwd()}",
    ]
    for module_name in ["torch", "numpy", "pandas", "sklearn"]:
        try:
            module = __import__(module_name)
            version = getattr(module, "__version__", "unknown")
            lines.append(f"{module_name}: {version}")
            if module_name == "torch":
                lines.append(f"cuda_available: {module.cuda.is_available()}")
                if module.cuda.is_available():
                    lines.append(f"cuda_device: {module.cuda.get_device_name(0)}")
        except Exception as exc:
            lines.append(f"{module_name}: import failed: {exc}")
    return "\n".join(lines) + "\n"
