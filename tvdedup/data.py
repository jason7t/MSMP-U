"""Loading the TVs-all-merged data set.

The JSON file maps a modelID to a list of product descriptions. Every description has
``shop``, ``url``, ``modelID``, ``title`` and ``featuresMap`` (the key-value pairs).

IMPORTANT: ``model_id`` is only ever used as the gold standard in ``evaluation.py``.
It is never part of the representation, the LSH step or the similarity measure.
"""
import json
import zipfile
from dataclasses import dataclass, field


@dataclass
class Product:
    idx: int
    shop: str
    title: str
    model_id: str  # gold label: evaluation only
    features: dict = field(default_factory=dict)


def load_products(path):
    """Load the products from the .json file or from the .zip that contains it."""
    path = str(path)
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            name = next(
                n for n in z.namelist()
                if n.lower().endswith(".json") and not n.startswith("__MACOSX")
            )
            raw = json.loads(z.read(name).decode("utf-8"))
    else:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)

    products = []
    for model_id, items in raw.items():
        for it in items:
            products.append(
                Product(
                    idx=len(products),
                    shop=it["shop"],
                    title=it["title"],
                    model_id=it.get("modelID", model_id),
                    features=it.get("featuresMap", {}) or {},
                )
            )
    return products
