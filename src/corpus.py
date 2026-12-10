"""Load the sample data and turn it into retrievable documents."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

STOCK_LABEL = {"in_stock": "متوفر", "low_stock": "متوفر بكمية محدودة", "out_of_stock": "غير متوفر حاليا"}


@dataclass
class Doc:
    doc_id: str
    doc_type: str          # product | policy | order
    title: str
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def index_text(self) -> str:
        return self.text if self.title in self.text else f"{self.title}. {self.text}"

    def label(self) -> str:
        if self.doc_type == "order":
            return f"طلب {self.doc_id} — {self.meta['status']}"
        kind = {"product": "منتج", "policy": "سياسة"}[self.doc_type]
        return f"{kind} {self.doc_id} — {self.title}"


def _stock(p: dict) -> str:
    base = STOCK_LABEL[p["stock"]]
    if p["stock"] == "low_stock" and p.get("stock_qty"):
        return f"{base} (فاضل {p['stock_qty']} قطع)"
    return base


def _product_doc(p: dict) -> Doc:
    text = (
        f"الفئة: {p['category']}، {p['subcategory']}. السعر: {p['price_egp']} جنيه. "
        f"الدرجات والمقاسات: {'، '.join(p['variants'])}. المتوفر: {_stock(p)}. {p['description']}"
    )
    return Doc(p["id"], "product", p["name"], text, meta=p)


def _order_doc(o: dict) -> Doc:
    text = (
        f"الطلب {o['id']}: {o['status']}. تم الطلب {o['placed']}. "
        f"التسليم: {o['delivered'] or 'لم يتم التسليم بعد'}. المنطقة: {o['zone']}. "
        f"الإجمالي {o['total_egp']} جنيه شامل {o['shipping_egp']} جنيه شحن. "
        f"المنتجات: {'، '.join(o['items'])}. {o['note']}"
    )
    return Doc(o["id"], "order", f"الطلب {o['id']}", text, meta=o)


def load_docs(data_dir: str | Path = "data") -> list[Doc]:
    data_dir = Path(data_dir)
    catalog = json.loads((data_dir / "catalog.json").read_text(encoding="utf-8"))
    policies = json.loads((data_dir / "policies.json").read_text(encoding="utf-8"))
    orders = json.loads((data_dir / "orders.json").read_text(encoding="utf-8"))

    docs: list[Doc] = [_product_doc(p) for p in catalog["products"]]
    for d in policies["docs"]:
        docs.append(Doc(d["id"], "policy", d["title"], d["text"], meta=d))
    docs.extend(_order_doc(o) for o in orders["orders"])
    return docs
