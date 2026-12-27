import re
import pandas as pd

LABELS = {
    "age": "Age", "account_age_days": "Account age (days)", "avg_order_value_usd": "Order value (USD)",
    "days_to_return": "Days to return", "total_orders_lifetime": "Total orders",
    "total_returns_lifetime": "Total returns", "return_rate_pct": "Return rate (%)",
    "customer_support_contacts": "Support contacts", "previous_dispute_count": "Past disputes",
    "wishlist_to_cart_time_hrs": "Wishlist to cart (hours)", "refund_ratio": "Refund / order value",
    "is_high_value_item": "High value item", "discount_used": "Discount used",
    "item_returned_opened": "Item opened", "return_packaging_intact": "Packaging intact",
    "photo_evidence_provided": "Photo given", "address_change_before_delivery": "Address changed",
    "refund_to_different_account": "Refund to other account", "multiple_accounts_flag": "Multiple accounts",
    "over_refund": "Refund more than order value", "fast_return": "Returned within 5 days",
    "late_return": "Returned after 30 days", "quick_cart": "Added to cart within 5 hours",
    "invalid_tracking": "Invalid tracking", "high_value_fast": "Costly item returned fast",
    "customer_segment": "Segment level (0=New, 4=Platinum)",
}
YES_NO = {"is_high_value_item", "discount_used", "item_returned_opened", "return_packaging_intact",
          "photo_evidence_provided", "address_change_before_delivery", "refund_to_different_account",
          "multiple_accounts_flag", "over_refund", "fast_return", "late_return", "quick_cart",
          "invalid_tracking", "high_value_fast"}
GROUPS = ["return_reason", "product_category", "payment_method"]


def readable(part, row):
    m = re.match(r"(.+?) = (.*) \((raises|lowers) (.+) by (\d+) pts\)$", part)
    if not m:
        return part
    name, value, way, kind, points = m.groups()
    group = next((g for g in GROUPS if name.startswith(g + "_")), None)
    if group:
        option = name[len(group) + 1:]
        verb = "is" if row.get(group) == option else "is not"
        text = f"{group.replace('_', ' ').capitalize()} {verb} {option}"
    else:
        if value == "nan":
            value = "missing"
        elif name in YES_NO:
            value = "Yes" if float(value) == 1 else "No"
        elif value.endswith(".0"):
            value = value[:-2]
        text = f"{LABELS.get(name, name)}: {value}"
    arrow = "▲" if way == "raises" else "▼"
    return f"{text} ({arrow} {kind} {points})"
