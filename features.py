seg_map = {"New": 0, "Bronze": 1, "Silver": 2, "Gold": 3, "Platinum": 4}

def add_features(d):
    d = d.copy()
    ok = lambda *cols: d[list(cols)].notnull().all(axis=1)   # blank input = blank flag
    d["refund_ratio"] = d["refund_amount_requested_usd"] / d["avg_order_value_usd"]
    d["over_refund"] = (d["refund_ratio"] > 1).astype(float).where(ok("refund_ratio"))
    d["fast_return"] = (d["days_to_return"] <= 5).astype(float).where(ok("days_to_return"))
    d["late_return"] = (d["days_to_return"] > 30).astype(float).where(ok("days_to_return"))
    d["quick_cart"] = (d["wishlist_to_cart_time_hrs"] <= 5).astype(float).where(ok("wishlist_to_cart_time_hrs"))
    d["invalid_tracking"] = 1 - d["tracking_number_valid"]
    d["high_value_fast"] = d["is_high_value_item"] * d["fast_return"]
    d["customer_segment"] = d["customer_segment"].map(seg_map)
    return d
