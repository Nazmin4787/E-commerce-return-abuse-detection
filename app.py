"""app.py: Streamlit page to check ONE return request."""
import pandas as pd
import streamlit as st

from features import seg_map
from predict import load_model, predict_requests

st.set_page_config(page_title="Return Request Checker", layout="wide")
st.title("Return and Refund Request Checker")
st.caption("Check one return request or a whole CSV file. The app suggests a risk level and shows the main reasons.")

art, _ = load_model()
ohe = art["pipeline"].named_steps["prep"].named_transformers_["categories"]
options = dict(zip(ohe.feature_names_in_, [list(c) for c in ohe.categories_]))

with st.sidebar:
    st.header("What the risk levels mean")
    st.success("**Auto-Approve**: the request looks genuine. The refund can go ahead.")
    st.warning("**Soft Verification**: ask the customer for a little more proof, such as a photo or an order check.")
    st.error("**Manual Investigation**: send the request to the fraud team before any refund.")

# ---------- menu: single request or bulk upload ----------
mode = st.sidebar.radio("Choose a mode", ["Single request", "Bulk upload and dashboard"])

if mode == "Bulk upload and dashboard":
    TIERS = ["Auto-Approve", "Soft Verification", "Manual Investigation"]
    file = st.file_uploader("Upload return requests (CSV)", type="csv")
    if file is None:
        st.info("The file needs the same columns as sample_requests.csv.")
        st.stop()

    try:
        data = pd.read_csv(file)
        if data.empty:
            raise ValueError("The file has no rows.")
        bad = data["total_returns_lifetime"] > data["total_orders_lifetime"]
        if bad.any():
            st.warning(f"{bad.sum()} rows have more returns than orders. They were not scored.")
            st.download_button("Download rows to fix", data[bad].to_csv(index=False),
                               "rows_to_fix.csv", "text/csv")
            data = data[~bad]
        if data.empty:
            raise ValueError("No valid rows left to check.")
        result = predict_requests(data)
    except Exception as e:
        st.error(f"Could not check this file: {e}")
        st.stop()

    counts = result["tier"].value_counts().reindex(TIERS, fill_value=0)
    cols = st.columns(4)
    cols[0].metric("Total requests", len(result))
    for col, name in zip(cols[1:], TIERS):
        col.metric(name, int(counts[name]))

    left, right = st.columns(2)
    with left:
        st.subheader("Requests per risk level")
        st.bar_chart(counts, sort=False)
    with right:
        st.subheader("Predicted types")
        st.bar_chart(result["predicted"].value_counts(), horizontal=True)

    chosen = st.multiselect("Show risk levels", TIERS, default=TIERS[1:])
    wanted = [c for c in ["order_id", "predicted", "confidence", "tier", "reasons"] if c in result]
    
    from readable import readable

    view = result[result["tier"].isin(chosen)]
    table = view[[c for c in wanted if c != "reasons"]].copy()
    lists = {i: [readable(p, data.loc[i]) for p in view.at[i, "reasons"].split("; ") if p]
            for i in view.index}
    for k in range(3):
        table[f"Reason {k + 1}"] = [lists[i][k] if k < len(lists[i]) else "" for i in view.index]
    st.dataframe(table, hide_index=True)

    if len(view):
        st.subheader("Read one case")
        i = st.selectbox("Order", view.index,
                         format_func=lambda x: str(view.at[x, "order_id"]) if "order_id" in view else str(x))
        for text in lists[i]:
            st.write("- " + text)
    st.download_button("Download all results", result.to_csv(index=False), "tier_results.csv", "text/csv")
    st.stop()          # the single request form below is skipped in this mode


# ---------- start from a real example (rows without blanks), then change any value ----------
examples = pd.read_csv("sample_requests.csv").dropna().reset_index(drop=True)
choice = st.selectbox("Start from an example request", range(len(examples)),
                      format_func=lambda i: f"Example {i + 1}")
row = examples.loc[choice]


def num(label, col, integer=False, maximum=None):
    key = f"{col}_{choice}"            # a new key for each example, so the boxes refill
    if integer:
        return st.number_input(label, min_value=0, value=int(row[col]), step=1, key=key)
    return st.number_input(label, min_value=0.0, max_value=maximum, value=float(row[col]), key=key)


def yes_no(label, col):
    index = 1 if int(row[col]) == 1 else 0
    return st.radio(label, ["No", "Yes"], index=index, horizontal=True, key=f"{col}_{choice}") == "Yes"


def pick(label, col, values):
    index = values.index(row[col]) if row[col] in values else 0
    return st.selectbox(label, values, index=index, key=f"{col}_{choice}")


with st.form("request_form"):
    st.subheader("Order and refund")
    c1, c2, c3 = st.columns(3)
    with c1:
        avg_order_value_usd = num("Order value (USD)", "avg_order_value_usd")
        refund_amount_requested_usd = num("Refund requested (USD)", "refund_amount_requested_usd")
    with c2:
        days_to_return = num("Days between order and return", "days_to_return", integer=True)
        wishlist_to_cart_time_hrs = num("Hours from wishlist to cart", "wishlist_to_cart_time_hrs")
    with c3:
        return_reason = pick("Return reason", "return_reason", options["return_reason"])
        product_category = pick("Product category", "product_category", options["product_category"])
        payment_method = pick("Payment method", "payment_method", options["payment_method"])

    st.subheader("Customer history")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = num("Age", "age", integer=True)
        account_age_days = num("Account age (days)", "account_age_days", integer=True)
        customer_segment = pick("Customer segment", "customer_segment", list(seg_map))
    with c2:
        total_orders_lifetime = num("Orders so far", "total_orders_lifetime", integer=True)
        total_returns_lifetime = num("Returns so far", "total_returns_lifetime", integer=True)
        
    with c3:
        customer_support_contacts = num("Support contacts", "customer_support_contacts", integer=True)
        previous_dispute_count = num("Past disputes", "previous_dispute_count", integer=True)

    st.subheader("Return details")
    c1, c2, c3 = st.columns(3)
    with c1:
        tracking_number_valid = yes_no("Tracking number is valid", "tracking_number_valid")
        refund_to_different_account = yes_no("Refund to a different account", "refund_to_different_account")
        address_change_before_delivery = yes_no("Address changed before delivery", "address_change_before_delivery")
    with c2:
        item_returned_opened = yes_no("Item returned opened", "item_returned_opened")
        return_packaging_intact = yes_no("Packaging intact", "return_packaging_intact")
        photo_evidence_provided = yes_no("Photo evidence given", "photo_evidence_provided")
    with c3:
        discount_used = yes_no("Discount used", "discount_used")
        multiple_accounts_flag = yes_no("Linked to several accounts", "multiple_accounts_flag")

    submitted = st.form_submit_button("Check this request", type="primary")

if submitted:
    if total_returns_lifetime > total_orders_lifetime:
        st.error("Returns cannot be more than orders. Please check the data.")
        st.stop()
    return_rate_pct = round(100 * total_returns_lifetime / max(total_orders_lifetime, 1), 1)
    request = pd.DataFrame([{
        "age": age, "account_age_days": account_age_days, "customer_segment": customer_segment,
        "avg_order_value_usd": avg_order_value_usd, "refund_amount_requested_usd": refund_amount_requested_usd,
        "is_high_value_item": float("nan"),                      # filled by the rule: order value above 200
        "discount_used": int(discount_used), "days_to_return": days_to_return,
        "total_orders_lifetime": total_orders_lifetime, "total_returns_lifetime": total_returns_lifetime,
        "return_rate_pct": return_rate_pct, "item_returned_opened": int(item_returned_opened),
        "return_packaging_intact": int(return_packaging_intact), "photo_evidence_provided": int(photo_evidence_provided),
        "address_change_before_delivery": int(address_change_before_delivery),
        "refund_to_different_account": int(refund_to_different_account),
        "multiple_accounts_flag": int(multiple_accounts_flag),
        "customer_support_contacts": customer_support_contacts, "previous_dispute_count": previous_dispute_count,
        "wishlist_to_cart_time_hrs": wishlist_to_cart_time_hrs, "tracking_number_valid": int(tracking_number_valid),
        "return_reason": return_reason, "product_category": product_category, "payment_method": payment_method,
    }])

    result = predict_requests(request, reasons="all").iloc[0]
    tier = result["tier"]

    st.divider()
    st.subheader("Result")
    message = f"**{tier}**: the model thinks this is a **{result['predicted']}** request ({result['confidence']:.0%} sure)."
    {"Auto-Approve": st.success, "Soft Verification": st.warning, "Manual Investigation": st.error}[tier](message)

    left, right = st.columns(2)
    with left:
        st.markdown("**Main reasons**")
        for reason in result["reasons"].split("; "):
            st.write("- " + reason)
        st.caption("These are the facts that pushed the model most. They show what the model used, "
                   "not proof of abuse, so a person should still check the case.")
    with right:
        st.markdown("**How sure is the model about each type?**")
        chances = {name: result[f"p_{name}"] for name in art["class_names"]}
        st.bar_chart(pd.Series(chances), horizontal=True)