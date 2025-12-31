import os
import re
import ast
import json
import datetime as dt
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
import datetime
from dotenv import load_dotenv
from google.cloud import bigquery
from google.oauth2 import service_account


# ------------ Config ------------
load_dotenv()

GHL_API_KEY = os.getenv("GHL_API_KEY")
GHL_LOCATION_ID = os.getenv("GHL_LOCATION_ID")
GHL_API_VERSION = os.getenv("GHL_API_VERSION", "2021-07-28")

META_ACCESS_TOKEN = os.getenv("META_ACCESS_TOKEN")
META_AD_ACCOUNT_ID = os.getenv("META_AD_ACCOUNT_ID")
META_API_VERSION = os.getenv("META_API_VERSION", "v19.0")

BIGQUERY_CREDENTIALS_FILE = os.getenv("BIGQUERY_CREDENTIALS", "bigquery_cbm_credentials.json")
BIGQUERY_DATASET = os.getenv("BIGQUERY_DATASET", "ghl_etl")

BASE = "https://services.leadconnectorhq.com"
session = requests.Session()
session.headers.update(
    {
        "Authorization": f"Bearer {GHL_API_KEY}",
        "Accept": "application/json",
        "Version": GHL_API_VERSION,
    }
)


def log(msg: str, level: str = "INFO"):
    """Lightweight logger with UTC timestamp and level."""
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    print(f"[{ts}] [{level}] {msg}")


# ------------ Helpers ------------

def extract_custom_value(cf: Dict[str, Any]):
    for key in ["value", "fieldValue", "fieldValueString", "fieldValueNumber", "fieldValueDate"]:
        if cf.get(key) is not None:
            return cf[key]
    return None

def normalize_field_name(name: str) -> str:
    return ''.join(c if c.isalnum() else '_' for c in (name or '').lower()).strip('_') or 'custom_field'


def sanitize_for_bq(df: pd.DataFrame) -> pd.DataFrame:
    """Convert list/dict columns to JSON strings to satisfy BigQuery schema inference."""
    if df.empty:
        return df
    df = df.copy()
    for col in df.columns:
        if df[col].apply(lambda x: isinstance(x, (list, dict))).any():
            df[col] = df[col].apply(lambda x: json.dumps(x) if isinstance(x, (list, dict)) else x)
    return df


def parse_jsonish(val: Any):
    """Best-effort literal_eval for strings that may be JSON-ish; pass through dict/list."""
    if val is None:
        return None
    if isinstance(val, (dict, list, tuple)):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return ast.literal_eval(val)
        except Exception:
            return None
    return None


def fetch_paginated(endpoint: str, params: Dict[str, Any], data_key: str) -> List[Dict[str, Any]]:
    """Fetch all pages for a GHL endpoint that supports startAfter pagination."""
    results: List[Dict[str, Any]] = []
    start_after = None
    start_after_id = None
    while True:
        page_params = {**params}
        if start_after:
            page_params["startAfter"] = start_after
            page_params["startAfterId"] = start_after_id
        resp = session.get(endpoint, params=page_params, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        items = payload.get(data_key) or []
        results.extend(items)
        log(f"Fetched {len(items)} from {endpoint} (page size {page_params.get('limit','?')}); total {len(results)}")
        meta = payload.get("meta") or {}
        start_after = meta.get("startAfter")
        start_after_id = meta.get("startAfterId")
        if not start_after and not start_after_id:
            break
    return results


def flatten_attributions(records: List[Dict[str, Any]]):
    """Flatten attribution arrays into top-level UTM fields on each record."""
    utm_keys = [
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_content",
        "utm_term",
        "utmAdId",
        "utm_id",
        "utmKeyword",
        "utmSessionSource",
    ]
    for r in records:
        for k in utm_keys:
            r.setdefault(k, None)
        raw = r.get("attributions")
        attrs = parse_jsonish(raw)
        if not isinstance(attrs, list) or not attrs:
            continue
        first = attrs[0]

        def pick(item, keys):
            for k in keys:
                if isinstance(item, dict) and item.get(k):
                    return item.get(k)
            return None

        r["utm_source"] = pick(first, ["utmSource", "utm_source", "utmSessionSource", "utmSessionMedium"])
        r["utm_medium"] = pick(first, ["utmMedium", "utm_medium", "medium"])
        r["utm_campaign"] = pick(first, ["utmCampaign", "utm_campaign"])
        r["utm_content"] = pick(first, ["utmContent", "utm_content"])
        r["utm_term"] = pick(first, ["utmTerm", "utm_term"])
        r["utmAdId"] = pick(first, ["utmAdId", "ad_id"])
        r["utm_id"] = pick(first, ["utm_id"])
        r["utmKeyword"] = pick(first, ["utmKeyword"])
        r["utmSessionSource"] = pick(first, ["utmSessionSource"])


# Flatten custom fields into records
def apply_custom_fields(items: List[Dict[str, Any]], field_map: Dict[str, Dict[str, str]]):
    """Flatten customFields array into top-level columns based on field metadata."""
    if not items or not field_map:
        return
    for item in items:
        seen = set()
        for cf in item.get("customFields") or []:
            fid = cf.get("id")
            meta = field_map.get(fid) if field_map else None
            if not meta:
                continue
            key = normalize_field_name(meta.get("name") or fid)
            if key in seen:
                key = f"{key}_{fid}"
            seen.add(key)
            item[key] = extract_custom_value(cf)


def build_field_map(cf_raw: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    """Map custom field id to metadata {name,type}."""
    return {f.get("id"): {"name": f.get("name"), "type": f.get("type") or f.get("dataType")} for f in cf_raw if f.get("id")}


# ------------ GHL data pulls ------------
def fetch_custom_fields_raw(model: str) -> List[Dict[str, Any]]:
    """Fetch raw custom field metadata for a given model (contact/opportunity)."""
    resp = session.get(f"{BASE}/locations/{GHL_LOCATION_ID}/customFields", params={"model": model}, timeout=30)
    resp.raise_for_status()
    return resp.json().get("customFields") or []


def fetch_contacts() -> List[Dict[str, Any]]:
    """Fetch all contacts for the location and flatten attributions."""
    contacts = fetch_paginated(f"{BASE}/contacts/", {"locationId": GHL_LOCATION_ID, "limit": 100}, "contacts")
    flatten_attributions(contacts)
    return contacts


def fetch_pipelines() -> Tuple[Dict[str, str], Dict[str, Dict[str, str]]]:
    """Fetch pipelines and stage metadata, returning lookup maps."""
    resp = session.get(f"{BASE}/opportunities/pipelines/", params={"locationId": GHL_LOCATION_ID}, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    pipeline_map: Dict[str, str] = {}
    stage_map: Dict[str, Dict[str, str]] = {}
    for p in data.get("pipelines") or []:
        pname = p.get("name") or "Unknown Pipeline"
        if p.get("id"):
            pipeline_map[p["id"]] = pname
        for s in p.get("stages") or []:
            sid = s.get("id")
            if sid:
                stage_map[sid] = {"stage_name": s.get("name") or "Unknown Stage", "pipeline_name": pname}
    return pipeline_map, stage_map


def fetch_opportunities() -> List[Dict[str, Any]]:
    """Fetch all opportunities, enrich with pipeline/stage names, and flatten attributions."""
    pipeline_map, stage_map = fetch_pipelines()
    opps = fetch_paginated(
        f"{BASE}/opportunities/search", {"location_id": GHL_LOCATION_ID, "limit": 100}, "opportunities"
    )
    for opp in opps:
        pid = opp.get("pipelineId") or opp.get("pipeline_id")
        sid = opp.get("pipelineStageId") or opp.get("pipeline_stage_id") or opp.get("stageId")
        if pid and pid in pipeline_map:
            opp["pipeline_name"] = pipeline_map[pid]
        if sid and sid in stage_map:
            opp["pipeline_stage_name"] = stage_map[sid]["stage_name"]
            opp["pipeline_stage_pipeline_name"] = stage_map[sid]["pipeline_name"]
    flatten_attributions(opps)
    return opps


def fetch_invoices() -> List[Dict[str, Any]]:
    """Fetch invoices for the location using offset pagination and flatten contact details."""
    def fetch_invoices_offset(limit=100) -> List[Dict[str, Any]]:
        results = []
        offset = 0
        while True:
            params = {"altId": GHL_LOCATION_ID, "altType": "location", "limit": limit, "offset": offset}
            resp = session.get(f"{BASE}/invoices/", params=params, timeout=60)
            resp.raise_for_status()
            payload = resp.json()
            data = payload.get("invoices") or payload.get("data") or []
            results.extend(data)
            if len(data) < limit:
                break
            offset += limit
        return results

    invoices = fetch_invoices_offset()
    inv_df = pd.DataFrame(invoices)
    if "contactDetails" in inv_df.columns:
        contact_parsed = inv_df["contactDetails"].apply(lambda x: x if isinstance(x, dict) else {})
        inv_df["contact_id"] = contact_parsed.apply(lambda d: d.get("id"))
        inv_df["contact_name"] = contact_parsed.apply(lambda d: d.get("name"))
        inv_df["contact_email"] = contact_parsed.apply(lambda d: d.get("email"))
        inv_df["contact_phone"] = contact_parsed.apply(lambda d: d.get("phone"))
        invoices = inv_df.to_dict(orient="records")
    log(f"Total invoices: {len(invoices)}")
    return invoices


def get_paid_items(invoices_df: pd.DataFrame, opps_df: pd.DataFrame):

    inv_df = invoices_df.copy()
    paid = inv_df[inv_df["status"].str.contains('paid', case=False, na=False)].copy()
    items_rows = []
    for _, row in paid.iterrows():
        contact_id = row.get('contact_id')
        items = row.get('invoiceItems') or row.get('items')
        # parse if string
        if isinstance(items, str):
            try:
                items = json.loads(items)
            except Exception as e:
                print(f"Skipping parse error: {e}")
                continue
        if not isinstance(items, list):
            continue
        for item in items:
            rec = {'invoice_id': row.get('_id'), 'contact_id': contact_id}
            if isinstance(item, dict):
                rec.update(item)
            else:
                rec['item'] = item
            items_rows.append(rec)
    paid_items_df = pd.DataFrame(items_rows)
    paid_items_df = paid_items_df[['invoice_id', 'contact_id', '_id', 'currency', 'name', 'qty', 'amount', 'productId']]
    paid_items_df["Offer"] = paid_items_df["name"].apply(lambda x: x.split("(")[0].strip().split(":")[0].strip().split("- ")[0].strip())

    paid_items_df = paid_items_df.merge(opps_df, left_on = "contact_id", right_on="contactId", how="left", suffixes=("", "_ct"))

    return paid_items_df




# ------------ Meta Ads ------------
def fetch_meta_ads():
    """Fetch Meta ads insights (ad level) in monthly chunks from 2025-01-01 onward, if credentials provided."""
    if not META_ACCESS_TOKEN or not META_AD_ACCOUNT_ID:
        return []
    base = f"https://graph.facebook.com/{META_API_VERSION}"
    fields = [
        "date_start",
        "date_stop",
        "account_id",
        "account_name",
        "campaign_id",
        "campaign_name",
        "adset_id",
        "adset_name",
        "ad_id",
        "ad_name",
        "impressions",
        "clicks",
        "spend",
        "cpc",
        "cpm",
        "ctr",
        "objective",
        "buying_type",
        "actions",
        "action_values",
    ]

    def month_ranges(start: dt.datetime, end: dt.datetime):
        cur = start
        while cur < end:
            next_month = (cur.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
            until = min(next_month - dt.timedelta(days=1), end)
            yield cur.date().isoformat(), until.date().isoformat()
            cur = next_month

    def fetch_chunk(since: str, until: str):
        url = f"{base}/act_{META_AD_ACCOUNT_ID}/insights"
        params = {
            "fields": ",".join(fields),
            "level": "ad",
            "time_range": json.dumps({"since": since, "until": until}),
            "time_increment": 1,
            "limit": 500,
            "access_token": META_ACCESS_TOKEN,
        }
        all_rows = []
        next_url = url
        next_params = params
        while next_url:
            resp = requests.get(next_url, params=next_params, timeout=60)
            if not resp.ok:
                log(f"Meta chunk {since}->{until} failed: {resp.status_code} {resp.text}", level="ERROR")
                break
            data = resp.json()
            all_rows.extend(data.get("data") or [])
            log(f"Meta chunk {since}->{until}: +{len(data.get('data') or [])} rows (total {len(all_rows)})")
            paging = data.get("paging") or {}
            next_url = paging.get("next")
            next_params = None
        return all_rows

    start_date = dt.datetime(2025, 1, 1)
    end_date = dt.datetime.utcnow()
    all_rows = []
    for since, until in month_ranges(start_date, end_date):
        chunk = fetch_chunk(since, until)
        all_rows.extend(chunk)
    log(f"Total meta rows fetched: {len(all_rows)}")
    return all_rows


# ------------ Enhancement logic ------------
def build_enhanced_opps(opps: List[Dict[str, Any]], contacts_df: pd.DataFrame, invoices_df: pd.DataFrame) -> pd.DataFrame:
    """Join opps to contact fields and add paid invoice sums per contact."""
    opps_df = pd.DataFrame(opps)
    # prepare contacts: keep unique cols, drop duplicates except source (kept as contact_source)
    contacts_merge = contacts_df.copy()
    if "source" in contacts_merge.columns:
        contacts_merge["contact_source"] = contacts_merge["source"]
    drop_dupes = [c for c in contacts_merge.columns if c in opps_df.columns and c not in ["id", "contact_source"]]
    contacts_merge = contacts_merge.drop(columns=drop_dupes, errors="ignore")
    contacts_merge = contacts_merge.rename(columns={"id": "contactId"})
    merged = opps_df.merge(contacts_merge, on="contactId", how="left", suffixes=("", "_ct"))
    # invoice paid sums per contact_id (status contains 'paid')
    if not invoices_df.empty and "contact_id" in invoices_df.columns:
        invoices_df = invoices_df.copy()
        # print(invoices_df)  # Testing
        invoices_df["status_str"] = invoices_df["status"].astype(str).str.lower() if "status" in invoices_df else ""
        paid = invoices_df[invoices_df["status_str"].str.contains("paid", na=False)].copy()
        paid.loc[:, "amount_num"] = pd.to_numeric(paid["amountPaid"], errors="coerce") if "amountPaid" in paid else 0
        agg = paid.groupby("contact_id", as_index=False)["amount_num"].sum().rename(columns={"amount_num": "invoice_paid_total"})
        merged = merged.merge(agg, left_on="contactId", right_on="contact_id", how="left")
        merged = merged.drop(columns=["contact_id"])
        merged["Has_Paid_Invoice"] = np.where(merged["invoice_paid_total"] > 0, 1, 0)
        log(f"Enhanced opps with invoice totals; paid invoices grouped for {len(agg)} contacts")
    else:
        log("Skipping invoice enrichment: no invoices or missing contact_id column", level="ERROR")
    # time-to-close: 1st_invoice_paid_date minus createdAt
    if "createdAt" in merged.columns and "1st_invoice_paid_date" in merged.columns:
        created = pd.to_datetime(merged["createdAt"], errors="coerce", utc=True)
        paid = pd.to_datetime(merged["1st_invoice_paid_date"], errors="coerce", utc=True)
        merged["time_to_close_days"] = (paid - created).dt.days
        log("Computed time_to_close_days from 1st_invoice_paid_date and createdAt")
    else:
        log("Skipping time_to_close_days: missing createdAt or 1st_invoice_paid_date", level="ERROR")
    return merged


# ------------ BigQuery load ------------
def bq_client():
    """Return a BigQuery client using the provided service account file."""
    creds = service_account.Credentials.from_service_account_file(BIGQUERY_CREDENTIALS_FILE)
    return bigquery.Client(credentials=creds, project=creds.project_id)


def load_df_to_bq(df: pd.DataFrame, table_name: str):
    """Load a DataFrame into BigQuery with autodetect schema; truncate existing table."""
    if df.empty:
        log(f"Skipping {table_name}: empty DataFrame")
        return
    client = bq_client()
    table_id = f"{client.project}.{BIGQUERY_DATASET}.{table_name}"
    job_config = bigquery.LoadJobConfig(autodetect=True, write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE)
    job = client.load_table_from_dataframe(df, table_id, job_config=job_config)
    job.result()
    log(f"Loaded {len(df)} rows into {table_id}")


# Override extract_payout_notes with resilient parsing (handles real/newline sequences)
def fetch_contact_notes(contact_ids: List[str]) -> List[Dict[str, Any]]:
    """Fetch notes for each contact ID; returns list of note records with contact_id."""
    rows = []
    for cid in contact_ids:
        url = f"{BASE}/contacts/{cid}/notes"
        resp = session.get(url, timeout=30)
        if not resp.ok:
            log(f"Notes fetch failed for contact {cid}: {resp.status_code} {resp.text}", level="ERROR")
            continue
        payload = resp.json()
        notes = payload.get("notes") or payload.get("data") or []
        for n in notes:
            rec = {"contact_id": cid}
            if isinstance(n, dict):
                rec.update(n)
            else:
                rec["note"] = n
            rows.append(rec)
    log(f"Total notes fetched: {len(rows)}")
    return rows


def extract_payout_notes(notes: List[Dict[str, Any]]) -> pd.DataFrame:
    """Filter notes matching payout pattern and extract owner/amount/payout/date."""
    pattern_str = re.compile(r'\{"Owner":\s*"(?P<owner>[^\"]+)"\n\n"Amount":\s*"(?P<amount>[^\"]+)"\n\n"Payout amount":\s*"(?P<payout>[^\"]+)"\n\n"Date":\s*"(?P<date>[^\"]+)"\}')
    pattern = re.compile(pattern_str)
    rows = []
    for n in notes:
        body = n.get("bodyText")
        if not isinstance(body, str):
            continue
        normalized = body.replace("\\n", "\n")
        m = pattern.search(normalized)
        if not m:
            continue
        rows.append(
            {
                "contact_id": n.get("contact_id"),
                "note_id": n.get("id"),
                "owner": m.group("owner"),
                "amount": m.group("amount"),
                "payout_amount": m.group("payout"),
                "date": m.group("date"),
            }
        )
    log(f"Payout notes extracted: {len(rows)}")
    return pd.DataFrame(rows)


def main():
    try:
        log("Pipeline start")
        contacts = fetch_contacts()
        opps = fetch_opportunities()
        invoices = fetch_invoices()
        ads = fetch_meta_ads()
        # ads = [] # For Testing
        contact_cf_raw = fetch_custom_fields_raw("contact")
        opp_cf_raw = fetch_custom_fields_raw("opportunity")
        contact_cf_map = build_field_map(contact_cf_raw)
        opp_cf_map = build_field_map(opp_cf_raw)
        apply_custom_fields(contacts, contact_cf_map)
        apply_custom_fields(opps, opp_cf_map)

        now = pd.Timestamp.utcnow().isoformat()

        contacts_df = sanitize_for_bq(pd.DataFrame(contacts))

        contacts_cols = ['id', 'contactName', 'companyName', 'type', 'source', 'assignedTo', 'city', 'state', 'postalCode', 'dateAdded', 
                         'dateUpdated', 'tags', 'attributions', 'customFields', 'utm_source', 'utm_medium', 'utm_campaign', 'utm_content', 
                         'utm_term', 'utmAdId', 'utm_id', 'utmKeyword', 'utmSessionSource', 'ad_id', 
                         'what_is_your_previous_experience_like_with_other_marketing_agencies___if_any', 'what_is_your_current_monthly_revenue', 
                         'campaign_name', 'ad_name', 'offer__campaign', 'engagement__medium', 'partner__content', '1_call_booked_date', 
                         'we_specialize_in_full_funnel_d2c_acquisition_and_retention___so_i_can_come_into_our_call_as_prepared_as_possible__can_you_let_me_know_where_you_re_struggling_the_most', 
                         'what_are_the_main_platforms_you_currently_see_the_majority_of_your_revenue_come_through', 
                         'how_much_are_you_currently_spending_on_advertising', 'how_much_is_your_currently_monthly_revenue', 
                         'what_is_your_current_monthly_revenue_in_usd', 'entry__appointment_booked', 
                         'where_did_you_hear_about_us___just_curious', 'what_have_you_done_for_blogging__thus_far', 'prices__c', 
                         'services_selected__c', 'last_known_stage', 'entry__new_lead', 'exit__new_lead', 'entry__engaged___qualifying', 
                         'exit__engaged___qualifying', 'entry__long_term_nurture', 'exit__long_term_nurture', 'entry__no_show___reschedule', 
                         'exit__no_show___reschedule', 'entry__2nd__call', 'appointments_counter', 'contract_signed_date', 
                         '1st_invoice_paid_date', 'closer', 'entry__contract_build', 'entry__onboarding_initiated', 
                         'entry__contract_signed___invoice_sent', 'exit__contract_signed___invoice_sent', 'exit__contract_build', 
                         'what_is_your_current_biggest_manufacturing_or_supply_chain_challenge', 'annual_purchasing__last_12_months', 
                         'ordering_trajectory', 'single_dropdown_84rg', 'what_best_describes_your_current_product_status', 
                         'how_big_is_your_current_team', 'single_dropdown_what_are_your_current_monthly_revenues__or_projected_if_pre_revenue', 
                         'are_you_currently_raising_capital_or_planning_to_in_the_next_6_months', 
                         'what_do_you_current_marketing_efforts_consist_of']

        contacts_df = contacts_df[[col for col in contacts_df.columns if col in contacts_cols]]

        opps_df = sanitize_for_bq(pd.DataFrame(opps))
        opps_df = opps_df[opps_df["pipeline_name"] == "1. Sales Pipeline"]

        opps_cols = ['id', 'monetaryValue', 'assignedTo', 'status', 'source', 'lastStatusChangeAt', 'lastStageChangeAt', 'createdAt', 
                     'updatedAt', 'contactId', 'customFields', 'attributions', 'pipeline_name', 'pipeline_stage_name', 'utm_source',
                     'utm_medium', 'utm_campaign', 'utm_content', 'utm_term', 'utmAdId', 'utm_id', 'utmKeyword', 'utmSessionSource', 
                     'service_duration_term', 'selected_services', 'opp___month_of_service', 'opp___invoices_paid__all']
        
        opps_df = opps_df[[col for col in opps_df.columns if col in opps_cols]]

        invoices_df = sanitize_for_bq(pd.DataFrame(invoices))

        ads_df = sanitize_for_bq(pd.DataFrame(ads))

        contact_ids = opps_df["contactId"].dropna().unique().tolist() if not opps_df.empty else []
        contact_ids = ["OGQ4xLBTbskFYEgH8AU8"] # For Testing
        notes = fetch_contact_notes(contact_ids)
        payout_df = sanitize_for_bq(extract_payout_notes(notes))

        enhanced_opps_df = sanitize_for_bq(build_enhanced_opps(opps_df, contacts_df, invoices_df))

        paid_items_df = get_paid_items(invoices_df, enhanced_opps_df)

        for df in [contacts_df, opps_df, invoices_df, ads_df, payout_df, enhanced_opps_df, paid_items_df]:
            if not df.empty:
                df["ingestion_time"] = now

        contacts_df.to_csv("contacts.csv", index=False)
        opps_df.to_csv("raw_opportunities.csv", index=False)
        enhanced_opps_df.to_csv("opportunities.csv", index=False)
        invoices_df.to_csv("ghl_invoices.csv", index=False)
        paid_items_df.to_csv('ghl_invoice_items_paid.csv', index=False)
        payout_df.to_csv("commissions.csv", index=False)
        ads_df.to_csv("meta_ads.csv", index=False)

        load_df_to_bq(contacts_df, "contacts")
        load_df_to_bq(enhanced_opps_df, "opportunities")
        load_df_to_bq(invoices_df, "invoices")
        load_df_to_bq(paid_items_df, "paid_items")
        load_df_to_bq(payout_df, "commissions")
        load_df_to_bq(ads_df, "meta_ads")

        log("Pipeline finished successfully")
    except Exception as exc:
        log(f"Pipeline failed: {exc}", level="ERROR")
        raise
if __name__ == "__main__":
    main()
