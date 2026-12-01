"""Single-file SCR representation pipeline, generated from scr_features.

This file contains the SQL adapter, encoder, geometry, evaluation, demo,
I/O and Athena functions used by notebooks/full_scr_experiment.ipynb.
Edit the modular sources and run tools/build_single_file.py to refresh it.
"""
from __future__ import annotations


# ==================== sql.py ====================

"""Render a fail-closed Athena extract over certified source adapters."""


import json
import re
from pathlib import Path
from datetime import datetime

IDENT = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*$")
MONTH = re.compile(r"^\d{4}-\d{2}$")
PARTITION = re.compile(r"^\d{8}$")
DEFAULT_SCR_SOURCE = {
    "table": "db_corp_dadoscadastrais_gerirriscobacen_sor_01.risco_bacen_scr_ii",
    "person_id": "cod_idef_pess",
    "reference_month": "txt_ano_mes_risc_bace",
    "partition": "anomesdia",
    "acquisition": "cod_apla_risc_bace",
    "protocol": "cod_prco_risc_bace",
    "consultation_raw": "dat_hor_cslt_risc_bace",
    "record_key": "cod_chav_risc_bace",
    "modality": "cod_moda_cred_risc_bace",
    "origin": "cod_orig_risc_bace",
    "institution": "cod_inst_finn_risc_bace",
    "balance_current": "vlr_totl_cred_vncr_risc",
    "balance_overdue": "vlr_totl_cred_vncd_risc",
}


def _ident(value: str, *, qualified: bool = False) -> str:
    if not isinstance(value, str) or "REPLACE" in value:
        raise ValueError(f"Unconfigured SQL identifier: {value!r}")
    parts = value.split(".") if qualified else [value]
    if len(parts) > 2 or not all(IDENT.fullmatch(part) for part in parts):
        raise ValueError(f"Unsafe SQL identifier: {value!r}")
    return ".".join(f'"{part}"' for part in parts)


def _col(adapter: dict, key: str, alias: str) -> str:
    return f"{alias}.{_ident(adapter[key])}"


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as stream:
        cfg = json.load(stream)
    mode = cfg.get("source_mode", "certified_ledger")
    if mode not in {"assumed_consultation", "certified_ledger"}:
        raise ValueError("Unknown source_mode")
    cfg.setdefault("scr_source", DEFAULT_SCR_SOURCE.copy())
    adapters = {
        "spine": ("table", "application_id", "person_id", "application_time", "product", "split", "target", "target_provenance", "customer_status"),
        "scr_source": tuple(DEFAULT_SCR_SOURCE),
    }
    if mode == "certified_ledger":
        required = ("snapshot_ledger_complete", "authorization_ledger_complete", "source_snapshot_join_audited")
        for key in required:
            if cfg.get("certification", {}).get(key) is not True:
                raise ValueError(f"Certification gate not attested: {key}")
        adapters.update({
            "snapshot": ("table", "person_id", "reference_month", "event_id", "available_at", "replaced_at", "status", "partition", "acquisition", "protocol", "consultation_raw"),
            "authorization": ("table", "person_id", "valid_from", "valid_to", "permitted_use"),
        })
    for adapter, keys in adapters.items():
        for key in keys:
            _ident(cfg[adapter][key], qualified=key == "table")
    months = cfg["application_months"]
    if len(months) != 8 or len(set(months)) != 8 or months != sorted(months) or not all(MONTH.fullmatch(x) for x in months):
        raise ValueError("application_months must contain eight distinct ordered YYYY-MM values")
    parts = cfg["source_partitions"]
    if not parts or not all(isinstance(x, str) and PARTITION.fullmatch(x) for x in parts):
        raise ValueError("source_partitions must be verified YYYYMMDD strings")
    if not isinstance(cfg["source_origin"], str) or not re.fullmatch(r"[A-Za-z0-9_]+", cfg["source_origin"]) or "REPLACE" in cfg["source_origin"]:
        raise ValueError("source_origin must be a verified single code")
    if not 1 <= cfg["minimum_history_months"] <= cfg["history_months"] <= 60:
        raise ValueError("Invalid history window")
    return cfg


def _bucket_predicate(spine: dict, bucket_count: int, bucket_index: int) -> str:
    if not 1 <= bucket_count <= 4096 or not 0 <= bucket_index < bucket_count:
        raise ValueError("Invalid application hash bucket")
    if bucket_count == 1:
        return ""
    application_id = _col(spine, "application_id", "p")
    return (f"\n   AND MOD(FROM_BASE(SUBSTR(TO_HEX(MD5(TO_UTF8(CAST({application_id} AS VARCHAR)))), 1, 8), 16), "
            f"{bucket_count}) = {bucket_index}")


def _partitioned_bucket_clause(count: int) -> str:
    if count == 0:
        return ""
    if not 1 <= count <= 100:
        raise ValueError("Athena partitioned UNLOAD supports at most 100 configured buckets")
    return (",\n       MOD(FROM_BASE(SUBSTR(TO_HEX(MD5(TO_UTF8(p.application_id))), 1, 8), 16), "
            f"{count}) bucket")


def _unload(select: str, output_s3: str, partitioned_buckets: int) -> str:
    properties = "format = 'PARQUET', compression = 'SNAPPY'"
    if partitioned_buckets:
        properties += ", partitioned_by = ARRAY['bucket']"
    return f"UNLOAD ({select})\nTO '{output_s3}'\nWITH ({properties})"


def render_sql(cfg: dict, month: str, output_s3: str,
               bucket_count: int = 1, bucket_index: int = 0,
               partitioned_buckets: int = 0) -> str:
    if month not in cfg["application_months"]:
        raise ValueError("Month is outside the configured eight-month population")
    if not re.fullmatch(r"s3://[A-Za-z0-9._-]+/[A-Za-z0-9/_=.+-]+/", output_s3):
        raise ValueError("Use a fresh, explicit S3 output prefix ending in /")
    if partitioned_buckets and (bucket_count != 1 or bucket_index != 0):
        raise ValueError("Use either a single filtered bucket or partitioned output")
    bucket_filter = _bucket_predicate(cfg["spine"], bucket_count, bucket_index)
    bucket_select = _partitioned_bucket_clause(partitioned_buckets)
    if cfg.get("source_mode") == "assumed_consultation":
        return _render_assumed_sql(cfg, month, output_s3, bucket_filter=bucket_filter,
                                   partitioned_buckets=partitioned_buckets)
    s, v, a = (cfg[x] for x in ("spine", "snapshot", "authorization"))
    source = cfg.get("scr_source", DEFAULT_SCR_SOURCE)
    sc = lambda key: _col(s, key, "p")
    vc = lambda key: _col(v, key, "v")
    ac = lambda key: _col(a, key, "a")
    src = lambda key: _col(source, key, "src")
    partitions = ", ".join(f"'{x}'" for x in cfg["source_partitions"])
    expected_split = "TRAIN" if cfg["application_months"].index(month) < 5 else "OOT"
    consultation_ts = (
        f"COALESCE(TRY(DATE_PARSE(CAST({vc('consultation_raw')} AS VARCHAR), '%Y-%m-%d %H:%i:%s')), "
        f"TRY(DATE_PARSE(CAST({vc('consultation_raw')} AS VARCHAR), '%d.%m.%Y%H:%i:%s')), "
        f"TRY(DATE_PARSE(CAST({vc('consultation_raw')} AS VARCHAR), '%d.%m.%Y %H:%i:%s')))"
    )
    # Source columns below were observed in Stage 0.1; snapshot and authorization
    # columns are intentionally configured, never guessed.
    select = f"""
WITH spine_base AS (
 SELECT CAST({sc('application_id')} AS VARCHAR) application_id,
        CAST({sc('person_id')} AS VARCHAR) person_id,
        CAST({sc('application_time')} AS TIMESTAMP) application_time,
        CAST({sc('product')} AS VARCHAR) product,
        CAST({sc('split')} AS VARCHAR) split,
        {sc('target')} target_value,
        CAST({sc('target_provenance')} AS VARCHAR) target_provenance,
        CAST({sc('customer_status')} AS VARCHAR) customer_status,
        '{expected_split}' expected_split
 FROM {_ident(s['table'], qualified=True)} p
 WHERE CAST({sc('application_time')} AS DATE) >= DATE '{month}-01'
   AND CAST({sc('application_time')} AS DATE) < DATE_ADD('month', 1, DATE '{month}-01'){bucket_filter}
), spine AS (
 SELECT *, COUNT(*) OVER (PARTITION BY application_id, product) spine_duplicate_count
 FROM spine_base
), auth_rollup AS (
 SELECT p.application_id, p.product,
        COUNT({ac('person_id')}) auth_intervals,
        COUNT_IF({ac('permitted_use')} = TRUE) permitted_intervals
 FROM spine p LEFT JOIN {_ident(a['table'], qualified=True)} a
   ON p.person_id = CAST({ac('person_id')} AS VARCHAR)
  AND CAST({ac('valid_from')} AS TIMESTAMP) <= p.application_time
  AND ({ac('valid_to')} IS NULL OR CAST({ac('valid_to')} AS TIMESTAMP) > p.application_time)
 GROUP BY p.application_id, p.product
), eligible_spine AS (
 SELECT p.* FROM spine p JOIN auth_rollup a
 ON p.application_id = a.application_id AND p.product = a.product
 WHERE a.auth_intervals = 1 AND a.permitted_intervals = 1
), candidates AS (
 SELECT p.application_id, p.product,
        CAST({vc('event_id')} AS VARCHAR) event_id,
        CAST({vc('reference_month')} AS VARCHAR) scr_ref_month,
        CAST({vc('available_at')} AS TIMESTAMP) available_at,
        CAST({vc('replaced_at')} AS TIMESTAMP) replaced_at,
        CAST({vc('status')} AS VARCHAR) snapshot_status,
        CAST({vc('partition')} AS VARCHAR) source_partition,
        CAST({vc('acquisition')} AS VARCHAR) acquisition,
        CAST({vc('protocol')} AS VARCHAR) protocol,
        CAST({vc('consultation_raw')} AS VARCHAR) consultation_raw
 FROM eligible_spine p JOIN {_ident(v['table'], qualified=True)} v
   ON p.person_id = CAST({vc('person_id')} AS VARCHAR)
  AND CAST({vc('available_at')} AS TIMESTAMP) < p.application_time
  AND ({vc('replaced_at')} IS NULL OR CAST({vc('replaced_at')} AS TIMESTAMP) > p.application_time)
  AND CAST(TRY(DATE_PARSE(CAST({vc('reference_month')} AS VARCHAR), '%Y%m')) AS DATE)
      >= DATE_ADD('month', -{cfg['history_months']}, DATE_TRUNC('month', p.application_time))
  AND CAST(TRY(DATE_PARSE(CAST({vc('reference_month')} AS VARCHAR), '%Y%m')) AS DATE)
      < DATE_TRUNC('month', p.application_time)
  AND {consultation_ts} <= CAST({vc('available_at')} AS TIMESTAMP)
  AND {consultation_ts} < p.application_time
 WHERE CAST({vc('partition')} AS VARCHAR) IN ({partitions})
   AND {vc('status')} IN ('REPORT', 'NO_REPORT', 'NO_EXPOSURE')
), ranked AS (
 SELECT c.*,
        ROW_NUMBER() OVER (PARTITION BY application_id, product, scr_ref_month
                           ORDER BY available_at DESC, event_id DESC) version_rank,
        COUNT(*) OVER (PARTITION BY application_id, product, scr_ref_month, available_at) same_time_events
 FROM candidates c
), selected AS (
 SELECT * FROM ranked WHERE version_rank = 1
), coverage AS (
 SELECT application_id, product,
        COUNT_IF(snapshot_status = 'REPORT') report_months,
        COUNT_IF(snapshot_status = 'NO_REPORT') no_report_months,
        COUNT_IF(snapshot_status = 'NO_EXPOSURE') no_exposure_months,
        MAX(same_time_events) max_same_time_events
 FROM selected GROUP BY application_id, product
), source_rows AS (
 SELECT CAST({src('person_id')} AS VARCHAR) person_id,
        CAST({src('reference_month')} AS VARCHAR) scr_ref_month,
        CAST({src('partition')} AS VARCHAR) source_partition,
        CAST({src('acquisition')} AS VARCHAR) acquisition,
        CAST({src('protocol')} AS VARCHAR) protocol,
        CAST({src('consultation_raw')} AS VARCHAR) consultation_raw,
        CAST({src('record_key')} AS VARCHAR) record_key,
        CAST({src('modality')} AS VARCHAR) modality,
        CAST({src('origin')} AS VARCHAR) origin,
        CAST({src('institution')} AS VARCHAR) institution,
        CAST({src('balance_current')} AS DOUBLE) balance_current,
        CAST({src('balance_overdue')} AS DOUBLE) balance_overdue
 FROM {_ident(source['table'], qualified=True)} src
 WHERE CAST({src('partition')} AS VARCHAR) IN ({partitions})
   AND CAST({src('origin')} AS VARCHAR) = '{cfg['source_origin']}'
   AND CAST({src('person_id')} AS VARCHAR) IN (SELECT DISTINCT person_id FROM eligible_spine)
), app_coverage AS (
 SELECT p.*, a.auth_intervals, a.permitted_intervals,
        COALESCE(c.report_months, 0) report_months,
        COALESCE(c.no_report_months, 0) no_report_months,
        COALESCE(c.no_exposure_months, 0) no_exposure_months,
        CASE WHEN a.auth_intervals > 1 THEN 'AMBIGUOUS_AUTHORIZATION'
             WHEN a.auth_intervals = 0 OR a.permitted_intervals = 0 THEN 'NO_AUTHORIZATION'
             WHEN c.max_same_time_events > 1 THEN 'AMBIGUOUS_VERSION'
             WHEN c.report_months >= {cfg['minimum_history_months']} THEN 'USABLE'
             WHEN c.report_months > 0 THEN 'INSUFFICIENT_HISTORY'
             WHEN c.no_exposure_months > 0 THEN 'NO_EXPOSURE'
             WHEN c.no_report_months > 0 THEN 'NO_REPORT'
             ELSE 'UNKNOWN_AVAILABILITY' END coverage_status
 FROM spine p JOIN auth_rollup a
   ON p.application_id = a.application_id AND p.product = a.product
 LEFT JOIN coverage c
   ON p.application_id = c.application_id AND p.product = c.product
)
SELECT p.application_id, p.person_id, p.application_time, p.product, p.split,
       p.expected_split, p.spine_duplicate_count,
       'CERTIFIED_LEDGER' pit_basis,
       CASE WHEN p.auth_intervals = 1 AND p.permitted_intervals = 1 THEN 'AUTHORIZED'
            WHEN p.auth_intervals = 0 OR p.permitted_intervals = 0 THEN 'NO_AUTHORIZATION'
            ELSE 'AMBIGUOUS' END authorization_status,
       p.target_value, p.target_provenance, p.customer_status, p.coverage_status,
       p.report_months, p.no_report_months, p.no_exposure_months,
       s.event_id, s.scr_ref_month, s.available_at, s.replaced_at,
       s.snapshot_status, s.source_partition, s.acquisition, s.protocol,
       s.consultation_raw, r.record_key, r.modality, r.origin, r.institution,
       r.balance_current, r.balance_overdue{bucket_select}
FROM app_coverage p
LEFT JOIN selected s
  ON p.application_id = s.application_id AND p.product = s.product
LEFT JOIN source_rows r
  ON s.snapshot_status = 'REPORT'
 AND p.person_id = r.person_id AND s.scr_ref_month = r.scr_ref_month
 AND s.source_partition = r.source_partition
 AND s.acquisition = r.acquisition AND s.protocol = r.protocol
 AND s.consultation_raw = r.consultation_raw
""".strip()
    return _unload(select, output_s3, partitioned_buckets)


def render_fit_sql(cfg: dict, anchor: str, earliest_application: str,
                   output_s3: str, sample_mod: int = 1000) -> str:
    """Build an unlabeled pre-cutoff SCR corpus without future applicant membership."""
    if cfg.get("source_mode") != "assumed_consultation":
        raise ValueError("Direct SCR fit extraction currently supports assumed_consultation mode")
    try:
        anchor_time = datetime.fromisoformat(anchor)
        first_time = datetime.fromisoformat(earliest_application)
    except ValueError as exc:
        raise ValueError("Use ISO local timestamps for anchor and earliest application") from exc
    if not anchor_time < first_time:
        raise ValueError("Fit anchor must be strictly before earliest application")
    if not 1 <= sample_mod <= 100000:
        raise ValueError("sample_mod outside supported range")
    if not re.fullmatch(r"s3://[A-Za-z0-9._-]+/[A-Za-z0-9/_=.+-]+/", output_s3):
        raise ValueError("Use a fresh, explicit S3 output prefix ending in /")
    return _render_assumed_sql(cfg, cfg["application_months"][0], output_s3,
                               fit_anchor=anchor_time.strftime("%Y-%m-%d %H:%M:%S"),
                               sample_mod=sample_mod)


def render_anchor_sql(cfg: dict, month: str, offset_months: int, fit_cutoff: str,
                      output_s3: str, bucket_count: int = 1,
                      bucket_index: int = 0, partitioned_buckets: int = 0) -> str:
    """Re-extract earlier as-of states of the original application audience."""
    if cfg.get("source_mode") != "assumed_consultation":
        raise ValueError("Anchor extraction currently supports assumed_consultation mode")
    if month not in cfg["application_months"] or not 1 <= offset_months <= cfg["history_months"]:
        raise ValueError("Invalid original month or anchor offset")
    try:
        cutoff = datetime.fromisoformat(fit_cutoff).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError as exc:
        raise ValueError("Use an ISO fit cutoff") from exc
    if not re.fullmatch(r"s3://[A-Za-z0-9._-]+/[A-Za-z0-9/_=.+-]+/", output_s3):
        raise ValueError("Use a fresh, explicit S3 output prefix ending in /")
    if partitioned_buckets and (bucket_count != 1 or bucket_index != 0):
        raise ValueError("Use either a single filtered bucket or partitioned output")
    bucket_filter = _bucket_predicate(cfg["spine"], bucket_count, bucket_index)
    return _render_assumed_sql(cfg, month, output_s3, anchor_offset=offset_months,
                               anchor_fit_cutoff=cutoff, bucket_filter=bucket_filter,
                               partitioned_buckets=partitioned_buckets)


def _render_assumed_sql(cfg: dict, month: str, output_s3: str,
                        fit_anchor: str | None = None, sample_mod: int = 1000,
                        anchor_offset: int | None = None,
                        anchor_fit_cutoff: str | None = None,
                        bucket_filter: str = "", partitioned_buckets: int = 0) -> str:
    """Development adapter using only Stage 0.1 observed physical columns.

    Assumption: consultation time is the first bank-usable time for the retained
    detailed record. No authorization or replacement history is asserted here.
    """
    s = cfg["spine"]
    source = cfg.get("scr_source", DEFAULT_SCR_SOURCE)
    sc = lambda key: _col(s, key, "p")
    src = lambda key: _col(source, key, "src")
    partitions = ", ".join(f"'{x}'" for x in cfg["source_partitions"])
    bucket_select = _partitioned_bucket_clause(partitioned_buckets)
    expected_split = "TRAIN" if cfg["application_months"].index(month) < 5 else "OOT"
    if anchor_offset is not None:
        anchor_expr = f"DATE_ADD('month', -{anchor_offset}, CAST({sc('application_time')} AS TIMESTAMP))"
        spine_sql = f"""
 SELECT CONCAT(CAST({sc('application_id')} AS VARCHAR), '__anchor_{anchor_offset}') application_id,
        CAST({sc('application_id')} AS VARCHAR) parent_application_id,
        CAST({sc('person_id')} AS VARCHAR) person_id,
        {anchor_expr} application_time,
        {anchor_expr} anchor_time,
        CAST({sc('product')} AS VARCHAR) product,
        CAST({sc('split')} AS VARCHAR) split,
        CAST(NULL AS DOUBLE) target_value,
        'UNLABELED' target_provenance,
        CAST({sc('customer_status')} AS VARCHAR) customer_status,
        '{expected_split}' expected_split
 FROM {_ident(s['table'], qualified=True)} p
 WHERE CAST({sc('application_time')} AS DATE) >= DATE '{month}-01'
   AND CAST({sc('application_time')} AS DATE) < DATE_ADD('month', 1, DATE '{month}-01'){bucket_filter}
   AND {anchor_expr} > TIMESTAMP '{anchor_fit_cutoff}'
"""
    elif fit_anchor is None:
        spine_sql = f"""
 SELECT CAST({sc('application_id')} AS VARCHAR) application_id,
        CAST(NULL AS VARCHAR) parent_application_id,
        CAST({sc('person_id')} AS VARCHAR) person_id,
        CAST({sc('application_time')} AS TIMESTAMP) application_time,
        CAST(NULL AS TIMESTAMP) anchor_time,
        CAST({sc('product')} AS VARCHAR) product,
        CAST({sc('split')} AS VARCHAR) split,
        {sc('target')} target_value,
        CAST({sc('target_provenance')} AS VARCHAR) target_provenance,
        CAST({sc('customer_status')} AS VARCHAR) customer_status,
        '{expected_split}' expected_split
 FROM {_ident(s['table'], qualified=True)} p
 WHERE CAST({sc('application_time')} AS DATE) >= DATE '{month}-01'
   AND CAST({sc('application_time')} AS DATE) < DATE_ADD('month', 1, DATE '{month}-01'){bucket_filter}
"""
    else:
        parse_consult = f"""COALESCE(
          TRY(DATE_PARSE(CAST({src('consultation_raw')} AS VARCHAR), '%Y-%m-%d %H:%i:%s')),
          TRY(DATE_PARSE(CAST({src('consultation_raw')} AS VARCHAR), '%d.%m.%Y%H:%i:%s')),
          TRY(DATE_PARSE(CAST({src('consultation_raw')} AS VARCHAR), '%d.%m.%Y %H:%i:%s')))"""
        spine_sql = f"""
 SELECT CONCAT('FIT_', TO_HEX(MD5(TO_UTF8(CAST({src('person_id')} AS VARCHAR))))) application_id,
        CAST(NULL AS VARCHAR) parent_application_id,
        CAST({src('person_id')} AS VARCHAR) person_id,
        TIMESTAMP '{fit_anchor}' application_time,
        CAST(NULL AS TIMESTAMP) anchor_time,
        'PRETRAIN' product, 'FIT' split, CAST(NULL AS DOUBLE) target_value,
        'UNLABELED' target_provenance, 'UNKNOWN' customer_status,
        'FIT' expected_split
 FROM {_ident(source['table'], qualified=True)} src
 WHERE CAST({src('partition')} AS VARCHAR) IN ({partitions})
   AND {src('person_id')} IS NOT NULL
   AND {parse_consult} < TIMESTAMP '{fit_anchor}'
   AND MOD(FROM_BASE(SUBSTR(TO_HEX(MD5(TO_UTF8(CAST({src('person_id')} AS VARCHAR)))), 1, 8), 16), {sample_mod}) = 0
 GROUP BY {src('person_id')}
"""
    sql = f"""
WITH spine_base AS (
{spine_sql}
), spine AS (
 SELECT *, COUNT(*) OVER (PARTITION BY application_id, product) spine_duplicate_count
 FROM spine_base
), source_parsed AS (
 SELECT CAST({src('person_id')} AS VARCHAR) person_id,
        CAST({src('reference_month')} AS VARCHAR) scr_ref_month,
        CAST({src('partition')} AS VARCHAR) source_partition,
        CAST({src('acquisition')} AS VARCHAR) acquisition,
        CAST({src('protocol')} AS VARCHAR) protocol,
        CAST({src('consultation_raw')} AS VARCHAR) consultation_raw,
        COALESCE(
          TRY(DATE_PARSE(CAST({src('consultation_raw')} AS VARCHAR), '%Y-%m-%d %H:%i:%s')),
          TRY(DATE_PARSE(CAST({src('consultation_raw')} AS VARCHAR), '%d.%m.%Y%H:%i:%s')),
          TRY(DATE_PARSE(CAST({src('consultation_raw')} AS VARCHAR), '%d.%m.%Y %H:%i:%s'))
        ) consultation_ts,
        CAST({src('record_key')} AS VARCHAR) record_key,
        CAST({src('modality')} AS VARCHAR) modality,
        CAST({src('origin')} AS VARCHAR) origin,
        CAST({src('institution')} AS VARCHAR) institution,
        CAST({src('balance_current')} AS DOUBLE) balance_current,
        CAST({src('balance_overdue')} AS DOUBLE) balance_overdue
 FROM {_ident(source['table'], qualified=True)} src
 WHERE CAST({src('partition')} AS VARCHAR) IN ({partitions})
   AND CAST({src('origin')} AS VARCHAR) = '{cfg['source_origin']}'
   AND CAST({src('person_id')} AS VARCHAR) IN (SELECT DISTINCT person_id FROM spine)
   AND (({src('acquisition')} = 'Consulta Lote'
         AND TRY_CAST({src('protocol')} AS BIGINT) IS NOT NULL)
        OR ({src('acquisition')} = 'Consulta Online'
            AND {src('protocol')} = 'Externo'))
), source_rows AS (
 SELECT * FROM source_parsed
 WHERE consultation_ts IS NOT NULL
   AND TRY(DATE_PARSE(scr_ref_month, '%Y%m')) IS NOT NULL
), snapshots AS (
 SELECT person_id, scr_ref_month, source_partition, acquisition, protocol,
        consultation_raw, consultation_ts available_at,
        TO_HEX(MD5(TO_UTF8(CONCAT(
          person_id, '|', scr_ref_month, '|', source_partition, '|', acquisition,
          '|', protocol, '|', consultation_raw)))) event_id,
        'REPORT' snapshot_status
 FROM source_rows
 GROUP BY person_id, scr_ref_month, source_partition, acquisition,
          protocol, consultation_raw, consultation_ts
), candidates AS (
 SELECT p.application_id, p.product, v.*
 FROM spine p JOIN snapshots v ON p.person_id = v.person_id
  AND v.available_at < p.application_time
  AND CAST(TRY(DATE_PARSE(v.scr_ref_month, '%Y%m')) AS DATE)
      >= DATE_ADD('month', -{cfg['history_months']}, DATE_TRUNC('month', p.application_time))
  AND CAST(TRY(DATE_PARSE(v.scr_ref_month, '%Y%m')) AS DATE)
      < DATE_TRUNC('month', p.application_time)
), ranked AS (
 SELECT c.*,
        ROW_NUMBER() OVER (PARTITION BY application_id, product, scr_ref_month
                           ORDER BY available_at DESC, event_id DESC) version_rank,
        COUNT(*) OVER (PARTITION BY application_id, product, scr_ref_month, available_at)
          same_time_events
 FROM candidates c
), selected AS (SELECT * FROM ranked WHERE version_rank = 1),
coverage AS (
 SELECT application_id, product, COUNT(*) report_months,
        MAX(same_time_events) max_same_time_events
 FROM selected GROUP BY application_id, product
), app_coverage AS (
 SELECT p.*,
        COALESCE(c.report_months, 0) report_months,
        CAST(0 AS BIGINT) no_report_months,
        CAST(0 AS BIGINT) no_exposure_months,
        CASE WHEN c.max_same_time_events > 1 THEN 'AMBIGUOUS_VERSION'
             WHEN c.report_months >= {cfg['minimum_history_months']} THEN 'USABLE'
             WHEN c.report_months > 0 THEN 'INSUFFICIENT_HISTORY'
             ELSE 'UNKNOWN_AVAILABILITY' END coverage_status
 FROM spine p LEFT JOIN coverage c
   ON p.application_id = c.application_id AND p.product = c.product
)
SELECT p.application_id, p.parent_application_id, p.person_id,
       p.application_time, p.anchor_time, p.product, p.split,
       p.expected_split, p.spine_duplicate_count,
       'ASSUMED_CONSULTATION' pit_basis,
       CASE WHEN p.report_months > 0 THEN 'ASSUMED_FROM_SCR_EVENT'
            ELSE 'UNKNOWN' END authorization_status,
       p.target_value, p.target_provenance, p.customer_status, p.coverage_status,
       p.report_months, p.no_report_months, p.no_exposure_months,
       s.event_id, s.scr_ref_month, s.available_at,
       CAST(NULL AS TIMESTAMP) replaced_at,
       s.snapshot_status, s.source_partition, s.acquisition, s.protocol,
       s.consultation_raw, r.record_key, r.modality, r.origin, r.institution,
       r.balance_current, r.balance_overdue{bucket_select}
FROM app_coverage p
LEFT JOIN selected s
  ON p.application_id = s.application_id AND p.product = s.product
LEFT JOIN source_rows r
  ON p.person_id = r.person_id AND s.scr_ref_month = r.scr_ref_month
 AND s.source_partition = r.source_partition
 AND s.acquisition = r.acquisition AND s.protocol = r.protocol
 AND s.consultation_raw = r.consultation_raw
""".strip()
    return _unload(sql, output_s3, partitioned_buckets)


# ==================== features.py ====================

"""Summarize SCR records and fit/score a frozen representation challenger."""


import hashlib
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

RAW_META = ["application_id", "person_id", "application_time", "product", "split", "expected_split", "spine_duplicate_count", "pit_basis", "authorization_status", "target_value", "target_provenance", "customer_status", "coverage_status", "report_months", "no_report_months", "no_exposure_months"]
MEASURES = ["balance_current", "balance_overdue", "record_count", "modality_count"]
ALLOWED_STATUS = {"USABLE", "INSUFFICIENT_HISTORY", "NO_AUTHORIZATION", "UNKNOWN_AVAILABILITY", "NO_REPORT", "NO_EXPOSURE"}


def _read(raw_glob: str):
    con = duckdb.connect()
    # The relation API passes the path without interpolating it into SQL.
    con.from_parquet(raw_glob).create_view("raw")
    columns = {row[1] for row in con.execute("PRAGMA table_info('raw')").fetchall()}
    required = set(RAW_META) | {"event_id", "scr_ref_month", "available_at", "snapshot_status", "record_key", "modality", "balance_current", "balance_overdue"}
    if missing := required - columns:
        raise ValueError(f"Extract is missing columns: {sorted(missing)}")
    return con


def _assert_raw(con):
    bad = con.execute("""
       SELECT COUNT(*) FROM raw
       WHERE application_id IS NULL OR person_id IS NULL OR application_time IS NULL
          OR product IS NULL OR split IS NULL OR target_provenance IS NULL
          OR expected_split IS NULL OR split <> expected_split
          OR spine_duplicate_count <> 1 OR pit_basis IS NULL
          OR authorization_status IS NULL OR coverage_status IS NULL
          OR coverage_status IN ('AMBIGUOUS_AUTHORIZATION', 'AMBIGUOUS_VERSION')
          OR (event_id IS NOT NULL AND (available_at IS NULL OR available_at >= application_time))
          OR (scr_ref_month IS NOT NULL AND
              (TRY_STRPTIME(scr_ref_month, '%Y%m') IS NULL OR
               TRY_STRPTIME(scr_ref_month, '%Y%m') >= DATE_TRUNC('month', application_time)))
          OR (snapshot_status = 'REPORT' AND event_id IS NULL)
          OR (record_key IS NOT NULL AND snapshot_status <> 'REPORT')
          OR (snapshot_status = 'REPORT' AND record_key IS NULL)
    """).fetchone()[0]
    if bad:
        raise ValueError(f"Point-in-time or source integrity violation in {bad} extract rows")
    bad_status = con.execute("SELECT DISTINCT coverage_status FROM raw").fetchall()
    if set(x[0] for x in bad_status) - ALLOWED_STATUS:
        raise ValueError("Unrecognized coverage status")
    n, n_unique = con.execute("""
       SELECT COUNT(*), COUNT(DISTINCT (application_id, product))
       FROM (SELECT DISTINCT application_id, product, person_id, application_time,
                             split, target_value, target_provenance, customer_status,
                             coverage_status, report_months, no_report_months, no_exposure_months
             FROM raw)
    """).fetchone()
    if n != n_unique:
        raise ValueError("Conflicting application metadata for one application key")
    duplicates = con.execute("""
      SELECT COUNT(*) FROM (
        SELECT application_id, product, event_id, scr_ref_month,
               record_key, modality, institution, origin, COUNT(*) n
        FROM raw WHERE record_key IS NOT NULL
        GROUP BY ALL HAVING COUNT(*) > 1)
    """).fetchone()[0]
    if duplicates:
        raise ValueError("Duplicated source records after snapshot join")


def summarize(raw_glob: str, history_months: int = 12) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    if not 1 <= history_months <= 60:
        raise ValueError("history_months outside supported range")
    con = _read(raw_glob)
    _assert_raw(con)
    apps = con.execute(f"SELECT DISTINCT {', '.join(RAW_META)} FROM raw").df()
    if apps.empty:
        raise ValueError("Empty extract")
    apps["application_time"] = pd.to_datetime(apps["application_time"])
    if apps["application_id"].duplicated().any() and apps[["application_id", "product"]].duplicated().any():
        raise ValueError("Duplicate application key")
    monthly = con.execute("""
       SELECT application_id, product, scr_ref_month,
              SUM(COALESCE(balance_current, 0)) balance_current,
              SUM(COALESCE(balance_overdue, 0)) balance_overdue,
              COUNT(*) record_count, COUNT(DISTINCT modality) modality_count
       FROM raw WHERE snapshot_status = 'REPORT' AND record_key IS NOT NULL
       GROUP BY application_id, product, scr_ref_month
    """).df()
    con.close()
    names = [f"scr_m{lag:02d}_{name}" for lag in range(1, history_months + 1) for name in MEASURES]
    matrix = np.zeros((len(apps), len(names)), dtype=np.float32)
    app_index = pd.MultiIndex.from_frame(apps[["application_id", "product"]])
    if len(monthly):
        m_index = pd.MultiIndex.from_frame(monthly[["application_id", "product"]])
        row = app_index.get_indexer(m_index)
        if (row < 0).any():
            raise ValueError("Monthly records have no application")
        app_period = apps["application_time"].dt.to_period("M")
        ref_period = pd.PeriodIndex(monthly["scr_ref_month"].astype(str), freq="M")
        age = (app_period.iloc[row].dt.year.to_numpy() - ref_period.year) * 12 + (app_period.iloc[row].dt.month.to_numpy() - ref_period.month)
        if ((age < 1) | (age > history_months)).any():
            raise ValueError("SCR month outside configured trailing window")
        for j, name in enumerate(MEASURES):
            values = monthly[name].to_numpy(dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError("Non-finite SCR amount or count")
            matrix[row, (age - 1) * len(MEASURES) + j] = values
    # Raw money gets a signed log transform; counts remain in their original scale.
    for j, name in enumerate(MEASURES):
        if name.startswith("balance"):
            sl = matrix[:, j::len(MEASURES)]
            matrix[:, j::len(MEASURES)] = np.sign(sl) * np.log1p(np.abs(sl))
    return apps, matrix, names


def _conventional(apps: pd.DataFrame, matrix: np.ndarray, history_months: int) -> pd.DataFrame:
    out = pd.DataFrame(index=apps.index)
    out["scr_report_months"] = apps["report_months"].astype("float32")
    for width in (3, 6, history_months):
        width = min(width, history_months)
        for j, measure in enumerate(MEASURES):
            values = matrix[:, j:width * len(MEASURES):len(MEASURES)]
            out[f"scr_{measure}_logsum_{width}m"] = values.sum(axis=1)
    due = matrix[:, 1::len(MEASURES)]
    out["scr_overdue_logmax"] = due.max(axis=1)
    out["scr_latest_overdue_log"] = due[:, 0]
    out["scr_months_with_records"] = (matrix[:, 2::len(MEASURES)] > 0).sum(axis=1)
    out["scr_last_record_lag"] = np.where((matrix[:, 2::len(MEASURES)] > 0).any(axis=1),
                                         (matrix[:, 2::len(MEASURES)] > 0).argmax(axis=1) + 1, np.nan)
    return out


def export_conventional(raw_glob: str, output: str, history_months: int = 12) -> dict:
    """Export B1 conventional SCR features without fitting any representation."""
    apps, matrix, _ = summarize(raw_glob, history_months)
    conventional = _conventional(apps, matrix, history_months)
    out = apps[["application_id", "product"]].copy()
    for column in conventional:
        out[column] = conventional[column]
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return {"applications": len(out), "feature_columns": list(conventional.columns)}


def _embedding(model: dict, matrix: np.ndarray) -> np.ndarray:
    scaled = model["scaler"].transform(matrix)
    if model["encoder_type"] == "pca":
        return model["encoder"].transform(scaled)
    network = model["encoder"]
    first = np.maximum(0, scaled @ network.coefs_[0] + network.intercepts_[0])
    return np.maximum(0, first @ network.coefs_[1] + network.intercepts_[1])


def fit(raw_glob: str, earliest_application: str, out_dir: str, *, history_months: int = 12,
        dimensions: int = 16, clusters: int = 8, encoder_type: str = "autoencoder",
        max_fit_anchors: int = 100_000) -> dict:
    apps, matrix, names = summarize(raw_glob, history_months)
    if apps["pit_basis"].nunique() != 1:
        raise ValueError("Mixed point-in-time source adapters in fit corpus")
    earliest = pd.Timestamp(earliest_application)
    if apps["application_time"].max() >= earliest:
        raise ValueError("Encoder fit corpus is not strictly before the earliest application")
    usable = apps["coverage_status"].eq("USABLE").to_numpy()
    if encoder_type not in {"autoencoder", "pca"}:
        raise ValueError("encoder_type must be autoencoder or pca")
    if dimensions < 1 or clusters < 2:
        raise ValueError("dimensions must be positive and clusters must be at least two")
    if usable.sum() < max(dimensions + 1, clusters + 1) or dimensions > matrix.shape[1]:
        raise ValueError("Too few usable anchors or input features for the chosen encoder")
    if max_fit_anchors < max(dimensions + 1, clusters + 1):
        raise ValueError("max_fit_anchors is too small")
    candidates = np.flatnonzero(usable)
    rng = np.random.default_rng(17)
    chosen = rng.choice(candidates, size=min(len(candidates), max_fit_anchors), replace=False)
    scaler = StandardScaler().fit(matrix[chosen])
    transformed = scaler.transform(matrix[chosen])
    if encoder_type == "pca":
        encoder = PCA(n_components=dimensions, svd_solver="full").fit(transformed)
    else:
        # Mask 15% of standardized monthly-summary inputs and reconstruct the
        # unmasked state. Labels and OOT applications are not read here.
        masked = transformed.copy()
        masked[rng.random(masked.shape) < 0.15] = 0
        encoder = MLPRegressor(
            hidden_layer_sizes=(64, dimensions, 64), activation="relu",
            solver="adam", batch_size=min(512, len(chosen)), max_iter=80,
            early_stopping=len(chosen) >= 40, n_iter_no_change=8,
            random_state=17,
        ).fit(masked, transformed)
    provisional = {"scaler": scaler, "encoder": encoder, "encoder_type": encoder_type}
    embedded = _embedding(provisional, matrix[chosen])
    kmeans = KMeans(n_clusters=clusters, random_state=17, n_init=10).fit(embedded)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = {"scaler": scaler, "encoder": encoder, "encoder_type": encoder_type,
             "dimensions": dimensions, "kmeans": kmeans, "history_months": history_months,
             "pit_basis": apps["pit_basis"].iloc[0],
             "feature_names": names, "fit_max_anchor": apps["application_time"].max().isoformat(),
             "declared_earliest_application": earliest.isoformat()}
    model_path = out / "encoder.joblib"
    joblib.dump(model, model_path)
    version = hashlib.sha256(model_path.read_bytes()).hexdigest()[:16]
    manifest = {"encoder_version": version, "fit_max_anchor": model["fit_max_anchor"],
                "declared_earliest_application": model["declared_earliest_application"],
                "n_eligible_fit_anchors": int(usable.sum()), "n_fit_anchors": len(chosen),
                "encoder_type": encoder_type, "pit_basis": model["pit_basis"],
                "embedding_dimensions": dimensions,
                "clusters": clusters, "history_months": history_months,
                "input_features": names}
    if encoder_type == "autoencoder":
        manifest["training_iterations"] = int(encoder.n_iter_)
        manifest["training_loss"] = float(encoder.loss_)
        manifest["training_reached_iteration_limit"] = bool(encoder.n_iter_ >= encoder.max_iter)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def score(raw_glob: str, model_dir: str, output: str) -> dict:
    model_dir = Path(model_dir)
    model_path = model_dir / "encoder.joblib"
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(model_path.read_bytes()).hexdigest()[:16] != manifest["encoder_version"]:
        raise ValueError("Encoder artifact hash does not match manifest")
    model = joblib.load(model_path)  # Only load artifacts created in the trusted workspace.
    apps, matrix, names = summarize(raw_glob, model["history_months"])
    if apps["pit_basis"].nunique() != 1 or apps["pit_basis"].iloc[0] != model["pit_basis"]:
        raise ValueError("Scoring source adapter differs from fitted encoder")
    if names != model["feature_names"]:
        raise ValueError("Feature contract does not match fitted encoder")
    if apps["application_time"].min() <= pd.Timestamp(model["fit_max_anchor"]):
        raise ValueError("Scoring an application at or before the fit corpus cutoff")
    out = apps.copy()
    conventional = _conventional(apps, matrix, model["history_months"])
    for column in conventional.columns:
        out[column] = conventional[column]
    dim = model["dimensions"]
    clusters = model["kmeans"].n_clusters
    emb_cols = [f"scr_emb_{j:02d}" for j in range(dim)]
    dist_cols = [f"scr_cluster_distance_{j:02d}" for j in range(clusters)]
    extra_cols = ["scr_emb_norm", "scr_cluster_nearest_distance", "scr_cluster_margin"]
    for column in emb_cols + dist_cols + ["scr_cluster"] + extra_cols:
        out[column] = np.nan
    usable = out["coverage_status"].eq("USABLE").to_numpy()
    if usable.any():
        embedded = _embedding(model, matrix[usable])
        distances = model["kmeans"].transform(embedded)
        for j, column in enumerate(emb_cols):
            out.loc[usable, column] = embedded[:, j]
        for j, column in enumerate(dist_cols):
            out.loc[usable, column] = distances[:, j]
        out.loc[usable, "scr_cluster"] = model["kmeans"].predict(embedded)
        out.loc[usable, "scr_emb_norm"] = np.linalg.norm(embedded, axis=1)
        ordered = np.sort(distances, axis=1)
        out.loc[usable, "scr_cluster_nearest_distance"] = ordered[:, 0]
        out.loc[usable, "scr_cluster_margin"] = ordered[:, 1] - ordered[:, 0]
    out["encoder_version"] = manifest["encoder_version"]
    if out[["application_id", "product"]].duplicated().any():
        raise ValueError("Scored output has duplicate application keys")
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)
    representation_columns = emb_cols + ["scr_cluster"] + dist_cols + extra_cols
    feature_columns = list(conventional.columns) + representation_columns
    feature_manifest = {"encoder_version": manifest["encoder_version"], "feature_columns": feature_columns,
                        "feature_groups": {"conventional": list(conventional.columns),
                                           "representation": representation_columns},
                        "n_applications": len(out), "status_counts": out["coverage_status"].value_counts().to_dict()}
    output_path.with_suffix(".manifest.json").write_text(json.dumps(feature_manifest, indent=2), encoding="utf-8")
    return feature_manifest


def audit(features_glob: str) -> dict:
    con = duckdb.connect()
    con.from_parquet(features_glob).create_view("features")
    n, keys = con.execute("SELECT COUNT(*), COUNT(DISTINCT (application_id, product)) FROM features").fetchone()
    if n != keys:
        raise ValueError("Duplicate feature keys")
    result = con.execute("""
      SELECT product, DATE_TRUNC('month', application_time) application_month, split,
             customer_status, target_provenance, coverage_status, COUNT(*) n
      FROM features GROUP BY ALL ORDER BY application_month, product, coverage_status
    """).df()
    con.close()
    return {"applications": n, "coverage": result.to_dict(orient="records")}


# ==================== hierarchy.py ====================

"""Frozen record -> month -> application representations for the SCR experiments.

All fit routines accept only pre-cutoff, unlabeled extracts. The same monthly
vectors feed every temporal history aggregator. This module deliberately uses
no application-ID embedding table and no credit labels.
"""


import hashlib
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence


torch.set_num_threads(max(1, min(torch.get_num_threads(), 8)))


def _save(model: nn.Module, payload: dict, out_dir: str) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), **payload}, out / "model.pt")
    version = hashlib.sha256((out / "model.pt").read_bytes()).hexdigest()[:16]
    manifest = {k: v for k, v in payload.items() if k != "state_dict"}
    manifest["version"] = version
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _load_history_model(out_dir: str, cls):
    root = Path(out_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256((root / "model.pt").read_bytes()).hexdigest()[:16] != manifest["version"]:
        raise ValueError("Artifact hash mismatch")
    data = torch.load(root / "model.pt", map_location="cpu", weights_only=False)
    model = cls(data)
    model.load_state_dict(data["state_dict"])
    model.eval()
    return model, manifest


def _raw_frames(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = _read(path)
    _assert_raw(con)
    available_columns = {row[1] for row in con.execute("PRAGMA table_info('raw')").fetchall()}
    optional = [c for c in ("parent_application_id", "anchor_time") if c in available_columns]
    apps = con.execute(f"SELECT DISTINCT {', '.join(RAW_META + optional)} FROM raw").df()
    records = con.execute("""
      SELECT application_id, product, scr_ref_month, event_id, record_key, modality,
             institution, origin, balance_current, balance_overdue, available_at
      FROM raw WHERE snapshot_status = 'REPORT' AND record_key IS NOT NULL
    """).df()
    con.close()
    apps["application_time"] = pd.to_datetime(apps["application_time"])
    if not records.empty:
        records["available_at"] = pd.to_datetime(records["available_at"])
        if (records.groupby(["application_id", "product", "scr_ref_month"])["event_id"]
                .nunique().gt(1).any()):
            raise ValueError("Multiple selected SCR events for one application/reference month")
    return apps, records


def _vocab(values: pd.Series, cap: int = 4096) -> dict[str, int]:
    counts = values.fillna("<MISSING>").astype(str).value_counts()
    return {token: i + 1 for i, token in enumerate(counts.index[:cap])}


def _signed_log(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(values.astype(np.float32), nan=0.0)
    return np.sign(values) * np.log1p(np.abs(values))


class MonthRecords:
    def __init__(self, records: pd.DataFrame, vocabs: dict):
        if records.empty:
            raise ValueError("No report records in extract")
        frame = records.sort_values(["application_id", "product", "scr_ref_month", "record_key"],
                                    kind="stable").reset_index(drop=True)
        groups = frame.groupby(["application_id", "product", "scr_ref_month"], sort=False, dropna=False)
        sizes = groups.size().to_numpy()
        self.starts = np.r_[0, sizes.cumsum()]
        self.months = groups.agg(
            available_at=("available_at", "max"),
            balance_current=("balance_current", "sum"),
            balance_overdue=("balance_overdue", "sum"),
            record_count=("record_key", "size"),
            modality_count=("modality", "nunique"),
        ).reset_index()
        self.numeric = np.column_stack([
            _signed_log(frame["balance_current"].to_numpy()),
            _signed_log(frame["balance_overdue"].to_numpy()),
        ]).astype(np.float32)
        self.modality = frame["modality"].fillna("<MISSING>").astype(str).map(vocabs["modality"]).fillna(0).to_numpy(np.int64)
        self.institution = frame["institution"].fillna("<MISSING>").astype(str).map(vocabs["institution"]).fillna(0).to_numpy(np.int64)
        self.target = np.column_stack([
            _signed_log(self.months["balance_current"].to_numpy()),
            _signed_log(self.months["balance_overdue"].to_numpy()),
            np.log1p(self.months["record_count"].to_numpy(np.float32)),
            np.log1p(self.months["modality_count"].to_numpy(np.float32)),
        ]).astype(np.float32)

    def batch(self, indices: np.ndarray):
        rec_indices = np.concatenate([np.arange(self.starts[i], self.starts[i + 1]) for i in indices])
        local = np.repeat(np.arange(len(indices)),
                          [self.starts[i + 1] - self.starts[i] for i in indices])
        return (
            torch.from_numpy(self.numeric[rec_indices]),
            torch.from_numpy(self.modality[rec_indices]),
            torch.from_numpy(self.institution[rec_indices]),
            torch.from_numpy(local.astype(np.int64)),
            torch.from_numpy(self.target[indices]),
        )


class RecordMonthEncoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["month_dim"]
        self.modality = nn.Embedding(cfg["modality_size"], 8)
        self.institution = nn.Embedding(cfg["institution_size"], 8)
        self.record = nn.Sequential(nn.Linear(18, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.month = nn.Sequential(nn.Linear(33, 64), nn.ReLU(), nn.Linear(64, dim))
        self.decoder = nn.Linear(dim, 4)

    def forward(self, numeric, modality, institution, month_index, n_months, mask_rate=0.0):
        x = torch.cat([numeric, self.modality(modality), self.institution(institution)], dim=1)
        encoded = self.record(x)
        if mask_rate:
            keep = (torch.rand(len(encoded), 1, device=encoded.device) >= mask_rate).float()
            encoded = encoded * keep
        else:
            keep = torch.ones(len(encoded), 1, device=encoded.device)
        pooled = torch.zeros(n_months, 32, device=encoded.device).index_add_(0, month_index, encoded)
        counts = torch.zeros(n_months, 1, device=encoded.device).index_add_(0, month_index, keep)
        pooled = pooled / counts.clamp_min(1)
        z = self.month(torch.cat([pooled, torch.log1p(counts)], dim=1))
        return z, self.decoder(z)


def fit_record_encoder(raw_path: str, earliest_application: str, out_dir: str, *,
                       month_dim: int = 16, epochs: int = 25, batch_months: int = 256,
                       seed: int = 17) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    apps, records = _raw_frames(raw_path)
    if apps.empty or apps["application_time"].max() >= pd.Timestamp(earliest_application):
        raise ValueError("Record encoder fit data must precede the earliest application")
    if apps["pit_basis"].nunique() != 1:
        raise ValueError("Mixed source bases")
    if records["origin"].isna().any() or records["origin"].nunique() != 1:
        raise ValueError("Record encoder requires one verified SCR origin code")
    vocabs = {"modality": _vocab(records["modality"]), "institution": _vocab(records["institution"])}
    data = MonthRecords(records, vocabs)
    cfg = {"month_dim": month_dim, "modality_size": len(vocabs["modality"]) + 1,
           "institution_size": len(vocabs["institution"]) + 1}
    model = RecordMonthEncoder(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    rng = np.random.default_rng(seed)
    losses = []
    started = time.perf_counter()
    for _ in range(epochs):
        order = rng.permutation(len(data.months))
        model.train()
        batch_losses = []
        for chunk in np.array_split(order, max(1, int(np.ceil(len(order) / batch_months)))):
            numeric, mod, inst, month_idx, target = data.batch(chunk)
            _, prediction = model(numeric, mod, inst, month_idx, len(chunk), mask_rate=0.15)
            loss = nn.functional.mse_loss(prediction, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))
        losses.append(float(np.mean(batch_losses)))
    payload = {"kind": "record_month", "model_config": cfg, "vocabs": vocabs,
               "fit_max_anchor": apps["application_time"].max().isoformat(),
               "pit_basis": apps["pit_basis"].iloc[0], "source_origin": records["origin"].iloc[0],
               "seed": seed, "epochs": epochs,
               "monthly_fit_rows": len(data.months), "final_reconstruction_loss": losses[-1],
               "parameter_count": sum(p.numel() for p in model.parameters()),
               "training_seconds": time.perf_counter() - started}
    return _save(model, payload, out_dir)


def encode_months(raw_path: str, record_model_dir: str, out_months: str,
                  out_apps: str, *, batch_months: int = 512,
                  for_fit: bool = False) -> dict:
    started = time.perf_counter()
    model, manifest = _load_history_model(record_model_dir, lambda d: RecordMonthEncoder(d["model_config"]))
    apps, records = _raw_frames(raw_path)
    if apps["pit_basis"].nunique() != 1 or apps["pit_basis"].iloc[0] != manifest["pit_basis"]:
        raise ValueError("Source basis differs from fitted record encoder")
    if len(records) and (records["origin"].isna().any() or
                         records["origin"].nunique() != 1 or
                         records["origin"].iloc[0] != manifest["source_origin"]):
        raise ValueError("SCR origin differs from fitted record encoder")
    if for_fit:
        if apps["application_time"].max() > pd.Timestamp(manifest["fit_max_anchor"]):
            raise ValueError("Fit materialization includes later applications")
    elif apps["application_time"].min() <= pd.Timestamp(manifest["fit_max_anchor"]):
        raise ValueError("Monthly scoring precedes record encoder fit cutoff")
    Path(out_apps).parent.mkdir(parents=True, exist_ok=True)
    apps.to_parquet(out_apps, index=False)
    if records.empty:
        month_frame = pd.DataFrame(columns=["application_id", "product", "scr_ref_month",
                                            "available_at", "age_months", "record_model_version"] +
                                   [f"z_{j:02d}" for j in range(manifest["model_config"]["month_dim"])])
    else:
        data = MonthRecords(records, manifest["vocabs"])
        vectors = np.empty((len(data.months), manifest["model_config"]["month_dim"]), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(data.months), batch_months):
                indices = np.arange(start, min(start + batch_months, len(data.months)))
                numeric, mod, inst, month_idx, _ = data.batch(indices)
                z, _ = model(numeric, mod, inst, month_idx, len(indices))
                vectors[indices] = z.numpy()
        month_frame = data.months.copy()
        app_times = apps.set_index(["application_id", "product"])["application_time"]
        month_frame["application_time"] = pd.MultiIndex.from_frame(month_frame[["application_id", "product"]]).map(app_times)
        ref = pd.PeriodIndex(month_frame["scr_ref_month"].astype(str), freq="M")
        app = pd.to_datetime(month_frame["application_time"]).dt.to_period("M")
        month_frame["age_months"] = (app.dt.year.to_numpy() - ref.year) * 12 + (app.dt.month.to_numpy() - ref.month)
        for j in range(vectors.shape[1]):
            month_frame[f"z_{j:02d}"] = vectors[:, j]
        month_frame["record_model_version"] = manifest["version"]
        month_frame = month_frame.drop(columns="application_time")
    Path(out_months).parent.mkdir(parents=True, exist_ok=True)
    month_frame.to_parquet(out_months, index=False)
    return {"applications": len(apps), "represented_months": len(month_frame),
            "record_model_version": manifest["version"],
            "encoding_seconds": time.perf_counter() - started}


def sequence_arrays(months_path: str, apps_path: str, history_months: int = 12):
    apps = pd.read_parquet(apps_path)
    months = pd.read_parquet(months_path)
    if apps[["application_id", "product"]].duplicated().any():
        raise ValueError("Duplicate application keys")
    cols = sorted((c for c in months.columns if c.startswith("z_") and c[2:].isdigit()))
    if not cols:
        raise ValueError("No monthly embedding dimensions")
    if len(months) and months["record_model_version"].nunique() != 1:
        raise ValueError("Mixed monthly encoder versions")
    x = np.zeros((len(apps), history_months, len(cols)), np.float32)
    mask = np.zeros((len(apps), history_months), bool)
    age = np.zeros((len(apps), history_months), np.float32)
    index = pd.MultiIndex.from_frame(apps[["application_id", "product"]])
    positions = index.get_indexer(pd.MultiIndex.from_frame(months[["application_id", "product"]]))
    if (positions < 0).any():
        raise ValueError("Monthly embedding lacks application")
    for j, row in enumerate(months.itertuples(index=False)):
        lag = int(row.age_months)
        if not 1 <= lag <= history_months:
            raise ValueError("Monthly embedding outside history window")
        slot = history_months - lag
        if mask[positions[j], slot]:
            raise ValueError("Duplicate application/reference month")
        x[positions[j], slot] = months.iloc[j][cols].to_numpy(np.float32)
        mask[positions[j], slot] = True
        age[positions[j], slot] = lag
    return apps, x, mask, age, cols


class HistoryEncoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.variant = cfg["variant"]
        self.month_dim = cfg["month_dim"]
        self.out_dim = cfg["out_dim"]
        if self.variant == "T0":
            self.pool = nn.Sequential(nn.Linear(self.month_dim, 64), nn.ReLU(), nn.Linear(64, self.out_dim))
        elif self.variant == "T1":
            self.token = nn.Sequential(nn.Linear(self.month_dim + 1, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
            self.pool = nn.Linear(32, self.out_dim)
        else:
            input_dim = self.month_dim + (2 if self.variant == "T4" else 1)
            self.gru = nn.GRU(input_dim, 32, batch_first=True)
            self.project = nn.Linear(32, self.out_dim)
        self.head = nn.Linear(self.out_dim, self.month_dim)

    def forward(self, x, mask, age, *, shuffle=False, generator=None):
        if self.variant == "T0":
            pooled = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1).clamp_min(1).unsqueeze(-1)
            h = self.pool(pooled)
        elif self.variant == "T1":
            token = self.token(torch.cat([x, age.unsqueeze(-1) / 12], dim=-1))
            pooled = (token * mask.unsqueeze(-1)).sum(1) / mask.sum(1).clamp_min(1).unsqueeze(-1)
            h = self.pool(pooled)
        else:
            sequences = []
            lengths = []
            for i in range(len(x)):
                loc = torch.nonzero(mask[i]).flatten()
                if shuffle and len(loc) > 1:
                    loc = loc[torch.randperm(len(loc), generator=generator)]
                lengths.append(max(len(loc), 1))
                if len(loc) == 0:
                    sequences.append(torch.zeros(1, self.gru.input_size, device=x.device))
                    continue
                features = [x[i, loc], age[i, loc, None] / 12]
                if self.variant == "T4":
                    gaps = torch.zeros(len(loc), 1, device=x.device)
                    if len(loc) > 1:
                        gaps[1:, 0] = (age[i, loc[:-1]] - age[i, loc[1:]]).abs() / 12
                    features.append(gaps)
                sequences.append(torch.cat(features, dim=1))
            padded = pad_sequence(sequences, batch_first=True)
            _, hidden = self.gru(pack_padded_sequence(padded, lengths, batch_first=True,
                                                        enforce_sorted=False))
            h = self.project(hidden[-1])
        return h, self.head(h)


def fit_history(months_path: str, apps_path: str, record_model_dir: str,
                earliest_application: str, out_dir: str, *, variant: str,
                history_months: int = 12, out_dim: int = 16, epochs: int = 40,
                batch_size: int = 256, seed: int = 17) -> dict:
    if variant not in {"T0", "T1", "T2", "T3", "T4"}:
        raise ValueError("Unknown temporal variant")
    torch.manual_seed(seed)
    apps, x, mask, age, cols = sequence_arrays(months_path, apps_path, history_months)
    record_manifest = json.loads((Path(record_model_dir) / "manifest.json").read_text(encoding="utf-8"))
    if apps["application_time"].max() >= pd.Timestamp(earliest_application):
        raise ValueError("History encoder fit corpus crosses earliest application")
    if mask.sum(1).max(initial=0) < 2:
        raise ValueError("Need at least one history with two observed months")
    months = pd.read_parquet(months_path)
    if months["record_model_version"].nunique() != 1 or months["record_model_version"].iloc[0] != record_manifest["version"]:
        raise ValueError("Monthly vectors do not match record encoder")
    cfg = {"variant": variant, "month_dim": len(cols), "out_dim": out_dim,
           "history_months": history_months}
    model = HistoryEncoder(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    candidates = np.flatnonzero(mask.sum(1) >= 2)
    rng = np.random.default_rng(seed)
    permuted = rng.permutation(candidates)
    validation_count = max(1, int(np.ceil(len(permuted) * 0.1)))
    if len(permuted) - validation_count < 2:
        raise ValueError("Too few history fit applications after held-out split")
    validation_indices = permuted[:validation_count]
    train_indices = permuted[validation_count:]
    latest = np.argmax(np.where(mask, np.arange(history_months)[None, :], -1), axis=1)
    target = x[np.arange(len(x)), latest].copy()
    masked = mask.copy()
    masked[np.arange(len(x)), latest] = False
    losses = []
    heldout_losses = []
    best_loss = float("inf")
    best_state = None
    stale = 0
    started = time.perf_counter()
    for epoch in range(epochs):
        order = rng.permutation(train_indices)
        batch_losses = []
        model.train()
        for chunk in np.array_split(order, max(1, int(np.ceil(len(order) / batch_size)))):
            xb = torch.from_numpy(x[chunk])
            mb = torch.from_numpy(masked[chunk])
            ab = torch.from_numpy(age[chunk])
            yb = torch.from_numpy(target[chunk])
            _, pred = model(xb, mb, ab, shuffle=variant == "T3")
            loss = nn.functional.mse_loss(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))
        losses.append(float(np.mean(batch_losses)))
        model.eval()
        with torch.no_grad():
            val_pred = model(torch.from_numpy(x[validation_indices]),
                             torch.from_numpy(masked[validation_indices]),
                             torch.from_numpy(age[validation_indices]),
                             shuffle=variant == "T3",
                             generator=torch.Generator().manual_seed(seed + epoch))[1]
            validation_loss = float(nn.functional.mse_loss(
                val_pred, torch.from_numpy(target[validation_indices])).item())
        heldout_losses.append(validation_loss)
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(best_state)
    payload = {"kind": "history", "model_config": cfg, "record_model_version": record_manifest["version"],
               "pit_basis": record_manifest["pit_basis"], "fit_max_anchor": pd.to_datetime(apps["application_time"]).max().isoformat(),
               "seed": seed, "max_epochs": epochs, "epochs_trained": len(losses),
               "fit_applications": int(len(train_indices)), "heldout_applications": int(len(validation_indices)),
               "final_prediction_loss": losses[-1], "heldout_prediction_loss": best_loss,
               "parameter_count": sum(p.numel() for p in model.parameters()),
               "training_seconds": time.perf_counter() - started}
    return _save(model, payload, out_dir)


def encode_applications(months_path: str, apps_path: str, history_model_dir: str,
                        out_path: str, *, batch_size: int = 512, shuffle_averages: int = 5,
                        for_fit: bool = False) -> dict:
    started = time.perf_counter()
    model, manifest = _load_history_model(history_model_dir, lambda d: HistoryEncoder(d["model_config"]))
    cfg = manifest["model_config"]
    apps, x, mask, age, _ = sequence_arrays(months_path, apps_path, cfg["history_months"])
    months = pd.read_parquet(months_path)
    if len(months) and (months["record_model_version"].nunique() != 1 or
                        months["record_model_version"].iloc[0] != manifest["record_model_version"]):
        raise ValueError("Record encoder version mismatch")
    if apps["pit_basis"].nunique() != 1 or apps["pit_basis"].iloc[0] != manifest["pit_basis"]:
        raise ValueError("Source basis mismatch")
    if for_fit and pd.to_datetime(apps["application_time"]).max() > pd.Timestamp(manifest["fit_max_anchor"]):
        raise ValueError("Fit materialization includes later applications")
    if not for_fit and pd.to_datetime(apps["application_time"]).min() <= pd.Timestamp(manifest["fit_max_anchor"]):
        raise ValueError("History scoring precedes fit cutoff")
    valid = (mask.sum(1) >= 2) & apps["coverage_status"].eq("USABLE").to_numpy()
    vectors = np.full((len(apps), cfg["out_dim"]), np.nan, np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(apps), batch_size):
            end = min(start + batch_size, len(apps))
            xb, mb, ab = (torch.from_numpy(v[start:end]) for v in (x, mask, age))
            repeats = shuffle_averages if cfg["variant"] == "T3" else 1
            hs = [model(xb, mb, ab, shuffle=cfg["variant"] == "T3",
                        generator=torch.Generator().manual_seed(manifest["seed"] + k))[0].numpy()
                  for k in range(repeats)]
            vectors[start:end] = np.mean(hs, axis=0)
    vectors[~valid] = np.nan
    out = apps.copy()
    out["history_model_version"] = manifest["version"]
    out["record_model_version"] = manifest["record_model_version"]
    out["temporal_variant"] = cfg["variant"]
    for j in range(cfg["out_dim"]):
        out[f"h_{j:02d}"] = vectors[:, j]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    return {"applications": len(out), "embeddable": int(valid.sum()),
            "history_model_version": manifest["version"],
            "encoding_seconds": time.perf_counter() - started}


# ==================== geometry.py ====================

"""Rigid-transform-invariant geometry and monthly trajectory features."""


import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def _cols(frame: pd.DataFrame, prefix: str) -> list[str]:
    cols = sorted(c for c in frame if c.startswith(prefix) and c[len(prefix):].isdigit())
    if not cols:
        raise ValueError(f"No {prefix} coordinates")
    return cols


def _scale(points: np.ndarray, seed: int) -> float:
    rng = np.random.default_rng(seed)
    take = points[rng.choice(len(points), min(len(points), 1024), replace=False)]
    if len(take) < 2:
        raise ValueError("Too few reference points")
    pairs = rng.integers(0, len(take), size=(min(4096, len(take) * 4), 2))
    distances = np.linalg.norm(take[pairs[:, 0]] - take[pairs[:, 1]], axis=1)
    positive = distances[distances > 0]
    return float(np.median(positive)) if len(positive) else 1.0


def fit_geometry(fit_apps_path: str, fit_months_path: str, earliest_application: str,
                 out_dir: str, *, clusters: int = 8, seed: int = 17,
                 neighbor_sample: int = 512) -> dict:
    apps = pd.read_parquet(fit_apps_path)
    months = pd.read_parquet(fit_months_path)
    if pd.to_datetime(apps["application_time"]).max() >= pd.Timestamp(earliest_application):
        raise ValueError("Geometry fit corpus crosses earliest application")
    if apps["history_model_version"].nunique() != 1 or months["record_model_version"].nunique() != 1:
        raise ValueError("Mixed representation versions")
    if apps["record_model_version"].iloc[0] != months["record_model_version"].iloc[0]:
        raise ValueError("Month and application encoders disagree")
    hcols, zcols = _cols(apps, "h_"), _cols(months, "z_")
    h = apps[hcols].dropna().to_numpy(np.float32)
    z = months[zcols].dropna().to_numpy(np.float32)
    if min(len(h), len(z)) < clusters or clusters < 2:
        raise ValueError("Insufficient fit embeddings for centroids")
    rng = np.random.default_rng(seed)
    sample = h[rng.choice(len(h), min(len(h), neighbor_sample), replace=False)]
    h_km = KMeans(n_clusters=clusters, random_state=seed, n_init=10).fit(h)
    z_km = KMeans(n_clusters=clusters, random_state=seed, n_init=10).fit(z)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "references.npz"
    np.savez_compressed(path, h_centers=h_km.cluster_centers_, z_centers=z_km.cluster_centers_,
                        h_mean=h.mean(axis=0), z_mean=z.mean(axis=0),
                        h_scale=np.array(_scale(h, seed)), z_scale=np.array(_scale(z, seed)),
                        h_neighbors=sample)
    manifest = {"version": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
                "history_model_version": apps["history_model_version"].iloc[0],
                "record_model_version": apps["record_model_version"].iloc[0],
                "pit_basis": apps["pit_basis"].iloc[0],
                "fit_max_anchor": pd.to_datetime(apps["application_time"]).max().isoformat(),
                "h_dim": len(hcols), "z_dim": len(zcols), "clusters": clusters,
                "h_fit_points": len(h), "z_fit_points": len(z), "seed": seed}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _load_geometry(out_dir: str):
    out = Path(out_dir)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    path = out / "references.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest()[:16] != manifest["version"]:
        raise ValueError("Geometry reference hash mismatch")
    return dict(np.load(path)), manifest


def _path_features(points: np.ndarray, months: np.ndarray, centers: np.ndarray, scale: float,
                   prefix: str) -> dict[str, float]:
    names = ["observations", "latest_speed", "mean_speed", "max_speed", "path_length",
             "net_displacement", "path_efficiency", "turn_cosine", "approach_speed",
             "region_transitions", "displacement_3m"]
    out = {f"{prefix}_{name}": np.nan for name in names}
    out[f"{prefix}_observations"] = float(len(points))
    if len(points) < 2:
        return out
    order = np.argsort(months)
    points, months = points[order], months[order]
    gaps = np.diff(months).astype(float)
    if (gaps <= 0).any():
        raise ValueError("Repeated or non-monotone trajectory anchors")
    steps = np.diff(points, axis=0)
    lengths = np.linalg.norm(steps, axis=1) / scale
    speeds = lengths / gaps
    path = lengths.sum()
    net = np.linalg.norm(points[-1] - points[0]) / scale
    current_region = np.linalg.norm(centers - points[-1], axis=1).argmin()
    center = centers[current_region]
    approach = (np.linalg.norm(points[-2] - center) - np.linalg.norm(points[-1] - center)) / scale / gaps[-1]
    assigned = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2).argmin(axis=1)
    out.update({
        f"{prefix}_latest_speed": float(speeds[-1]),
        f"{prefix}_mean_speed": float(speeds.mean()),
        f"{prefix}_max_speed": float(speeds.max()),
        f"{prefix}_path_length": float(path),
        f"{prefix}_net_displacement": float(net),
        f"{prefix}_path_efficiency": float(net / path) if path > 0 else np.nan,
        f"{prefix}_approach_speed": float(approach),
        f"{prefix}_region_transitions": float(np.count_nonzero(np.diff(assigned))),
    })
    exact = np.flatnonzero(months == months[-1] - 3)
    if len(exact):
        out[f"{prefix}_displacement_3m"] = float(np.linalg.norm(points[-1] - points[exact[-1]]) / scale)
    if len(steps) > 1:
        a, b = steps[-2], steps[-1]
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        out[f"{prefix}_turn_cosine"] = float(np.dot(a, b) / denom) if denom > 0 else np.nan
    return out


def score_geometry(app_path: str, month_path: str, geometry_dir: str, out_path: str) -> dict:
    ref, manifest = _load_geometry(geometry_dir)
    apps = pd.read_parquet(app_path)
    months = pd.read_parquet(month_path)
    if apps["history_model_version"].nunique() != 1 or apps["history_model_version"].iloc[0] != manifest["history_model_version"]:
        raise ValueError("Application encoder version mismatch")
    if len(months) and (months["record_model_version"].nunique() != 1 or
                        months["record_model_version"].iloc[0] != manifest["record_model_version"]):
        raise ValueError("Monthly encoder version mismatch")
    if apps["pit_basis"].nunique() != 1 or apps["pit_basis"].iloc[0] != manifest["pit_basis"]:
        raise ValueError("Source basis mismatch")
    if pd.to_datetime(apps["application_time"]).min() <= pd.Timestamp(manifest["fit_max_anchor"]):
        raise ValueError("Geometry scoring precedes fit cutoff")
    hcols, zcols = _cols(apps, "h_"), _cols(months, "z_")
    if len(hcols) != manifest["h_dim"] or len(zcols) != manifest["z_dim"]:
        raise ValueError("Embedding dimension mismatch")
    output = apps[["application_id", "product", "application_time", "pit_basis", "coverage_status"]].copy()
    output["geometry_version"] = manifest["version"]
    static_cols = [f"scr_h_sorted_distance_{j:02d}" for j in range(manifest["clusters"])] + [
        "scr_h_nearest_distance", "scr_h_centroid_margin", "scr_h_center_distance",
        "scr_h_neighbor_distance"]
    for column in static_cols:
        output[column] = np.nan
    valid = apps[hcols].notna().all(axis=1).to_numpy()
    if valid.any():
        h = apps.loc[valid, hcols].to_numpy(np.float32)
        distances = np.linalg.norm(h[:, None, :] - ref["h_centers"][None, :, :], axis=2) / float(ref["h_scale"])
        ordered = np.sort(distances, axis=1)
        for j in range(manifest["clusters"]):
            output.loc[valid, f"scr_h_sorted_distance_{j:02d}"] = ordered[:, j]
        output.loc[valid, "scr_h_nearest_distance"] = ordered[:, 0]
        output.loc[valid, "scr_h_centroid_margin"] = ordered[:, 1] - ordered[:, 0]
        output.loc[valid, "scr_h_center_distance"] = np.linalg.norm(h - ref["h_mean"], axis=1) / float(ref["h_scale"])
        neighbor = np.linalg.norm(h[:, None, :] - ref["h_neighbors"][None, :, :], axis=2)
        output.loc[valid, "scr_h_neighbor_distance"] = neighbor.min(axis=1) / float(ref["h_scale"])
    monthly_groups = {key: group for key, group in months.groupby(["application_id", "product"], sort=False)}
    trajectory = []
    for key in zip(apps["application_id"], apps["product"]):
        group = monthly_groups.get(key)
        if group is None:
            values = _path_features(np.empty((0, len(zcols))), np.array([]),
                                    ref["z_centers"], float(ref["z_scale"]), "scr_z")
        else:
            # Chronological index of the SCR reference month, independent of consultation date.
            period = pd.PeriodIndex(group["scr_ref_month"].astype(str), freq="M")
            month_number = period.year * 12 + period.month
            values = _path_features(group[zcols].to_numpy(np.float32), np.asarray(month_number),
                                    ref["z_centers"], float(ref["z_scale"]), "scr_z")
        trajectory.append(values)
    trajectory_frame = pd.DataFrame(trajectory, index=output.index)
    output = pd.concat([output, trajectory_frame], axis=1)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(out_path, index=False)
    blocks = {"static_geometry": static_cols, "reference_trajectory": list(trajectory_frame.columns)}
    Path(out_path).with_suffix(".manifest.json").write_text(json.dumps({"geometry_version": manifest["version"],
        "feature_groups": blocks, "applications": len(output)}, indent=2), encoding="utf-8")
    return {"applications": len(output), "geometry_version": manifest["version"], "feature_groups": blocks}


def score_rolling_trajectory(anchor_apps_path: str | None, main_apps_path: str, geometry_dir: str,
                             out_path: str) -> dict:
    ref, manifest = _load_geometry(geometry_dir)
    main = pd.read_parquet(main_apps_path)
    if anchor_apps_path is None:
        anchors = pd.DataFrame()
        hcols = [f"h_{j:02d}" for j in range(manifest["h_dim"])]
        groups = {}
    else:
        anchors = pd.read_parquet(anchor_apps_path)
        required = {"parent_application_id", "anchor_time", "application_id", "product", "history_model_version"}
        if required - set(anchors):
            raise ValueError("Rolling anchors require parent_application_id and anchor_time")
        if anchors["history_model_version"].nunique() != 1 or anchors["history_model_version"].iloc[0] != manifest["history_model_version"]:
            raise ValueError("Rolling encoder version mismatch")
        hcols = _cols(anchors, "h_")
        if len(hcols) != manifest["h_dim"]:
            raise ValueError("Rolling embedding dimension mismatch")
        anchor_times = pd.to_datetime(anchors["anchor_time"])
        if (anchor_times <= pd.Timestamp(manifest["fit_max_anchor"])).any():
            raise ValueError("Rolling anchor precedes geometry fit cutoff")
        if anchors["pit_basis"].nunique() != 1 or anchors["pit_basis"].iloc[0] != manifest["pit_basis"]:
            raise ValueError("Rolling source basis mismatch")
        main_time = main.set_index(["application_id", "product"])["application_time"]
        parent_keys = pd.MultiIndex.from_arrays([anchors["parent_application_id"], anchors["product"]])
        parent_times = pd.to_datetime(parent_keys.map(main_time))
        if parent_times.isna().any() or (anchor_times >= parent_times).any():
            raise ValueError("Rolling anchor is missing its parent or is not earlier than application")
        groups = {key: group for key, group in anchors.groupby(["parent_application_id", "product"], sort=False)}
    features = []
    for app in main.itertuples(index=False):
        group = groups.get((app.application_id, app.product))
        if group is None:
            values = _path_features(np.empty((0, len(hcols))), np.array([]),
                                    ref["h_centers"], float(ref["h_scale"]), "scr_rolling_h")
        else:
            group = group.dropna(subset=hcols)
            timestamps = pd.to_datetime(group["anchor_time"])
            month_number = timestamps.dt.year.to_numpy() * 12 + timestamps.dt.month.to_numpy()
            values = _path_features(group[hcols].to_numpy(np.float32), month_number,
                                    ref["h_centers"], float(ref["h_scale"]), "scr_rolling_h")
        features.append(values)
    output = pd.concat([main[["application_id", "product"]].reset_index(drop=True),
                        pd.DataFrame(features)], axis=1)
    output["geometry_version"] = manifest["version"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(out_path, index=False)
    return {"applications": len(output), "feature_columns": list(output.columns[2:-1])}


# ==================== stability.py ====================

"""Cross-retrain geometry checks on a shared, pre-cutoff anchor panel."""


import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors


def compare_embeddings(left: pd.DataFrame, right: pd.DataFrame, *,
                       keys: list[str], prefix: str, max_points: int = 5000,
                       neighbors: int = 5, seed: int = 17) -> dict:
    cols = sorted(c for c in left if c.startswith(prefix) and c[len(prefix):].isdigit())
    if not cols or not set(cols) <= set(right):
        raise ValueError("Embedding coordinate sets differ")
    a = left[keys + cols].dropna().merge(right[keys + cols].dropna(), on=keys,
                                          validate="one_to_one", suffixes=("_a", "_b"))
    if len(a) < max(neighbors + 2, 4):
        raise ValueError("Too few shared anchor embeddings")
    rng = np.random.default_rng(seed)
    if len(a) > max_points:
        a = a.iloc[rng.choice(len(a), max_points, replace=False)].reset_index(drop=True)
    x = a[[f"{c}_a" for c in cols]].to_numpy(float)
    y = a[[f"{c}_b" for c in cols]].to_numpy(float)
    xc, yc = x - x.mean(0), y - y.mean(0)
    rotation, _ = orthogonal_procrustes(xc, yc)
    procrustes = float(np.linalg.norm(xc @ rotation - yc) / max(np.linalg.norm(yc), 1e-12))
    pairs = rng.integers(0, len(a), size=(min(20000, len(a) * 8), 2))
    dx = np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1)
    dy = np.linalg.norm(y[pairs[:, 0]] - y[pairs[:, 1]], axis=1)
    distance_rank = float(spearmanr(dx, dy).statistic)
    k = min(neighbors, len(a) - 1)
    nx = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x, return_distance=False)[:, 1:]
    ny = NearestNeighbors(n_neighbors=k + 1).fit(y).kneighbors(y, return_distance=False)[:, 1:]
    overlap = float(np.mean([len(set(row_x) & set(row_y)) / k for row_x, row_y in zip(nx, ny)]))
    return {"anchors": len(a), "procrustes_residual": procrustes,
            "pairwise_distance_spearman": distance_rank, "neighbor_overlap": overlap}


def compare_feature_ranks(left: pd.DataFrame, right: pd.DataFrame, *,
                          keys: list[str], feature_columns: list[str]) -> dict:
    if not feature_columns:
        raise ValueError("Select matched geometry features")
    matched = left[keys + feature_columns].merge(right[keys + feature_columns], on=keys,
                                                  validate="one_to_one", suffixes=("_a", "_b"))
    result = {}
    for feature in feature_columns:
        a, b = matched[f"{feature}_a"], matched[f"{feature}_b"]
        valid = a.notna() & b.notna()
        if valid.sum() < 4:
            result[feature] = {"n": int(valid.sum()), "spearman": None, "decile_agreement": None}
            continue
        ranks_a = a[valid].rank(pct=True).to_numpy()
        ranks_b = b[valid].rank(pct=True).to_numpy()
        result[feature] = {
            "n": int(valid.sum()), "spearman": float(spearmanr(a[valid], b[valid]).statistic),
            "decile_agreement": float(np.mean(np.minimum(9, (ranks_a * 10).astype(int)) ==
                                              np.minimum(9, (ranks_b * 10).astype(int)))),
        }
    return result


# ==================== evaluation.py ====================

"""Matched-population LightGBM experiment ladder and paired OOT evaluation."""


import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve


KEY = ["application_id", "product"]
EVAL_META = {"application_id", "product", "person_id", "application_time", "split",
        "target_value", "target_provenance", "customer_status", "coverage_status",
        "pit_basis", "authorization_status", "expected_split", "spine_duplicate_count"}


def _merge(base: pd.DataFrame, path: str, columns: list[str], name: str) -> pd.DataFrame:
    addon = pd.read_parquet(path)
    missing = set(KEY + columns) - set(addon)
    if missing:
        raise ValueError(f"{name} lacks {sorted(missing)}")
    if addon[KEY].duplicated().any():
        raise ValueError(f"{name} has duplicate application keys")
    merged = base.merge(addon[KEY + columns], on=KEY, how="left", validate="one_to_one", indicator=True)
    if not merged["_merge"].eq("both").all() or len(merged) != len(base):
        raise ValueError(f"{name} does not match the frozen audience")
    return merged.drop(columns="_merge")


def _metric(y: np.ndarray, prediction: np.ndarray) -> dict:
    if len(np.unique(y)) < 2:
        return {"n": len(y), "auc": None, "gini": None, "ks": None, "brier": None}
    auc = roc_auc_score(y, prediction)
    fpr, tpr, _ = roc_curve(y, prediction)
    return {"n": len(y), "auc": float(auc), "gini": float(2 * auc - 1),
            "ks": float(np.max(tpr - fpr)), "brier": float(brier_score_loss(y, prediction))}


def _paired_ci(y, p0, p1, persons, months, *, repeats=200, seed=17) -> list[float] | None:
    if len(np.unique(y)) < 2:
        return None
    rng = np.random.default_rng(seed)
    # Factorize once: repeated applications for a person within an OOT month
    # stay together. Avoid a per-person scan of the full audience.
    cluster = pd.MultiIndex.from_arrays([months, persons])
    codes, unique_clusters = pd.factorize(cluster, sort=False)
    order = np.argsort(codes, kind="stable")
    lengths = np.bincount(codes, minlength=len(unique_clusters))
    starts = np.r_[0, np.cumsum(lengths[:-1])]
    cluster_months = np.asarray(unique_clusters.get_level_values(0))
    month_pools = [np.flatnonzero(cluster_months == month)
                   for month in np.unique(cluster_months)]
    deltas = []
    for _ in range(repeats):
        sampled_clusters = np.concatenate([
            pool[rng.integers(0, len(pool), size=len(pool))] for pool in month_pools
        ])
        sampled_lengths = lengths[sampled_clusters]
        expanded = np.repeat(sampled_clusters, sampled_lengths)
        local_position = np.arange(len(expanded)) - np.repeat(
            np.cumsum(sampled_lengths) - sampled_lengths, sampled_lengths)
        sample = order[starts[expanded] + local_position]
        if len(np.unique(y[sample])) == 2:
            deltas.append(2 * (roc_auc_score(y[sample], p1[sample]) - roc_auc_score(y[sample], p0[sample])))
    return [float(v) for v in np.quantile(deltas, [0.025, 0.975])] if len(deltas) >= repeats // 2 else None


def _feature_frame(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if missing := set(columns) - set(frame):
        raise ValueError(f"Missing model features: {sorted(missing)}")
    x = frame[columns].copy()
    for column in x:
        if x[column].dtype == object or str(x[column].dtype) == "string":
            x[column] = x[column].astype("category")
    return x


def temporal_probe(incumbent_path: str, app_embeddings: dict[str, str],
                   baseline_columns: list[str], *, product: str,
                   validation_month: str, train_provenances: list[str],
                   model_params: dict | None = None) -> dict:
    """Choose a temporal variant on train-period validation only."""
    base = pd.read_parquet(incumbent_path)
    base = base.loc[base["product"].eq(product)].reset_index(drop=True)
    if base.empty or base[KEY].duplicated().any():
        raise ValueError("Invalid incumbent population")
    base["application_month"] = pd.to_datetime(base["application_time"]).dt.to_period("M").astype(str)
    dev = (base["split"].eq("TRAIN") & base["application_month"].lt(validation_month) &
           base["target_provenance"].isin(train_provenances) & base["target_value"].notna())
    val = (base["split"].eq("TRAIN") & base["application_month"].eq(validation_month) &
           base["target_provenance"].isin(train_provenances) & base["target_value"].notna())
    if not dev.any() or not val.any():
        raise ValueError("Temporal probe requires development and validation rows")
    params = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 31,
              "min_child_samples": 40, "random_state": 17, "n_jobs": 4, "verbosity": -1}
    if model_params:
        params.update(model_params)
    baseline_x = _feature_frame(base, baseline_columns)
    baseline_model = lgb.LGBMClassifier(**params)
    baseline_model.fit(baseline_x.loc[dev], base.loc[dev, "target_value"])
    baseline_pred = baseline_model.predict_proba(baseline_x.loc[val])[:, 1]
    baseline_metric = _metric(base.loc[val, "target_value"].to_numpy(), baseline_pred)
    report = {}
    for variant, path in app_embeddings.items():
        app = pd.read_parquet(path)
        hcols = sorted(c for c in app if c.startswith("h_") and c[2:].isdigit())
        joined = _merge(base, path, hcols, f"{variant} embeddings")
        features = baseline_columns + hcols
        x = _feature_frame(joined, features)
        model = lgb.LGBMClassifier(**params)
        model.fit(x.loc[dev], joined.loc[dev, "target_value"])
        pred = model.predict_proba(x.loc[val])[:, 1]
        report[variant] = _metric(joined.loc[val, "target_value"].to_numpy(), pred)
        report[variant]["missing_embedding_rate"] = float(joined[hcols].isna().all(axis=1).mean())
        if report[variant]["gini"] is not None and baseline_metric["gini"] is not None:
            report[variant]["delta_gini_vs_baseline"] = report[variant]["gini"] - baseline_metric["gini"]
    return {"product": product, "validation_month": validation_month,
            "baseline": baseline_metric, "variants": report}


def run_ladder(incumbent_path: str, conventional_path: str, app_path: str,
               geometry_path: str, geometry_manifest_path: str, out_dir: str,
               baseline_columns: list[str], *, product: str,
               train_provenances: list[str], validation_month: str,
               rolling_path: str | None = None, n_bootstrap: int = 200,
               model_params: dict | None = None,
               decision_threshold: float | None = None,
               minimum_delta_gini: float | None = None) -> dict:
    if not baseline_columns or any(c in EVAL_META for c in baseline_columns):
        raise ValueError("baseline_columns must name only incumbent predictors")
    base = pd.read_parquet(incumbent_path)
    base = base.loc[base["product"].eq(product)].copy()
    if base.empty or base[KEY].duplicated().any():
        raise ValueError("Empty or duplicate incumbent application population")
    required = set(KEY) | {"person_id", "application_time", "split", "target_value", "target_provenance"}
    if required - set(base):
        raise ValueError("Incumbent file lacks evaluation metadata")
    conventional = pd.read_parquet(conventional_path)
    conventional_columns = [c for c in conventional if c not in KEY]
    base = _merge(base, conventional_path, conventional_columns, "conventional SCR")
    app = pd.read_parquet(app_path)
    raw_columns = sorted(c for c in app if c.startswith("h_") and c[2:].isdigit())
    extra_meta = [c for c in ("coverage_status", "customer_status", "pit_basis") if c not in base]
    base = _merge(base, app_path, raw_columns + extra_meta, "application embeddings")
    geom_manifest = json.loads(Path(geometry_manifest_path).read_text(encoding="utf-8"))
    blocks = geom_manifest["feature_groups"]
    geometry_columns = blocks["static_geometry"] + blocks["reference_trajectory"]
    base = _merge(base, geometry_path, geometry_columns, "geometry")
    rolling_columns = []
    if rolling_path:
        rolling = pd.read_parquet(rolling_path)
        rolling_columns = [c for c in rolling if c.startswith("scr_rolling_h_")]
        base = _merge(base, rolling_path, rolling_columns, "rolling geometry")
    base["application_time"] = pd.to_datetime(base["application_time"])
    base["application_month"] = base["application_time"].dt.to_period("M").astype(str)
    if not base["split"].isin(["TRAIN", "OOT"]).all():
        raise ValueError("Unexpected split in incumbent population")
    valid_train = base["split"].eq("TRAIN") & base["target_provenance"].isin(train_provenances) & base["target_value"].notna()
    development = valid_train & base["application_month"].lt(validation_month)
    validation = valid_train & base["application_month"].eq(validation_month)
    oot = base["split"].eq("OOT") & base["target_provenance"].eq("OBSERVED") & base["target_value"].notna()
    if min(development.sum(), validation.sum(), oot.sum()) == 0:
        raise ValueError("Empty development, validation or observed OOT cohort")
    if not base.loc[valid_train | oot, "target_value"].isin([0, 1]).all():
        raise ValueError("Target must be an already constructed binary product-specific label")
    designs = {
        "B0": baseline_columns,
        "B1": baseline_columns + conventional_columns,
        "B2": baseline_columns + blocks["static_geometry"],
        "B3": baseline_columns + conventional_columns + blocks["static_geometry"],
        "B4": baseline_columns + conventional_columns + blocks["static_geometry"] + blocks["reference_trajectory"],
        "B6": baseline_columns + conventional_columns + raw_columns,
    }
    if rolling_columns:
        designs["B5"] = baseline_columns + conventional_columns + blocks["static_geometry"] + rolling_columns
    params = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31,
              "min_child_samples": 40, "random_state": 17, "n_jobs": 4, "verbosity": -1}
    if model_params:
        params.update(model_params)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores = {}
    predictions = {}
    for name, columns in designs.items():
        if len(columns) != len(set(columns)):
            raise ValueError(f"Repeated feature in {name}")
        x = _feature_frame(base, columns)
        model = lgb.LGBMClassifier(**params)
        training_started = time.perf_counter()
        model.fit(x.loc[development], base.loc[development, "target_value"],
                  eval_set=[(x.loc[validation], base.loc[validation, "target_value"])],
                  eval_metric="auc",
                  callbacks=[lgb.early_stopping(30, verbose=False)])
        best = model.best_iteration_ or params["n_estimators"]
        validation_pred = model.predict_proba(x.loc[validation])[:, 1]
        final = lgb.LGBMClassifier(**{**params, "n_estimators": best})
        final.fit(x.loc[valid_train], base.loc[valid_train, "target_value"])
        training_seconds = time.perf_counter() - training_started
        scoring_started = time.perf_counter()
        oot_pred = final.predict_proba(x.loc[oot])[:, 1]
        scoring_seconds = time.perf_counter() - scoring_started
        predictions[name] = oot_pred
        scores[name] = {"validation": _metric(base.loc[validation, "target_value"].to_numpy(), validation_pred),
                        "oot_observed": _metric(base.loc[oot, "target_value"].to_numpy(), oot_pred),
                        "best_iteration": best, "n_features": len(columns),
                        "training_seconds": training_seconds,
                        "oot_scoring_seconds": scoring_seconds,
                        "feature_columns": columns}
        final.booster_.save_model(str(out / f"{name}.txt"))
    observed = base.loc[oot, KEY + ["person_id", "application_month", "target_value"]].copy()
    for column in ("coverage_status", "customer_status"):
        if column in base:
            observed[column] = base.loc[oot, column].to_numpy()
    for name, values in predictions.items():
        observed[f"score_{name}"] = values
    observed.to_parquet(out / "oot_predictions.parquet", index=False)
    y = observed["target_value"].to_numpy()
    people = observed["person_id"].astype(str).to_numpy()
    months = observed["application_month"].to_numpy()
    for name in scores:
        scores[name]["oot_by_month"] = {
            month: _metric(group["target_value"].to_numpy(), group[f"score_{name}"].to_numpy())
            for month, group in observed.groupby("application_month")
        }
        for segment in ("coverage_status", "customer_status"):
            if segment in observed:
                scores[name][f"oot_by_{segment}"] = {
                    str(value): _metric(group["target_value"].to_numpy(), group[f"score_{name}"].to_numpy())
                    for value, group in observed.groupby(segment, dropna=False)
                }
        if name != "B0":
            reference = "B3" if name in {"B4", "B5"} else ("B1" if name in {"B3", "B6"} else "B0")
            scores[name]["paired_delta_gini_vs"] = reference
            scores[name]["paired_delta_gini_ci"] = _paired_ci(y, predictions[reference], predictions[name],
                                                                 people, months, repeats=n_bootstrap)
            if minimum_delta_gini is not None:
                point_delta = scores[name]["oot_observed"]["gini"] - scores[reference]["oot_observed"]["gini"]
                interval = scores[name]["paired_delta_gini_ci"]
                scores[name]["statistical_economic_screen"] = bool(
                    interval is not None and interval[0] > 0 and point_delta >= minimum_delta_gini)
            base_band = np.minimum(9, (observed["score_B0"].rank(pct=True).to_numpy() * 10).astype(int))
            new_band = np.minimum(9, (observed[f"score_{name}"].rank(pct=True).to_numpy() * 10).astype(int))
            scores[name]["oot_decile_movement_rate_vs_B0"] = float(np.mean(base_band != new_band))
            if decision_threshold is not None:
                scores[name]["oot_threshold_crossing_rate_vs_B0"] = float(np.mean(
                    (predictions["B0"] >= decision_threshold) != (predictions[name] >= decision_threshold)))
    report = {"product": product, "population": len(base), "development": int(development.sum()),
              "validation": int(validation.sum()), "oot_observed": int(oot.sum()),
              "train_provenances": train_provenances, "validation_month": validation_month,
              "minimum_delta_gini": minimum_delta_gini, "decision_threshold": decision_threshold,
              "models": scores}
    (out / "scorecard.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ==================== demo.py ====================

"""Small synthetic-only fixtures for notebook execution tests."""


from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd


def _rows(application_id, person_id, when, product, split, target, *,
          parent=None, anchor_time=None, seed=0):
    result = []
    for age in (1, 2, 3, 4):
        for record in (0, 1):
            amount = 100 + (seed % 17) * 11 + age * 4 + record * 7
            overdue = float((seed + age + record) % 8)
            result.append({
                "application_id": application_id, "parent_application_id": parent,
                "person_id": person_id, "application_time": when,
                "anchor_time": anchor_time, "product": product, "split": split,
                "expected_split": split, "spine_duplicate_count": 1,
                "pit_basis": "ASSUMED_CONSULTATION",
                "authorization_status": "ASSUMED_FROM_SCR_EVENT",
                "target_value": target,
                "target_provenance": "UNLABELED" if target is None else "OBSERVED",
                "customer_status": "CUSTOMER" if seed % 2 else "NONCUSTOMER",
                "coverage_status": "USABLE", "report_months": 4,
                "no_report_months": 0, "no_exposure_months": 0,
                "event_id": f"{application_id}_event_{age}",
                "scr_ref_month": (when.to_period("M") - age).strftime("%Y%m"),
                "available_at": when - timedelta(days=1),
                "replaced_at": pd.NaT, "snapshot_status": "REPORT",
                "source_partition": "20250101", "acquisition": "Consulta Lote",
                "protocol": "123", "consultation_raw": str(when - timedelta(days=1)),
                "record_key": f"{application_id}_record_{age}_{record}",
                "modality": "202" if record else "203",
                "institution": "96" if seed % 2 else "42",
                "origin": "M", "balance_current": float(amount),
                "balance_overdue": overdue,
            })
    return result


def make_demo_data(root: str, *, applicants_per_product_month: int = 16) -> dict:
    """Create labelled synthetic data; never interpret its metrics as POC results."""
    out = Path(root)
    out.mkdir(parents=True, exist_ok=True)
    fit = []
    fit_time = pd.Timestamp("2024-12-15 12:00:00")
    for i in range(64):
        fit.extend(_rows(f"FIT_{i}", f"FIT_PERSON_{i}", fit_time, "PRETRAIN", "FIT", None, seed=i))
    fit_path = out / "fit.parquet"
    pd.DataFrame(fit).to_parquet(fit_path, index=False)
    score = []
    anchors = []
    incumbent = []
    rng = np.random.default_rng(17)
    for month in range(1, 9):
        when = pd.Timestamp(f"2025-{month:02d}-15 12:00:00")
        split = "TRAIN" if month <= 5 else "OOT"
        for product in ("CREDIARIO", "CONSIG_EP"):
            for i in range(applicants_per_product_month):
                app_id = f"{product}_{month}_{i}"
                person = f"PERSON_{product}_{i}"
                risk = 0.2 * (i % 4) + 0.05 * month + 0.15 * (product == "CONSIG_EP")
                target = int(rng.random() < 0.15 + risk / 2)
                score.extend(_rows(app_id, person, when, product, split, target,
                                   seed=i + month * 11))
                incumbent.append({"application_id": app_id, "product": product,
                                  "person_id": person, "application_time": when,
                                  "split": split, "target_value": target,
                                  "target_provenance": "OBSERVED",
                                  "customer_status": "CUSTOMER" if i % 2 else "NONCUSTOMER",
                                  "incumbent_score_a": float(risk + rng.normal(0, 0.2)),
                                  "incumbent_score_b": float(i % 5)})
                for offset in (1, 2, 3):
                    anchor = when - pd.DateOffset(months=offset)
                    if anchor <= fit_time:
                        continue
                    anchors.extend(_rows(f"{app_id}__anchor_{offset}", person, anchor,
                                         product, split, None, parent=app_id,
                                         anchor_time=anchor, seed=i + month * 11 - offset))
    score_path = out / "applications.parquet"
    anchor_path = out / "anchors.parquet"
    incumbent_path = out / "incumbent.parquet"
    pd.DataFrame(score).to_parquet(score_path, index=False)
    pd.DataFrame(anchors).to_parquet(anchor_path, index=False)
    pd.DataFrame(incumbent).to_parquet(incumbent_path, index=False)
    return {"fit_raw": str(fit_path), "application_raw": str(score_path),
            "anchor_raw": str(anchor_path), "incumbent": str(incumbent_path),
            "earliest_application": "2025-01-01T00:00:00", "validation_month": "2025-05"}


# ==================== io.py ====================

"""Streaming Parquet concatenation for bounded application buckets."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def combine_parquet(paths: list[str], output: str, batch_size: int = 65536) -> str:
    if not paths:
        raise ValueError("No Parquet inputs")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for path in paths:
            source = pq.ParquetFile(path)
            for batch in source.iter_batches(batch_size=batch_size):
                table = pa.Table.from_batches([batch])
                if writer is None:
                    writer = pq.ParquetWriter(target, table.schema, compression="snappy")
                else:
                    table = table.cast(writer.schema)
                writer.write_table(table)
        if writer is None:
            raise ValueError("All Parquet inputs were empty")
    finally:
        if writer is not None:
            writer.close()
    return str(target)


# ==================== athena.py ====================

"""Optional AWS execution and Parquet retrieval for rendered Athena UNLOAD SQL."""


import time
from pathlib import Path
from urllib.parse import urlparse


def _client(service: str, region: str | None = None):
    try:
        import boto3
    except ImportError as exc:
        raise RuntimeError("Install scr-repr-poc[aws] to execute Athena queries") from exc
    return boto3.client(service, region_name=region)


def execute_unload(sql: str, *, workgroup: str, query_result_s3: str,
                   region: str | None = None, timeout_seconds: int = 3600) -> str:
    if not sql.lstrip().upper().startswith("UNLOAD ("):
        raise ValueError("Only rendered UNLOAD statements are accepted")
    athena = _client("athena", region)
    execution_id = athena.start_query_execution(
        QueryString=sql,
        WorkGroup=workgroup,
        ResultConfiguration={"OutputLocation": query_result_s3},
    )["QueryExecutionId"]
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        status = athena.get_query_execution(QueryExecutionId=execution_id)["QueryExecution"]["Status"]
        state = status["State"]
        if state == "SUCCEEDED":
            return execution_id
        if state in {"FAILED", "CANCELLED"}:
            raise RuntimeError(f"Athena {state}: {status.get('StateChangeReason', 'no reason returned')}")
        time.sleep(5)
    raise TimeoutError(f"Athena query {execution_id} still running after {timeout_seconds}s")


def download_parquet_prefix(s3_prefix: str, local_dir: str, *,
                            region: str | None = None) -> list[str]:
    parsed = urlparse(s3_prefix)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.endswith("/"):
        raise ValueError("Expected s3://bucket/prefix/")
    s3 = _client("s3", region)
    prefix = parsed.path.lstrip("/")
    root = Path(local_dir)
    root.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=parsed.netloc, Prefix=prefix):
        for item in page.get("Contents", []):
            key = item["Key"]
            if not key.endswith(".parquet"):
                continue
            relative = Path(key[len(prefix):])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unexpected S3 object key outside requested prefix")
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(parsed.netloc, key, str(target))
            downloaded.append(str(target))
    if not downloaded:
        raise ValueError("No Parquet files under Athena output prefix")
    return downloaded


# ==================== cli.py ====================

"""Command line entry points."""


import argparse
import json



def main() -> None:
    parser = argparse.ArgumentParser(prog="scr-features")
    sub = parser.add_subparsers(dest="command", required=True)
    render = sub.add_parser("render-sql")
    render.add_argument("--config", required=True)
    render.add_argument("--month", required=True)
    render.add_argument("--output-s3", required=True)
    render.add_argument("--bucket-count", type=int, default=1)
    render.add_argument("--bucket-index", type=int, default=0)
    render.add_argument("--partitioned-buckets", type=int, default=0)
    render_fit = sub.add_parser("render-fit-sql")
    render_fit.add_argument("--config", required=True)
    render_fit.add_argument("--anchor", required=True)
    render_fit.add_argument("--earliest-application", required=True)
    render_fit.add_argument("--sample-mod", type=int, default=1000)
    render_fit.add_argument("--output-s3", required=True)
    render_anchor = sub.add_parser("render-anchor-sql")
    render_anchor.add_argument("--config", required=True)
    render_anchor.add_argument("--month", required=True)
    render_anchor.add_argument("--offset-months", type=int, required=True)
    render_anchor.add_argument("--fit-cutoff", required=True)
    render_anchor.add_argument("--output-s3", required=True)
    render_anchor.add_argument("--bucket-count", type=int, default=1)
    render_anchor.add_argument("--bucket-index", type=int, default=0)
    render_anchor.add_argument("--partitioned-buckets", type=int, default=0)
    fit_cmd = sub.add_parser("fit")
    fit_cmd.add_argument("--raw", required=True)
    fit_cmd.add_argument("--earliest-application", required=True)
    fit_cmd.add_argument("--out", required=True)
    fit_cmd.add_argument("--history-months", type=int, default=12)
    fit_cmd.add_argument("--dimensions", type=int, default=16)
    fit_cmd.add_argument("--clusters", type=int, default=8)
    fit_cmd.add_argument("--encoder", choices=["autoencoder", "pca"], default="autoencoder")
    fit_cmd.add_argument("--max-fit-anchors", type=int, default=100000)
    score_cmd = sub.add_parser("score")
    score_cmd.add_argument("--raw", required=True)
    score_cmd.add_argument("--model", required=True)
    score_cmd.add_argument("--out", required=True)
    audit_cmd = sub.add_parser("audit")
    audit_cmd.add_argument("--features", required=True)
    args = parser.parse_args()
    if args.command == "render-sql":
        print(render_sql(load_config(args.config), args.month, args.output_s3,
                         bucket_count=args.bucket_count, bucket_index=args.bucket_index,
                         partitioned_buckets=args.partitioned_buckets))
    elif args.command == "render-fit-sql":
        print(render_fit_sql(load_config(args.config), args.anchor,
                             args.earliest_application, args.output_s3,
                             sample_mod=args.sample_mod))
    elif args.command == "render-anchor-sql":
        print(render_anchor_sql(load_config(args.config), args.month, args.offset_months,
                                args.fit_cutoff, args.output_s3,
                                bucket_count=args.bucket_count, bucket_index=args.bucket_index,
                                partitioned_buckets=args.partitioned_buckets))
    elif args.command == "fit":
        print(json.dumps(fit(args.raw, args.earliest_application, args.out,
                             history_months=args.history_months, dimensions=args.dimensions,
                             clusters=args.clusters, encoder_type=args.encoder,
                             max_fit_anchors=args.max_fit_anchors), indent=2))
    elif args.command == "score":
        print(json.dumps(score(args.raw, args.model, args.out), indent=2))
    else:
        print(json.dumps(audit(args.features), indent=2, default=str))
