-- I/M origin audit for db_corp_dadoscadastrais_gerirriscobacen_sor_01.risco_bacen_scr_ii.
-- Run ONE statement at a time in Athena. Replace REPLACE_SCRATCH_DB and the S3
-- location with a scratch database and a NEW EMPTY output prefix. The pilot
-- uses the observed 20250101 partition and a deterministic 0.1% person sample.
-- Repeat with other verified partitions and acquisition families before
-- generalizing. The person hash reduces rows to aggregate, not bytes scanned.
-- No query here establishes the business definition of I/M or bank availability.

-- 0. Read the physical DDL. Obtain the I/M, institution and balance definitions
-- from the SCR source owner/data dictionary; column names alone are insufficient.
SHOW CREATE TABLE db_corp_dadoscadastrais_gerirriscobacen_sor_01.risco_bacen_scr_ii;

-- 1. Materialize a bounded, reusable sample. Preserve exact consultation
-- strings and all protocol families; do not mix them during interpretation.
CREATE TABLE REPLACE_SCRATCH_DB.scr_im_audit_20250101_sample
WITH (
    format = 'PARQUET',
    external_location = 's3://REPLACE_BUCKET/REPLACE_NEW_EMPTY_PREFIX/'
) AS
SELECT
    CAST(cod_idef_pess AS VARCHAR) AS person_id,
    CAST(txt_ano_mes_risc_bace AS VARCHAR) AS scr_ref_month,
    CAST(anomesdia AS VARCHAR) AS source_partition,
    CAST(cod_apla_risc_bace AS VARCHAR) AS acquisition,
    CAST(cod_prco_risc_bace AS VARCHAR) AS protocol,
    CASE WHEN TRY_CAST(cod_prco_risc_bace AS BIGINT) IS NOT NULL
         THEN 'NUMERIC' ELSE CAST(cod_prco_risc_bace AS VARCHAR)
    END AS protocol_group,
    CAST(dat_hor_cslt_risc_bace AS VARCHAR) AS consultation_raw,
    COALESCE(
        TRY(DATE_PARSE(dat_hor_cslt_risc_bace, '%Y-%m-%d %H:%i:%s')),
        TRY(DATE_PARSE(dat_hor_cslt_risc_bace, '%d.%m.%Y%H:%i:%s')),
        TRY(DATE_PARSE(dat_hor_cslt_risc_bace, '%d.%m.%Y %H:%i:%s'))
    ) AS consultation_ts,
    CAST(cod_moda_cred_risc_bace AS VARCHAR) AS modality,
    CAST(cod_inst_finn_risc_bace AS VARCHAR) AS institution,
    CAST(cod_chav_risc_bace AS VARCHAR) AS record_key,
    CAST(cod_orig_risc_bace AS VARCHAR) AS origin,
    CAST(vlr_totl_cred_vncr_risc AS DOUBLE) AS balance_current,
    CAST(vlr_totl_cred_vncd_risc AS DOUBLE) AS balance_overdue
FROM db_corp_dadoscadastrais_gerirriscobacen_sor_01.risco_bacen_scr_ii
WHERE anomesdia = '20250101'
  AND cod_idef_pess IS NOT NULL
  AND CAST(cod_orig_risc_bace AS VARCHAR) IN ('I', 'M')
  AND MOD(
      FROM_BASE(SUBSTR(TO_HEX(MD5(TO_UTF8(CAST(cod_idef_pess AS VARCHAR)))), 1, 8), 16),
      1000
  ) = 0;

-- 2. Taxonomy and coverage. The sums below are RAW diagnostic sums, not a
-- portfolio total: an institution or origin bucket may already be aggregated.
-- In particular, do not transfer any meaning of institution code 99 from a
-- different analytical table to SCR II without a source-owner confirmation.
SELECT
    origin, acquisition, protocol_group, institution,
    COUNT(*) AS record_rows,
    APPROX_DISTINCT(person_id) AS approx_people,
    COUNT_IF(consultation_ts IS NULL) AS unparseable_consultation_rows,
    COUNT_IF(balance_current IS NULL) AS null_current_rows,
    COUNT_IF(balance_overdue IS NULL) AS null_overdue_rows,
    SUM(balance_current) AS raw_current_sum,
    SUM(balance_overdue) AS raw_overdue_sum
FROM REPLACE_SCRATCH_DB.scr_im_audit_20250101_sample
GROUP BY origin, acquisition, protocol_group, institution
ORDER BY acquisition, protocol_group, institution, origin;

-- 3. Matched snapshot / modality / institution comparison. Snapshot identity
-- uses person, SCR reference month, physical partition, acquisition, protocol
-- and original consultation string. Risk keys are intentionally NOT used as
-- cross-origin join keys: their stability across origins is unverified.
WITH per_origin AS (
    SELECT person_id, scr_ref_month, source_partition, acquisition,
           protocol, protocol_group, consultation_raw, modality, institution,
           origin, COUNT(*) AS record_rows,
           SUM(balance_current) AS current_sum,
           SUM(balance_overdue) AS overdue_sum
    FROM REPLACE_SCRATCH_DB.scr_im_audit_20250101_sample
    GROUP BY person_id, scr_ref_month, source_partition, acquisition,
             protocol, protocol_group, consultation_raw, modality, institution,
             origin
), paired AS (
    SELECT person_id, scr_ref_month, source_partition, acquisition,
           protocol, protocol_group, consultation_raw, modality, institution,
           MAX(CASE WHEN origin = 'I' THEN record_rows END) AS i_rows,
           MAX(CASE WHEN origin = 'M' THEN record_rows END) AS m_rows,
           MAX(CASE WHEN origin = 'I' THEN current_sum END) AS i_current,
           MAX(CASE WHEN origin = 'M' THEN current_sum END) AS m_current,
           MAX(CASE WHEN origin = 'I' THEN overdue_sum END) AS i_overdue,
           MAX(CASE WHEN origin = 'M' THEN overdue_sum END) AS m_overdue
    FROM per_origin
    GROUP BY person_id, scr_ref_month, source_partition, acquisition,
             protocol, protocol_group, consultation_raw, modality, institution
)
SELECT acquisition, protocol_group, institution,
       COUNT(*) AS snapshot_modality_institution_groups,
       COUNT_IF(i_rows IS NOT NULL AND m_rows IS NOT NULL) AS both_origins,
       COUNT_IF(i_rows IS NOT NULL AND m_rows IS NULL) AS i_only,
       COUNT_IF(i_rows IS NULL AND m_rows IS NOT NULL) AS m_only,
       COUNT_IF(i_current IS NOT NULL AND m_current IS NOT NULL
                AND ABS(m_current - i_current) < 0.01) AS equal_current_within_cent,
       COUNT_IF(i_current IS NOT NULL AND m_current IS NOT NULL
                AND m_current < i_current - 0.01) AS m_current_below_i,
       COUNT_IF(i_overdue IS NOT NULL AND m_overdue IS NOT NULL
                AND m_overdue < i_overdue - 0.01) AS m_overdue_below_i,
       APPROX_PERCENTILE(
           CASE WHEN i_current IS NOT NULL AND m_current IS NOT NULL
                THEN m_current - i_current END, 0.5
       ) AS median_m_minus_i_current
FROM paired
GROUP BY acquisition, protocol_group, institution
ORDER BY acquisition, protocol_group, institution;

-- 4. Exact candidate-key overlap. This is a separate diagnostic: identical
-- keys/amounts under I and M suggest possible duplication, but different keys
-- do not prove that the exposures are disjoint.
WITH keyed AS (
    SELECT person_id, scr_ref_month, source_partition, acquisition,
           protocol, protocol_group, consultation_raw, modality, institution,
           record_key,
           COUNT_IF(origin = 'I') AS i_rows,
           COUNT_IF(origin = 'M') AS m_rows,
           MAX(CASE WHEN origin = 'I' THEN balance_current END) AS i_current,
           MAX(CASE WHEN origin = 'M' THEN balance_current END) AS m_current
    FROM REPLACE_SCRATCH_DB.scr_im_audit_20250101_sample
    WHERE record_key IS NOT NULL
    GROUP BY person_id, scr_ref_month, source_partition, acquisition,
             protocol, protocol_group, consultation_raw, modality, institution,
             record_key
)
SELECT acquisition, protocol_group, institution,
       COUNT(*) AS candidate_keys,
       COUNT_IF(i_rows > 0 AND m_rows > 0) AS keys_in_both_origins,
       COUNT_IF(i_rows > 1 OR m_rows > 1) AS repeated_keys_within_origin,
       COUNT_IF(i_rows > 0 AND m_rows > 0
                AND i_current IS NOT NULL AND m_current IS NOT NULL
                AND ABS(i_current - m_current) < 0.01) AS matching_current_keys
FROM keyed
GROUP BY acquisition, protocol_group, institution
ORDER BY acquisition, protocol_group, institution;

-- 5. Observed consultation timing by person and reference month. The earliest
-- parsed consultation in THIS sampled partition is not necessarily first bank
-- availability. A later partition or an upstream archive may change the result.
WITH first_seen AS (
    SELECT person_id, scr_ref_month, origin,
           MIN(consultation_ts) AS first_consultation_ts
    FROM REPLACE_SCRATCH_DB.scr_im_audit_20250101_sample
    WHERE consultation_ts IS NOT NULL
    GROUP BY person_id, scr_ref_month, origin
), paired AS (
    SELECT person_id, scr_ref_month,
           MAX(CASE WHEN origin = 'I' THEN first_consultation_ts END) AS first_i,
           MAX(CASE WHEN origin = 'M' THEN first_consultation_ts END) AS first_m
    FROM first_seen
    GROUP BY person_id, scr_ref_month
)
SELECT scr_ref_month,
       COUNT(*) AS sampled_person_reference_months,
       COUNT_IF(first_i IS NOT NULL AND first_m IS NOT NULL) AS both_origins,
       COUNT_IF(first_i IS NOT NULL AND first_m IS NULL) AS i_only,
       COUNT_IF(first_i IS NULL AND first_m IS NOT NULL) AS m_only,
       COUNT_IF(first_i = first_m) AS same_first_consultation_time,
       APPROX_PERCENTILE(
           CASE WHEN first_i IS NOT NULL AND first_m IS NOT NULL
                THEN DATE_DIFF('day', first_i, first_m) END, 0.5
       ) AS median_days_m_after_i
FROM paired
GROUP BY scr_ref_month
ORDER BY scr_ref_month;

-- 6. Optional application-cutoff pilot. Requires a FROZEN, normalized spine
-- with application_id, person_id, application_time and product. Replace the
-- table and the pilot month. The same 0.1% person hash is used for matching.
-- This reports only person/reference-month pairs present in the single staged
-- source partition; it is NOT an all-applicant coverage estimate. It uses
-- consultation time as a PROXY, not certified original bank availability.
WITH apps AS (
    SELECT CAST(application_id AS VARCHAR) AS application_id,
           CAST(person_id AS VARCHAR) AS person_id,
           CAST(application_time AS TIMESTAMP) AS application_time,
           CAST(product AS VARCHAR) AS product
    FROM REPLACE_DB.REPLACE_FROZEN_APPLICATION_SPINE
    WHERE CAST(application_time AS DATE) >= DATE 'REPLACE_PILOT_MONTH-01'
      AND CAST(application_time AS DATE)
          < DATE_ADD('month', 1, DATE 'REPLACE_PILOT_MONTH-01')
      AND MOD(
          FROM_BASE(SUBSTR(TO_HEX(MD5(TO_UTF8(CAST(person_id AS VARCHAR)))), 1, 8), 16),
          1000
      ) = 0
), latest_before_application AS (
    SELECT a.application_id, a.product, a.application_time, s.scr_ref_month,
           MAX(CASE WHEN s.origin = 'I' AND s.consultation_ts < a.application_time
                    THEN s.consultation_ts END) AS latest_i,
           MAX(CASE WHEN s.origin = 'M' AND s.consultation_ts < a.application_time
                    THEN s.consultation_ts END) AS latest_m
    FROM apps a
    JOIN REPLACE_SCRATCH_DB.scr_im_audit_20250101_sample s
      ON a.person_id = s.person_id
     AND TRY(DATE_PARSE(s.scr_ref_month, '%Y%m'))
         >= DATE_ADD('month', -12, DATE_TRUNC('month', a.application_time))
     AND TRY(DATE_PARSE(s.scr_ref_month, '%Y%m'))
         < DATE_TRUNC('month', a.application_time)
    GROUP BY a.application_id, a.product, a.application_time, s.scr_ref_month
)
SELECT product,
       DATE_FORMAT(application_time, '%Y-%m') AS application_month,
       COUNT(*) AS source_present_person_reference_pairs,
       COUNT_IF(latest_i IS NOT NULL AND latest_m IS NOT NULL) AS both_before_application,
       COUNT_IF(latest_i IS NOT NULL AND latest_m IS NULL) AS only_i_before_application,
       COUNT_IF(latest_i IS NULL AND latest_m IS NOT NULL) AS only_m_before_application,
       COUNT_IF(latest_i IS NULL AND latest_m IS NULL) AS neither_before_application,
       COUNT_IF(latest_i IS NOT NULL AND latest_m IS NOT NULL
                AND latest_i <> latest_m) AS different_latest_consultation_times
FROM latest_before_application
GROUP BY product, DATE_FORMAT(application_time, '%Y-%m')
ORDER BY product, application_month;
