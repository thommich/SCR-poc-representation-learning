# Determining the relationship between SCR origins `I` and `M`

Run the statements in `sql/origin_im_audit.sql` **one at a time** in Athena. The first query inspects DDL; the second creates a deterministic 0.1% person sample from the observed `20250101` SCR II partition in your scratch database and fresh S3 prefix. The remaining queries read that small staged table. Replace the scratch database and S3 placeholders before creating it. The final query also needs a frozen, normalized application spine and one pilot application month.

The SQL answers three empirical questions:

1. **Where do `I` and `M` occur?** Query 2 profiles origin by acquisition, protocol and institution, including parse failures and null balances. It does not define the codes.
2. **Do their records and amounts overlap?** Query 3 pairs the same person, reference month, consultation event, modality and institution. Query 4 separately checks exact risk-key overlap. Neither query assumes `cod_chav_risc_bace` is stable across origins. Equal sums, `M ≥ I`, or matching keys are evidence to investigate, not proof of an accounting identity.
3. **Were they observable at the same historical cutoff?** Query 5 compares parsed consultation times. Query 6 counts which origin was selected before a pilot application's timestamp, **within the staged partition only**. Consultation time is the current experiment's availability proxy; it does not establish original ingestion, correction history or historical authorization.

Ask the SCR source owner to document the precise definitions of `cod_orig_risc_bace = 'I'` and `'M'`, the meaning of `cod_inst_finn_risc_bace` in each origin (including any aggregate code), whether the two origins can contain the same exposure, whether `vlr_totl_cred_vncr_risc` and `vlr_totl_cred_vncd_risc` are additive across origins, and whether acquisition/protocol families or later corrections change those rules. Obtain the earliest bank-usable time and version lineage for each origin. A DDL listing or SQL pattern cannot certify these business rules.

Repeat the bounded audit on an early, middle and recent verified partition and inspect batch numeric, online external and replication/internal protocols separately. Before deciding on a joint encoder, rerun the application-cutoff analysis over **all relevant retained partitions and the actual application audience**, using certified availability/authorization if available. Avoid reading absent rows in a one-partition sample as “no SCR exposure.” The Stage 0.1 reconciliation between the consolidated and detailed tables on one batch slice does not answer the `I` versus `M` accounting question.

The current representation pipeline uses `source_origin: "M"` and fits one encoder. Until this audit and owner confirmation are complete, test `I` as a separately versioned encoder/feature run and do not add `I` and `M` balances.
