# Filling the real-data configuration

Start from `config/example.json` for the current `assumed_consultation` experiment. The `scr_source` table and column names are prefilled from the Stage 0.1 Athena metadata for the **detailed** SCR table, `risco_bacen_scr_ii`. The SQL renderer now reads these names from the config. `source_origin` is set to `M`, the documented market-origin code; this is an explicit experiment choice, not a claim that every SCR exposure belongs in that slice. Do not change it to `I` or combine both without a separate reconciliation and model version.

The optional certified-ledger mode has its own `config/certified_ledger.example.json`. Its snapshot and authorization views were **not** identified in the supplied metadata, so their placeholders and certification flags remain unfilled. The assumed mode does not require those views.

## What you still need to fill

| Config field | Required value | Why it cannot be inferred from the supplied table metadata |
| --- | --- | --- |
| `spine.table` | A frozen Athena table or view containing the exact incumbent Crediário and Consignado EP application audience | The screenshots show source applications/contracts, not the final two-product modeling spine with labels and splits. |
| `spine.application_id` | Unique application key within product | `num_prpt_cred` is a Crediário candidate; uniqueness and the Consignado EP key are unverified. |
| `spine.person_id` | Person key in the same identity domain as SCR `cod_idef_pess` | Crediário has candidate `cod_idef_pess_clie`; its join semantics and the Consignado EP person field are unverified. |
| `spine.application_time` | Timestamp at which SCR information had to be available for the decision | Crediário has candidate `dat_hor_cada_prpt`; decision time `dat_hor_decs_anal_cred` is also present. The correct scoring cutoff needs the incumbent workflow's definition. |
| `spine.product` | Product code, yielding `CREDIARIO` or `CONSIG_EP` in this pipeline | The common two-product code is normally assigned in the frozen spine. |
| `spine.split` | Existing `TRAIN`/`OOT` assignment | This must match the incumbent, not be reconstructed from table metadata alone. |
| `spine.target` | Existing, mature, product-specific binary outcome | An application decision field is not a realized credit-risk target. |
| `spine.target_provenance` | `OBSERVED`, `INFERRED`, or `UNLABELED` | The source screenshots do not identify label construction or reject inference. |
| `spine.customer_status` | Incumbent customer/noncustomer classification | Crediário `segcli` and `ind_clie_corn` are candidates; their business definitions need confirmation. |
| `application_months` | The actual eight ordered `YYYY-MM` months: first five train, last three OOT | Only the number and split of months were supplied, not their dates. |
| `source_partitions` | Verified `anomesdia` partitions that cover the required fit, lookback and anchor extracts | Stage 0.1 observed monthly detailed-table partitions from `20240101` through `20260901`, but the right subset depends on your eight application months and extraction cutoff. `anomesdia` is a storage partition, not the SCR reference month or availability timestamp. |

All `spine` values are **single column names**, and `spine.table` is a `database.table` name. The config does not accept SQL expressions. If the two products have different source columns, first create a frozen view with the common columns above, preserving the incumbent audience, targets, splits and application keys. Then map the config to that view. The SQL and feature pipeline retain one row per `application_id` + `product`.

## What the supplied application screenshots support

Crediário metadata identifies `tbhm8001_prpt_crediario` (database name not supplied) and these **candidate** roles: `num_prpt_cred` for application ID, `cod_idef_pess_clie` for person ID, `dat_hor_cada_prpt` for application creation, `dat_hor_decs_anal_cred` for decision time, and `segcli`/`ind_clie_corn` for customer classification. The screenshot does not establish the final target, label provenance, split or uniqueness. `cod_decs_prpt_cred` is a decision outcome and must not be substituted for the credit-performance target.

The supplied Consignado EP screenshots list 29 contract and loan attributes, including `numero_contrato` and `data_formalizacao`. They do **not** establish a complete application identifier, person key, application/scoring timestamp, target or source table name. `data_formalizacao` may occur after the decision. The frozen incumbent application dataset is the appropriate source for those mappings.

## Notebook 00 `REAL` settings

After making a private copy of the JSON config, set `DEMO=False` and provide its path as `REAL['config']`. Also set `fit_anchor` strictly before `earliest_application`, `validation_month` to the held-out fifth training month, `incumbent` to the frozen LightGBM-ready Parquet file, `baseline_columns` to its selected predictor names, and `train_provenances` to the incumbent's allowed training labels. If the notebook should run Athena itself, set a fresh `RUN_TAG`, `s3_root`, `athena_workgroup`, `query_result_s3`, and optionally `region`, then enable `EXECUTE_ATHENA`. Otherwise, execute the rendered SQL through the bank workflow and fill `fit_raw`, `application_groups` and `anchor_groups` with local Parquet paths. Notebook 01 and 02 must point `WORK` to `notebook_runs/real`.

Do not put credentials, private table data or real run artifacts in the repository. A config passing `load_config()` confirms structure and identifier syntax; it does not attest to the spine's semantics, partition coverage or historical authorization.
