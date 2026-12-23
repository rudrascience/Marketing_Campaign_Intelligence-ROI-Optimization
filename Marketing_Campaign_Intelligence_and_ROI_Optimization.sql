-- PROJECT: MARKETING CAMPAIGN INTELLIGENCE & ROI OPTIMIZATION
-- DATABASE: DUCKDB
-- DATASET: UCI BANK MARKETING ADDITIONAL FULL
-- AUTHOR: Rudrajit Das
--
-- OBJECTIVE:
-- Analyze customer subscription behavior, campaign performance,
-- customer segments, marketing economics and budget optimization.
--
-- DATASET:
-- bank-additional-full.csv
--
-- EXPECTED RECORDS: 41,188
-- ----------------------------------------------------------------
-- ----------------------------------------------------------------
-- 01: DATABASE CONFIGURATION
-- ----------------------------------------------------------------

-- Executed using:
-- duckdb marketing_campaign.duckdb

SELECT 'MARKETING CAMPAIGN INTELLIGENCE PROJECT' AS project_name;
-- ----------------------------------------------------------------
-- 02: DATA INGESTION
-- ----------------------------------------------------------------

CREATE OR REPLACE TABLE bank_raw AS
SELECT *
FROM read_csv(
    'data/bank-additional-full.csv',
    delim = ';',
    header = TRUE,
    auto_detect = TRUE
);

-- Verify dataset
SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT *) AS distinct_records
FROM bank_raw;

-- ----------------------------------------------------------------
-- 03: DATA QUALITY ASSESSMENT
-- ----------------------------------------------------------------

-- 3.1 Dataset structure

DESCRIBE bank_raw;

-- 3.2 Duplicate records

SELECT
    (SELECT COUNT(*) FROM bank_raw) -
    (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM bank_raw))
    AS duplicate_records

-- 3.3 Missing values

SELECT
    COUNT(*) FILTER (WHERE age IS NULL) 
        AS missing_age,
    COUNT(*) FILTER (WHERE job IS NULL) 
        AS missing_job,
    COUNT(*) FILTER (WHERE education IS NULL) 
        AS missing_education,
    COUNT(*) FILTER (WHERE y IS NULL) 
        AS missing_target
FROM bank_raw


-- 3.4 Target distribution

SELECT y,
    COUNT(*) AS customers,
    ROUND(
        COUNT(*) * 100.0 /
        SUM(COUNT(*)) OVER (),2) AS percentage

FROM bank_raw
GROUP BY y

-- ----------------------------------------------------------------
-- 04: DATA CLEANING
-- ----------------------------------------------------------------

CREATE OR REPLACE TABLE bank_clean AS
SELECT DISTINCT
    CAST(age AS INTEGER) AS age,
    LOWER(TRIM(job)) AS job,
    LOWER(TRIM(marital)) AS marital,
    LOWER(TRIM(education)) AS education,
    LOWER(TRIM("default")) AS credit_default,
    
    LOWER(TRIM(housing)) AS housing,
    LOWER(TRIM(loan)) AS personal_loan,
    LOWER(TRIM(contact)) AS contact,
    
    LOWER(TRIM(month)) AS contact_month,
    LOWER(TRIM(day_of_week)) AS day_of_week,
    CAST(duration AS INTEGER) AS duration,
    CAST(campaign AS INTEGER) AS campaign,
    CAST(pdays AS INTEGER) AS pdays,
    CAST(previous AS INTEGER) AS previous,
    LOWER(TRIM(poutcome)) AS previous_outcome,
    
    CAST("emp.var.rate" AS DOUBLE) AS employment_variation,
    CAST("cons.price.idx" AS DOUBLE) AS consumer_price_index,
    CAST("cons.conf.idx" AS DOUBLE) AS consumer_confidence_index,
    CAST(euribor3m AS DOUBLE) AS euribor_3m,
    CAST("nr.employed" AS DOUBLE) AS employees_indicator,
    CASE 
        WHEN CAST(y AS VARCHAR) = 'true' OR LOWER(TRIM(CAST(y AS VARCHAR))) = 'yes' THEN 1
        ELSE 0
    END AS conversion
FROM bank_raw
WHERE
    age > 0
    AND campaign >= 1
    AND duration >= 0
    AND previous >= 0
  
-- ----------------------------------------------------------------
-- SECTION 05: FEATURE ENGINEERING
-- ----------------------------------------------------------------

CREATE OR REPLACE VIEW bank_features AS
SELECT *,
    CASE
        WHEN age < 25 THEN 'Below 25'
        WHEN age BETWEEN 25 AND 35 THEN '25-35'
        WHEN age BETWEEN 36 AND 45 THEN '36-45'
        WHEN age BETWEEN 46 AND 55 THEN '46-60'
        ELSE '60+'
    END AS age_group,
    CASE
        WHEN campaign = 1 THEN 'Single Contact'
        WHEN campaign BETWEEN 2 AND 3
            THEN 'Moderate Contact'
        ELSE 'High Contact'
    END AS campaign_intensity,

    CASE
        WHEN previous > 0 THEN 1
        ELSE 0
    END AS has_previous_campaign,

    CASE
        WHEN previous_outcome = 'success'
        THEN 1
        ELSE 0
    END AS previous_campaign_success,

    CASE
        WHEN pdays = 999 THEN 0
        ELSE 1
    END AS previously_contacted,
    conversion AS subscribed
FROM bank_clean

-- ----------------------------------------------------------------
-- 06: EXPLORATORY DATA ANALYSIS
-- ----------------------------------------------------------------

-- 6.1 KPIs
  
SELECT
    COUNT(*) AS total_customers,
    SUM(subscribed) AS conversions,
    ROUND(AVG(subscribed)*100,2)
        AS conversion_rate,
    ROUND(AVG(age),2)
        AS average_age,

FROM bank_features

-- 6.2 Conversion by occupation

SELECT
    job,
    COUNT(*) AS customers,
    SUM(subscribed) AS conversions,
    ROUND(AVG(subscribed)*100, 2
    ) AS conversion_rate
FROM bank_features
GROUP BY job
ORDER BY conversion_rate DESC

-- 6.3 Conversion by age group

SELECT
    age_group,
    COUNT(*) AS customers,
    SUM(subscribed) AS conversions,
    ROUND(AVG(subscribed)*100,2
    ) AS conversion_rate

FROM bank_features
GROUP BY age_group
ORDER BY conversion_rate DESC


-- 6.4 Conversion by month

SELECT
    contact_month,
    COUNT(*) AS customers,
    SUM(subscribed) AS conversions,
    ROUND(
        AVG(subscribed) * 100,
        2
    ) AS conversion_rate

FROM bank_features
GROUP BY contact_month
ORDER BY
    CASE contact_month
        WHEN 'jan' THEN 1
        WHEN 'feb' THEN 2
        WHEN 'mar' THEN 3
        WHEN 'apr' THEN 4
        WHEN 'may' THEN 5
        WHEN 'jun' THEN 6
        WHEN 'jul' THEN 7
        WHEN 'aug' THEN 8
        WHEN 'sep' THEN 9
        WHEN 'oct' THEN 10
        WHEN 'nov' THEN 11
        WHEN 'dec' THEN 12
    END;

-- 6.5 Conversion by communication channel

SELECT
    contact,
    COUNT(*) AS customers,
    SUM(subscribed) AS conversions,
    ROUND(AVG(subscribed)*100,2
    ) AS conversion_rate

FROM bank_features
GROUP BY contact
ORDER BY conversion_rate DESC


-- 6.6 Conversion by Previous campaign effectiveness

SELECT
    previous_outcome,
    COUNT(*) AS customers,
    SUM(subscribed) AS conversions,
    ROUND(AVG(subscribed)*100,2
    ) AS conversion_rate
FROM bank_features
GROUP BY previous_outcome
ORDER BY conversion_rate DESC

-- ----------------------------------------------------------------
-- 07: CAMPAIGN ECONOMICS AND ROI OPTIMIZATION
-- ----------------------------------------------------------------
CREATE OR REPLACE TABLE campaign_parameters AS
SELECT
    5.00 AS contact_cost,
    100.00 AS revenue_per_conversion,
    10000.00 AS campaign_budget,
    2000 AS max_contact_capacity,
    0.20 AS min_targeting_probability;
  
-- 7.1 Campaign Profitability

SELECT
    COUNT(*) AS customers_contacted,
    SUM(subscribed) AS conversions,
    ROUND(AVG(subscribed)*100,2)
        AS conversion_rate,
    ROUND(COUNT(*) * {CONTACT_COST},2) AS campaign_cost,
    ROUND(SUM(subscribed) * {REVENUE_PER_CONVERSION},2
    ) AS campaign_revenue,

    ROUND(SUM(subscribed) * {REVENUE_PER_CONVERSION} - COUNT(*) * {CONTACT_COST},2
    ) AS campaign_profit,
    ROUND((SUM(subscribed) * {REVENUE_PER_CONVERSION} - COUNT(*) * {CONTACT_COST})
        / NULLIF(COUNT(*) * {CONTACT_COST},0),4) AS roi

FROM bank_features
  
-- 7.2 ROI by communication channel

SELECT
    contact,
    COUNT(*) AS customers,
    SUM(subscribed) AS conversions,
    ROUND(AVG(subscribed)*100,2)AS conversion_rate,
    ROUND(COUNT(*) * {CONTACT_COST},2) AS campaign_cost,
    ROUND(SUM(subscribed) * {REVENUE_PER_CONVERSION},2) AS revenue,
    ROUND((SUM(subscribed) * {REVENUE_PER_CONVERSION} - COUNT(*) * {CONTACT_COST})
        / NULLIF(COUNT(*) * {CONTACT_COST},0),4) AS roi

FROM bank_features
GROUP BY contact
ORDER BY roi DESC
  
-- 7.3 Budget Optimization

WITH segments AS (
    SELECT
        job,
        age_group,
        contact,
        COUNT(*) AS customers,
        AVG(subscribed) AS conversion_rate
    FROM bank_features

    GROUP BY
        job,
        age_group,
        contact
    HAVING COUNT(*) >= 30
    ),

ranked AS (
    SELECT *,
        ROW_NUMBER() OVER (ORDER BY conversion_rate DESC
        ) AS segment_rank
    FROM segments
    )

SELECT *,
    ROUND(conversion_rate * 100,2
    ) AS conversion_percentage

FROM ranked
ORDER BY segment_rank
LIMIT 20

