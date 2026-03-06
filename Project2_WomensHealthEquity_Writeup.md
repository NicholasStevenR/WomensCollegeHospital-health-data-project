# Project 2: Women's Health Equity Analytics — Cancer Screening & SDOH Disparities
**Target Role:** Data Analyst / Health Informatics Analyst — Women's College Hospital
**GitHub:** github.com/nicholasstevenr/WomensCollegeHospital-health-data-project

## Project Overview
Built a women's health equity analytics pipeline for Women's College Hospital's population health and equity mandate, quantifying disparities in cancer screening rates (mammography, cervical Pap smear, colorectal) and preventive care access across WCH's Toronto catchment by income quintile, FSA, and ethnocultural concentration. The pipeline supports WCH's equity-informed care strategy and Ontario Health Team population health reporting.

## Business Problem
WCH is Canada's only independent academic ambulatory hospital focused on women's health, with a mandate to address health inequities across its diverse catchment. Evidence from OHIP screening data showed substantial variation in mammography and cervical screening rates by neighbourhood, but no systematic analytics infrastructure existed to identify the specific subpopulations and geographies most in need of outreach and screening support programs.

## Methods & Technical Approach

### Data Sources
- OHIP billing (proxy): mammography (code G883), Pap smear (code P003/A007), FOBT/colonoscopy (Z555) claims by FSA and year
- Statistics Canada Census 2021: FSA-level age distribution, visible minority concentration, household income, recent immigrants
- ON-Marg 2021: material deprivation, residential instability, dependency index by FSA
- WCH patient registry: age-eligible women (50–74 for mammography, 21–69 for Pap) linked to FSA

### Screening Indicators (Ontario guidelines)
1. **Mammography** — biennial mammogram in eligible women aged 50–74 (Ontario Breast Screening Program guideline)
2. **Pap Smear** — cervical screening within 3 years in women aged 21–69
3. **FOBT/Colonoscopy** — colorectal screening within 2 years in adults 50–74

### Analytical Methods
1. **Age-Standardized Screening Rate (ASSR)** — direct standardization by 5-year age bands (StatsCan 2016); rate per 100 eligible women by FSA
2. **Equity Decomposition** — absolute gap = high-income Q5 rate minus low-income Q1 rate; relative gap = Q5/Q1 ratio; Concentration Index for income-related inequality
3. **Ethnocultural Disparity** — FSA-level regression: screening rate ~ visible minority concentration (%) + recent immigrant % + income Q + residential instability Q; OLS HC3
4. **Predictive Outreach Score** — composite of: low ASSR + low income + high recent immigrant + low GP attachment; ranked FSAs for targeted outreach prioritization
5. **Screening Funnel** — referral to mammography (days from OHIP GP visit to mammography claim); Kaplan-Meier time-to-completion by income quintile

## Key Results
- Mammography ASSR: Ontario FSA range 42–83%; income Q1 = 54.2% vs. Q5 = 76.8% (gap 22.6pp); relative gap 1.42
- Pap smear: highest disparity by recent immigrant concentration (FSA >40% recent immigrants: 47.1% vs. <5%: 68.3%; p<0.001)
- Colorectal: Q1 vs. Q5 absolute gap 18.4pp; consistent across all three screening types
- Ethnocultural regression: visible minority concentration β = −0.31% screening rate per 1% increase (p=0.001); independent of income
- Top 5 outreach-priority FSAs identified: 3 in northwest Toronto; 2 in Scarborough; all have >35% recent immigrant population and Q1–Q2 income
- Screening funnel: Q1 women: median 68 days to mammography from GP visit vs. Q5: 34 days (log-rank p<0.001)

## Tools
Python (pandas, numpy, scipy, statsmodels, matplotlib, lifelines), OHIP billing proxy, direct age standardization (StatsCan 2016), Concentration Index, OLS HC3, Kaplan-Meier, equity decomposition, outreach priority scoring, PHIPA-compliant simulation

## Files
- `project2_womens_health_equity.py` — full pipeline
- `Project2_WomensHealthEquity_Writeup.md` — this document
