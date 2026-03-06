# Project 1: Ambulatory Care Access & Same-Day Appointment Analytics — WCH Style
**Target Role:** Data Analyst / Health Informatics Analyst — Women's College Hospital
**GitHub:** github.com/nicholasstevenr/WomensCollegeHospital-health-data-project

## Project Overview
Built an ambulatory care access and same-day appointment analytics pipeline for Women's College Hospital's outpatient and specialty clinic operations. WCH is Canada's leading ambulatory care hospital, and maximizing access — through same-day appointment supply, no-show prediction, and wait time management — is central to its mission. The pipeline identifies access bottlenecks, predicts no-shows to enable overbooking optimization, and monitors Ontario Health wait time targets across specialty programs.

## Business Problem
WCH sees over 500,000 ambulatory visits annually across specialty programs including Women's Mental Health, Internal Medicine, Dermatology, and Gynaecology. High no-show rates (12–18%) create unused appointment capacity, extended patient waits, and provider scheduling inefficiencies. Decision Support needed: (1) a no-show prediction model by appointment type, patient demographics, and lead time; (2) an overbooking simulation to quantify safe overbooking rates; and (3) a wait time monitoring dashboard tracking time to third next available appointment (3NTA) against targets.

## Methods & Technical Approach

### Data Sources
- Meditech appointment scheduling: appointment type, program, booked date, appointment date, no-show/cancellation flag, patient FSA, lead time days
- Ontario Health Wait Time Information System (WTIS): referral date, triage date, first consult date by specialty and wait time target tier
- Patient demographics: age, sex, FSA, primary language, previous no-show history

### Analytical Methods
1. **No-Show Prediction** — gradient boosted decision tree (sklearn GBM): features include lead time, day of week, time of day, appointment type, prior no-show count, FSA-level income quintile, age group; AUC-ROC evaluated on held-out 20%
2. **Overbooking Simulation** — Monte Carlo (5,000 runs): at predicted no-show rate X%, simulate optimal overbook slots to minimize both empty slots and patient wait; cost function minimization
3. **Wait Time Funnel** — referral → triage → consult → treatment; time in each stage by specialty; Kaplan-Meier time-to-first-consult by urgency tier
4. **Third Next Available Appointment (3NTA)** — SPC XmR weekly monitoring; alert when 3NTA exceeds Ontario Health access threshold

## Key Results
- No-show model: AUC-ROC 0.74; top features: lead time >14 days (OR 2.8), ≥1 prior no-show (OR 3.4), Mental Health program (OR 1.6), income Q1 (OR 1.5)
- Overbooking simulation: optimal overbook rate 14% for Mental Health (no-show rate 17.2%); reduces empty slots by 68% with <2% patient wait extension
- Wait time funnel: Dermatology referral-to-consult P90 = 78 days (target 60 days); triage-to-consult the largest stage (mean 51 days)
- 3NTA SPC signal: Gynaecology breached access threshold in 3 of 26 weeks; root cause provider vacation coverage gap

## Tools
Python (pandas, numpy, scipy, sklearn GBM, matplotlib, lifelines), Monte Carlo simulation, logistic regression, gradient boosted classifier, Kaplan-Meier wait time analysis, SPC XmR, overbooking optimization, Ontario Health WTIS methodology

## Files
- `project1_ambulatory_access_analytics.py` — full pipeline
- `Project1_AmbulatoryAccess_WriteUp.md` — this document
