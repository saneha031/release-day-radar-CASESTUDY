# Phase 1 Framing — Case Study A: Release Day Radar

## Research Question
Across 14 Hindi and regional Indian theatrical releases in 2025–26, does pre-release buzz volume or 72-hour post-release buzz retention and audience sentiment better predict theatrical longevity (budget-normalized ROI and opening-to-lifetime multiplier) — and how should a Mumbai distributor use that 72-hour signal on Monday morning to add screens, cut screens, or boost promotion?

## Decision Served
Monday morning screen-allocation and marketing-spend decision (72 hours after Friday release) for the Head of Distribution at a mid-sized Mumbai film distributor: **ADD SCREENS**, **HOLD / BOOST PROMO**, or **CUT SCREENS**.

## Locked 14-Film Cohort (2025–26)
- **Hindi (9):** `F01` Dhurandhar (`2025-12-05`), `F02` Dhurandhar: The Revenge (`2026-03-19`), `F03` Chhaava (`2025-02-14`), `F04` Saiyaara (`2025-07-18`), `F05` Border 2 (`2026-01-23`), `F06` Sitaare Zameen Par (`2025-06-20`), `F07` Housefull 5 (`2025-06-06`), `F08` War 2 (`2025-08-14`), `F09` Sikandar (`2025-03-30`)
- **Regional (5):** `F10` Coolie (Tamil, `2025-08-14`), `F11` Lokah Chapter 1: Chandra (Malayalam, `2025-08-28`), `F12` L2: Empuraan (Malayalam, `2025-03-27`), `F13` They Call Him OG (Telugu, `2025-09-25`), `F14` Game Changer (Telugu, `2025-01-10`)

## Confirmed Data Sources (5 Sources Across All 3 Shapes)
1. **Structured (HTML tables & film pages):** Wikipedia 2025/2026 Box Office Collection tables and film Infobox / Box Office sections
2. **Semi-structured JSON API #1:** Wikidata Action API (`wbgetentities` for all 14 QIDs)
3. **Semi-structured JSON API #2:** Wikimedia REST Pageviews API (daily pageviews Day -14 to Day +14)
4. **Unstructured Free Text (Archive JSON API):** Arctic Shift Reddit Archive API (`r/bollywood`, `r/BollyBlindsNGossip`, `r/IndianCinema`, `r/kollywood`, `r/MalayalamMovies`, `r/tollywood`) — usernames/profile links stripped immediately upon ingestion
5. **Unstructured Practice & Big-Data Corpus + Critic Reception:** Stanford IMDb 50K Movie Reviews Parquet (50,000 labelled reviews) + Wikipedia Critical Reception sections
