# PC Deal Monitor (Bazoš + Aukro)

Automatický Python bot pro hlídání výhodných **celých PC sestav i samostatných komponent** na **pc.bazos.cz** a **aukro.cz** s týdenním samoučícím se ceníkem (`market_prices.json`), dvoufázovým AI oceňováním přes **Gemini API (`gemini-helium` + `gemini-4-neon` + Google Search grounding)**, e-mailovými notifikacemi a živým **GitHub Pages dashboardem**.

🔗 **Živý web s aktivními nabídkami:** https://jurgen773.github.io/pc-bot/

## Jak to funguje
1. **Scrapery (`scrapers/bazos.py`, `scrapers/aukro.py`)**:
   - Prohledávají 6 kategorií (celé PC, GPU, CPU, DDR5 RAM, NVMe SSD, základní desky) – u každé nejdřív stáhnou čerstvý feed kategorie + cílená klíčová slova bez cenového filtru.
   - Aukro podporuje více SOCKS5/HTTP proxy v `AUKRO_PROXY_URL` oddělených čárkou (automatická rotace + Playwright fallback).
2. **Lokální předfiltr (`scrapers/filters.py`)**:
   - Odfiltruje zjevný balast (nefunkční/na díly s respektováním českých negací typu *„bez poškození“*, prázdné krabice, DDR4, notebook/server RAM, HDD, poptávky „Koupím“).
   - Aukro aukce bez „Kup teď“ končící za víc než 24 hodin odloží bez zápisu do `seen.json` a vyhodnotí je až v posledních 24 hodinách.
3. **Centrální samoučící se ceník (`price_guide.py` → `market_prices.json`)**:
   - Aktualizuje se 1× za 7 dní (nebo ručně přes `refresh_prices: true`) z ukončených aukcí s příhozy na Aukru + `gemini-4-neon` s Google Search podle 4-stupňové kaskády.
   - Hlídá **kumulativní posun ≥ 10 %** oproti `last_reeval_price_czk` (zachytí i plíživé zdražení/zlevnění přes více týdnů) a automaticky si dopisuje nově objevené komponenty z Fáze 2.
4. **Dvoufázové vyhodnocení (`evaluator.py`)**:
   - **Fáze 1 (`gemini-helium`)**: rychlý předvýběr v dávkách po 25 inzerátech s přiloženým ceníkem a ukončenými aukcemi Aukra.
   - **Fáze 2 (`gemini-4-neon` + Google Search, `temperature=0.0`)**: detailní ocenění a rozpis po komponentách v dávkách po 10 finalistech (prahy: **3 000+ Kč** u celých PC, **10 %+** u komponent).
5. **Chytré `seen.json`, e-maily (`notifier.py`) a GitHub Pages (`deals_store.py` + `docs/`)**:
   - Nové výhodné nabídky a jakékoliv slevy u už jednou poslaných nabídek chodí okamžitě e-mailem (v českém čase `Europe/Prague`) s odkazem na web.
   - Při výpadku Aukro proxy nebo Gemini API přijde **alert e-mail** s odkazem na GitHub Actions logy.
   - Smazané/prodané inzeráty i aktivní dealy, které po změně trhu přestaly být výhodné, se z webu automaticky odstraňují.

## Plánovač a ruční spuštění (GitHub Actions)
- Běží automaticky **2× denně v 10:00 a 20:00 CET** (`.github/workflows/pc_monitor.yml`, `cron: "0 9,19 * * *"`).
- Ruční spuštění v **Actions → PC Deal Monitor → Run workflow** nabízí 2 volby:
  - `reset_seen`: vyčistí `seen.json` i web a přehodnotí všechny aktivní inzeráty.
  - `refresh_prices`: vynutí okamžitou aktualizaci `market_prices.json`.
