# PC Deal Monitor (Bazoš + Aukro)

Automatický Python bot pro hlídání extrémně výhodných **celých PC sestav i samostatných komponent** na **pc.bazos.cz** a **aukro.cz**, optimalizovaný pro **běh 3× denně na Free tieru** s chytrým sledováním slev a dvoufázovým AI oceňováním přes **Gemini API (`google-genai`, `gemini-4-neon` + fallback `gemini-helium`)**.

## Jak to funguje
1. **Scrapery (`scrapers/bazos.py`, `scrapers/aukro.py`)**:
   - Prohledávají celé PC sestavy (`pc.bazos.cz/pc/`, `aukro.cz/stolni-pocitace`) i samostatné komponenty (GPU, AM5/Core Ultra CPU, DDR5 32–96 GB RAM, NVMe M.2 2–8 TB SSD, AM5/LGA 1851 desky) bez cenového filtru.
2. **Chytré `seen.json` a sledování slev**:
   - Ukládá pro každý inzerát `{ "<id>": { "price": <kc_nebo_null>, "last_seen": "<iso>" } }`.
   - Pokud u už viděného inzerátu klesne cena (u PC o ≥ 1 500 Kč nebo ≥ 5 %, u dílčích komponent o ≥ 500 Kč nebo ≥ 5 %), pošle se znovu do vyhodnocení a v e-mailu dostane výrazný štítek **SLEVA: původní → nová cena**.
   - Inzeráty s cenou „Zdarma“ / „Dohodou“ ukládají `price: null` a po prvním vyhodnocení se znovu neposílají.
3. **Lokální předfiltr (`scrapers/filters.py`)**:
   - Odfiltruje balast (nefunkční/na díly, prázdné krabice, příslušenství, chladiče, DDR4, poptávky „Koupím“). Aukro aukce bez „Kup teď“ končící za více než 24 hodin dočasně odloží bez zápisu do `seen.json`.
4. **Dvoufázové vyhodnocení (`evaluator.py`) – úspora Free tier limitů**:
   - **Fáze 1 (bez Google Search groundingu)**: dávky po 12 inzerátech na rychlý předvýběr finalistů.
   - **Fáze 2 (s Google Search groundingem + ukončené aukce Aukro.cz)**: detailní ověření aktuálních českých tržních cen a rozpis po komponentách jen pro max **top 8 finalistů**.
   - **Ochrana při prvním spuštění**: pokud je `seen.json` prázdný, vyhodnotí maximálně **30 nejnovějších inzerátů** a zbytek jen uloží do `seen.json` včetně aktuálních cen pro budoucí sledování slev.
   - **Fallback při chybě 429**: krátký retry s pauzou (8 s, 16 s) a při vyčerpání denního limitu automatické přepnutí z `gemini-4-neon` na `gemini-helium` pro zbytek běhu.
5. **HTML e-mail (`notifier.py`)**:
   - Rozdělený na **1) Výhodné PC sestavy** (s rozpisem prodejní ceny po komponentách a rozdílem/ziskem v Kč) a **2) Výhodné dílčí komponenty** (s tržní cenou, podkladem ocenění, slevou v Kč i % a riziky). Pokud nic výhodného nenajde, e-mail neposílá.

## Nastavení v GitHub Actions
1. Nahraj repozitář na GitHub (`.env` je ignorován přes `.gitignore`).
2. V repozitáři otevři **Settings → Secrets and variables → Actions** a přidej 3 secrets:
   - `GEMINI_API_KEY` – klíč z Google AI Studio
   - `GMAIL_USER` – tvoje Gmail adresa (odesílatel i příjemce)
   - `GMAIL_APP_PASSWORD` – 16znakové heslo aplikace z Google účtu
3. Workflow `.github/workflows/pc_monitor.yml` běží automaticky v **8:00, 13:00 a 19:00 CET** (`0 7,12,18 * * *` UTC) a lze ho kdykoliv spustit ručně přes **Actions → PC Deal Monitor → Run workflow**.
