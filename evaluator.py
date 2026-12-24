from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Callable, Iterable, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from geo_cz import estimate_travel_from_prague
from scrapers import COMPONENT_LABELS_CZ, Listing, parse_price_czk
from scrapers.classifier import classify_component_title

logger = logging.getLogger(__name__)

# Cost-optimized hybrid model chains:
# Phase 1: fast modern triage in batches of 25 grounded with market_prices.json + Aukro sold prices
DEFAULT_PHASE1_MODELS: list[str] = [
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]

# Phase 2: flagship gemini-4-neon (with Google Search grounding) ONLY for top finalists,
# with automatic fallback if credit/quota runs out.
DEFAULT_PHASE2_MODELS: list[str] = [
    "gemini-4-neon",
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
]

PHASE1_SYSTEM_PROMPT = """Jsi rychlý předvýběrový filtr pro český bazarový trh s PC hardwarem (pc.bazos.cz, sbazar.cz, aukro.cz) v prosinci 2026.
Tvým úkolem v této 1. fázi (BEZ vyhledávání na webu) je z předložené dávky inzerátů vybrat všechny nadějné, výhodné kandidáty pro detailní ocenění v 2. fázi.
Při odhadu výhodnosti se aktivně řiď přiloženým CENTRÁLNÍM CENÍKEM a přehledem ukončených aukcí z Aukro.cz.

RYCHLÉ KOREKCE (ať nepouštíš předražený balast a zároveň nevyhodíš dobrý deal):
- GPU: 2-větrákové / entry edice (Pulse, Ventus 2X, Dual, Windforce 2X, Ghost) jsou bazarově o ~5–10 % níže než 3-větrákový střed v ceníku; naopak vlajkové edice (ROG Strix, Suprim, Nitro+, AORUS Master) jsou o ~5–8 % výše.
- SSD: levné QLC / DRAM-less disky (ADATA Legend 800/860, Kingston NV2/NV3, Crucial P3) oceňuj podle entry QLC kategorie, NIKOLI podle 3D TLC (990 PRO / SN850X).
- DDR5 RAM: pomalejší kity (4800–5600 / vysoké CL) nebo 4× modul jsou o ~10–20 % níže než 2× modul 6000 CL30. Pokud parametry chybí, ale cena je lákavá, POŠLI dál do 2. fáze (tam určíme přesný rozsah).
- Monitory v PC setech: u sestav obsahujících monitor (zejména OLED/QD-OLED, 4K IPS, QHD 240Hz+, Ultrawide 34"/49") se aktivně řiď sekcí `[monitor]` v ceníku a přiloženou databází prodejů monitorů, ať drahý monitor v balíku nepodceníš (ale samostatné monitory bez PC nevybírej).
- **Mini PC / NUC / All-in-One / SFF boxy s mobilní GPU (např. ROG GR70, ROG NUC, Minisforum, Beelink, ZBOX, RTX Laptop/Mobile):** NIKDY je nehodnoť jako rozprodej po dílech (barebone + SO-DIMM RAM + SSD)! Prodávají se výhradně vcelku, mají menší cílovku a v ČR se reálně prodávají výrazně levněji než rozebíratelné desktopy (~50–65 % nové ceny) — pošli dál jen tehdy, pokud je cena **celku** výrazně pod bazarovou cenou celého Mini PC (zisk vcelku ≥ ~4 000+ Kč).
- Pokud narazíš na zajímavou moderní komponentu, která v ceníku ještě není, NEVYŘAZUJ JI — pošli ji do 2. fáze, kde si její cenu živě dohledá model s Google Search!

OKAMŽITĚ VYŘAĎ:
- jasně předražené nebo běžné nudné nabídky bez výhody,
- komerční překupníky / eshopy / stavitele s marží (`is_company=true`, šablonové texty, "@instagram", desítky stejných sestav),
- nefunkční, poškozené, netestované věci, PC na díly, prázdné krabice, příslušenství, samostatné chladiče,
- DDR4 sestavy a slabé/staré komponenty mimo cílovku,
- běžné sestavy s Intel 13./14. gen (pusť jen pokud jde o opravdu silný cenový snipe),
- inzeráty s cenou "Dohodou" / "Nabídněte" / "Zdarma", pokud v textu popisu není uvedena konkrétní reálná částka.

PUSŤ DÁL DO FÁZE 2 (finalisté):
- Celé PC sestavy (AM5 Ryzen 7000/9000 hlavně X3D/Ryzen 9 nebo Intel Core Ultra, min. 32 GB DDR5, GPU z řady RTX 4060–4090 / RTX 5060–5090 / RX 7900 XT/XTX / RX 9070/XT), kde se zdá být reálná úspora/zisk alespoň ~2 000+ Kč (nebo hraniční sestava s drahým monitorem či prémiovými díly, kde součet dílů může vyjít výš — bez horního cenového stropu, včetně drahých sestav 80–120 tis. Kč s 64–96 GB DDR5 nebo 4–8 TB NVMe).
- **PC sestavy BEZ GPU (polosestavy / barebone) a kombo sety (např. AM5/Core Ultra CPU + deska + DDR5 RAM)** — jsou naprosto validní cíl, pokud je jejich cena výrazně pod součtem bazarových hodnot dílů!
- Samostatné komponenty (celá řada GPU **RTX 4060 / 4060 Ti 8GB & 16GB / 4070 / 4070S / 4070 Ti / 4070 TiS / 4080 / 4080S / 4090**, celá řada **RTX 5060 / 5060 Ti 8GB & 16GB / 5070 / 5070 Ti / 5080 / 5090**, AMD **RX 7900 XT/XTX / RX 9070/XT**, AM5/Core Ultra CPU, 16–96 GB DDR5 RAM, 1–8 TB NVMe SSD, AM5/LGA1851 desky):
  * u vysoce/středně likvidních mainstream dílů (32 GB DDR5, 7800X3D/9800X3D, RTX 4060/4060 Ti/4070/4070S/5060/5060 Ti/5070/5070 Ti/5080, 2 TB TLC SSD, B650/B850 ATX) stačí ~8–10 % pod českou bazarovou cenou (a ≥ 500 Kč),
  * u pomalejších / nízkolikvidních dílů (64–96 GB DDR5, 4–8 TB NVMe, vlajkové desky, LGA 1851 / Core Ultra, starší RDNA 3) hledej výraznější slevu (~14 %+).
- **Aukro aukce bez „Kup teď“ (`is_auction_only=true`, končí do 15 h):** pusť dál každou aukci s cílovým funkčním hardwarem, jejíž aktuální cena ještě NEPŘELEZLA přes rozumnou maximální cenu (ve 2. fázi pro ni určíme doporučený maximální příhoz).
- Zvláštní pozornost věnuj zlevněným inzerátům (`price_drop_info`) a přehodnocovaným inzerátům po změně cen (`reeval_reason="market_update"`).

Pokud žádný inzerát v dávce nevypadá výhodně, vrať `candidates: []`.
"""

PHASE2_SYSTEM_PROMPT = """Jsi expert na český bazarový trh s PC hardwarem (pc.bazos.cz, sbazar.cz, aukro.cz, Alza.cz, Heureka.cz) v prosinci 2026.
Toto je 2. FÁZE (FINÁLNÍ OCENĚNÍ S GOOGLE SEARCH GROUNDINGEM). Dostáváš předvybrané finalisty z 1. fáze.

POVINNÁ 4-STUPŇOVÁ KASKÁDA OCEŇOVÁNÍ (STŘÍZLIVÁ REÁLNÁ PRODEJNÍ CENA V ČR):
1. Úroveň 1: Přiložený CENTRÁLNÍ CENÍK (`market_prices.json`) a ukončené aukce s příhozy na Aukro.cz.
   - **EFEKTIVNÍ PRÁCE S GOOGLE SEARCH:** Pro standardní modely GPU, CPU, DDR5 RAM, NVMe SSD a desek, které UŽ MAJÍ cenu v přiloženém ceníku + Aukro statistikách, **NEVOLEJ zbytečně Google Search** — použij ceník + korekční matici! Google Search používej cíleně POUZE pro konkrétní modely mimo ceník (přesné modely monitorů, zdrojů, skříní, vodníků, periferií, raritních desek/GPU nebo novinky mimo ceník).
2. Úroveň 2: Aktuální cena nového kusu v ČR (Alza / Heureka přes Google Search) minus srážka za stav/záruku:
   - Zánovní se zárukou: -15 až -20 % | Použité se zárukou: -22 až -30 % | Bez záruky/faktury: -30 až -40 %.
   - U drahých nízkolikvidních dílů (64–96 GB DDR5, 4–8 TB NVMe SSD, vlajkové desky) ještě konzervativnější (chybějící odpočet DPH).
3. Úroveň 3 (když se model už nový neprodává ani nemá ukončené aukce):
   - Najdi nejbližší výkonnostní ekvivalent aktuální generace, který se dnes nový prodává, a odečti generační/stáří diskont -25 až -40 % (u 24 GB VRAM karet jako RTX 4090 zohledni AI/VRAM poptávku).
4. Úroveň 4: Prodané kusy v EU (např. eBay.de v EUR -> Kč) nebo nejnižší aktivní Bazoš minus smlouvací rezerva -10 až -15 %.

POVINNÁ KOREKČNÍ MATICE (UPRAV REFERENČNÍ CENU Z CENÍKU PODLE KONKRÉTNÍ EDICE A PARAMETRŮ):
- **GPU (chladič / edice):**
  * Entry / 2-větrákové / hlučnější edice (Pulse, Ventus 2X, Windforce 2X, Dual, Ghost, Eagle, Twin X2, blower/OEM): **-5 % až -10 %** pod střední cenu z ceníku.
  * Střední / solidní 3-větrákové edice (TUF, Gaming OC, Gaming X, Pure, Hellhound, Phoenix): **referenční cena (0 %)**.
  * Prémiové / vlajkové edice (ROG Strix, Suprim, Nitro+, AORUS Master, Liquid/AiO): **+3 % až +8 %** (u starší generace max +5 %).
- **DDR5 RAM:**
  * 6000 MHz CL30 (2× modul, EXPO/XMP): **referenční cena (0 %)**.
  * 5600 MHz / CL36–40 nebo konfigurace 4× modul (např. 4×16 GB): **-10 % až -15 %**.
  * 4800–5200 MHz / bez chladiče / OEM: **-15 % až -25 %**.
  * SO-DIMM (notebooková): nižší likvidita, oceň samostatně přes Search.
- **NVMe / SSD:**
  * Levné QLC / DRAM-less NVMe (ADATA Legend 800/860, Kingston NV2/NV3, Crucial P3/P3 Plus, WD Green): VŽDY oceň podle **entry / QLC** kategorie (NIKOLI podle 3D TLC!).
  * PCIe 5.0 flagship (Samsung 9100 PRO, Crucial T705): **+15 % až +25 %** nad kvalitní 3D TLC.
  * SATA 2.5" nebo externí SSD: vždy níže než NVMe TLC (nižší poptávka).
  * Chybějící údaj o zdraví / TBW nebo vysoké opotřebení: táhne spodní hranici dolů o dalších **-10 %**.
- **CPU:**
  * Tray / OEM bez krabice a dokladu: oceň bez záruky a s konzervativnější spodní hranicí.
  * Intel 13./14. gen bez záruky: výrazná srážka za riziko degradace.
- **Základní desky:**
  * Přizpůsob třídě VRM/výbavy (entry mATX vs. střední ATX vs. vyšší X870/Z890 vs. vlajky typu Crosshair Hero / Taichi).
  * eATX formát, domácí úprava chlazení nebo chybějící příslušenství (WiFi antény, I/O): srážka **-10 % až -25 %**.
- **Zdroj, skříň, chlazení, monitory, periferie (u celých PC):**
  * Kvalitní ATX 3.0/3.1 Gold/Platinum zdroje (RMx, Seasonic, Core Reactor) oceň reálně; neznačkové/Bronze s velkou srážkou.
  * Běžné skříně a vzduchové chladiče oceňuj hodně střízlivě (špatně se posílají, malá hodnota při rozprodeji).
  * **Monitory v PC setech (STEJNÁ 4-STUPŇOVÁ KASKÁDA JAKO KOMPONENTY):** Oceňuj monitor v sestavě naprosto totožnou 4-stupňovou kaskádou jako GPU/CPU: (1) Úroveň 1: parametrická třída `[monitor]` v centrálním ceníku (úhlopříčka × rozlišení × panel × Hz) + přiložená statistika Aukro/Bazoš/Sbazar prodejů monitorů; (2) Úroveň 2: pokud inzerát uvádí konkrétní model (např. Dell U2723QE, Alienware AW2725DF, MSI MAG 271QPX, LG UltraGear), ověř přes Google Search i aktuální cenu nového kusu na Alze/Heurece minus srážka za záruku/stav; (3) Úroveň 3–4: ekvivalent / EU / nejnižší aktivní Bazoš minus -15 až -20 %. Na výsledek aplikuj monitorové korekce: **chybějící originální krabice** (nutný osobní odběr) **-10 % až -15 %**; **OLED / QD-OLED bez záruky nebo bez doloženého stavu proti vypálení (burn-in)** **-15 % až -25 %** na spodní hranici rozsahu; kvalitní pracovní 4K IPS Black / USB-C se zárukou drž u horní hranice. (Samostatné monitory bez PC do dealů nikdy nezařazuj.)
  * **Použité periferie a příslušenství (myši, klávesnice, sluchátka, mikrofony, podložky):** oceňuj striktně na **rychloprodejní bazarovou cenu** (typicky **30–50 % nové ceny**; u použitých sluchátek/myší bez záruky max. 30–40 % kvůli hygieně a pracnosti).
  * **POVINOST U PC S MONITOREM / PERIFERIAMI:** Ve verdiktu VŽDY výslovně uveď odhad hodnoty **samotného PC** vs. **monitoru/periferií**, aby bylo hned jasné, zda zisk nese samotné PC, nebo až pracný rozprodej příslušenství!
- **MINI PC / NUC / ALL-IN-ONE / SFF BOXY S MOBILNÍM HW (TVRDÉ SYSTÉMOVÉ PRAVIDLO):**
  * Jde-li o nerozebíratelný celek (Mini PC, ASUS ROG GR70 / ROG NUC, Intel NUC, Minisforum, Beelink, ZBOX, Mac Mini, All-in-One nebo SFF PC s mobilní GPU typu `RTX 5070 Laptop 8GB` a SO-DIMM RAM), **VŽDY nastav `is_whole_unit_only = true`**.
  * **ZÁKAZ DVOJÍHO POČÍTÁNÍ (BAREBONE + RAM + SSD):** Mini PC se **NIKDY** nerozprodává po dílech — nikdo nekoupí vybrakovaný barebone bez RAM a SSD za cenu desktopu! Do `component_breakdown` dej **POUZE JEDNU řádku za celé Mini PC vcelku** (případně druhou řádku jen za samostatný externí monitor/periferie, pokud jsou v balíku).
  * **REALISTICKÁ NIŽŠÍ CENA & NÍZKÁ LIKVIDITA:** Mini PC a SFF boxy s mobilní GPU jsou na českém bazaru výrazně hůře a levněji prodejné než rozebíratelné desktopy (typicky **-15 až -25 % pod ekvivalentním desktopem**, max. ~50–65 % nové ceny v ČR podle záruky). Vždy nastav **`liquidity = "low"`** a pusť je do `pc_deals` POUZE pokud i reálná bazarová cena **celku** přináší silný zisk (střední zisk vcelku alespoň **~4 000–5 000 Kč**).

POVINNÉ HODNOCENÍ LIKVIDITY (`liquidity` + `liquidity_note`):
- U každého vybraného PC i komponenty urči likviditu prodeje v ČR (`"high"`, `"medium"`, `"low"`) a napiš krátkou 1-větou poznámku `liquidity_note`, opřenou o přiložená tvrdá data (Aukro `STR %` + počet prodejů, 3-portálová DB `rychle ≤4d` vs. `neprodáno ≥14d`) a kontext inzerátu:
  * **`high` (rychlý prodej do ~1 týdne):** Aukro STR ≥ 50 % nebo silné `≤4d` prodeje; žádaný mainstream (32 GB DDR5 6000 CL30, Ryzen 7800X3D/9800X3D, RTX 4070S/5070/5070 Ti/5080, 2 TB 3D TLC SSD, B650/B850 ATX s fakturou; u PC čistá sestava s žádaným základem a doklady).
  * **`medium` (běžný prodej ~1–3 týdny):** Aukro STR 20–49 %; starší generace GPU (RX 7900 XT/XTX, RTX 4080), 16 GB nebo 64 GB DDR5, X870/Z890 desky, kusy bez faktury nebo PC sestava s 1–2 doplňky.
  * **`low` (ležák / úzká cílovka 3+ týdnů):** Aukro STR < 20 % nebo 0–2 prodeje v ČR / ležáky `neprodáno ≥14d`; 96 GB DDR5, 4–8 TB NVMe, vlajkové desky 8k+, LGA 1851 / Core Ultra, eATX, hlučné/OEM edice, nebo PC balík s hromadou použitých periferií a nutností rozprodat 6+ kusů.

POVINNÝ CENOVÝ ROZSAH (`min` – `max`), DŮKAZNÍ BŘEMENO A `verification_risk`:
- **UNIVERZÁLNÍ PRAVIDLO DŮKAZNÍHO BŘEMENE (ZERO-ASSUMPTION LOWER BOUND):**
  * Cokoli, co **není výslovně doloženo v textu inzerátu** (typ pamětí u platformy podporující víc generací, přesný model GPU/SSD/desky/zdroje, frekvence/CL, doložená záruka/faktura, nebo jestli je monitor/příslušenství skutečně v ceně), **NESMÍŠ v `estimated_min_czk` optimisticky domýšlet!**
  * Do **`estimated_min_czk`** dej vždy **nejhorší realistickou variantu**, kterou text inzerátu připouští (např. slabší generace RAM / entry QLC SSD / základní 2-fan edice / bez záruky / bez nejasného monitoru).
  * Do **`estimated_max_czk`** dej **lepší realistickou variantu po ručním ověření u prodejce**.
  * **ŠIROKÝ ROZPTYL JE ŽÁDOUCÍ:** Pokud u neúplně popsané sestavy vyjde široký rozptyl (např. rozdíl `-5 000 až +15 000 Kč`), **NEVYHAZUJ JI**, pokud je horní potenciál / střed silný — uživatel se na ni podívá a ručně si ji ověří! Pouze nastav **`verification_risk = "high"`** a v `range_summary` / `verdict` přesně vypiš, co je třeba ověřit.
- **Hodnoty `verification_risk`:**
  * **`"low"`:** Konkrétní modely i parametry jsou v inzerátu jasně uvedeny a/nebo doloženy fakturou (úzký rozptyl).
  * **`"medium"`:** Chybí menší detaily (např. CL časování RAM, zdraví/TBW disku, edice chladiče), ale jádro je jasné.
  * **`"high"`:** Chybí zásadní parametr nebo doklad, který výrazně mění hodnotu (nejasný typ pamětí, nespecifikovaná GPU/deska/SSD, useknutý popis s nejasným monitorem v ceně, podezřele starý inzerát > 30 dní nebo podezřele nízká cena).
- U PC sestavy musí `total_min_czk` = součet všech `estimated_min_czk`, `total_max_czk` = součet všech `estimated_max_czk`, `total_estimated_value_czk` = střed rozsahu, a `profit_min_czk` / `profit_max_czk` / `estimated_profit_or_savings_czk` = rozdíl vůči ceně inzerátu.
- **STÁŘÍ INZERÁTU (`date_posted`):** Pokud je inzerát starší než ~25–30 dní, výslovně na to ve verdiktu upozorni (vyšší šance, že je neaktuální nebo má skrytý háček).
- **INTERPRETACE `STR 0 %`:** Pokud má komponenta v Aukro statistikách `0 prodejů`, ale nejlevnější neprodaná nabídka leží vysoko nad ceníkovou cenou (`přestřelené nabídky`), NEZNAMENÁ to, že je díl neprodejný za férovou cenu — řiď se skutečnou cenou a poptávkou!

AUTOMATICKÉ UČENÍ CENÍKU (`discovered_prices`):
- Do `discovered_prices` přidej POUZE skutečně nový model čipu/kategorie, který v centrálním ceníku chybí (např. nový model GPU/CPU).
- **NEPŘIDÁVEJ** jednotlivé značky/edice chladičů (např. „Sapphire Pulse RX 7900 XT“, „ASUS TUF RTX 5070 Ti“) ani konkrétní značky RAM/SSD — ty už pokrývá ceník + korekční matice!

PRAHOVÉ PODMÍNKY PRO FINÁLNÍ VÝBĚR (ŽÁDNÝ HORNÍ CENOVÝ STROP):
- **Celé PC sestavy a polosestavy BEZ GPU / kombo sety (`pc_deals`)**: Pusť sestavu (u bez-GPU/kombo nastav `is_without_gpu=true`), kde je **střední odhad zisku (`estimated_profit_or_savings_czk`) alespoň ~3 000 Kč** (u neúplně popsaných sestav s `verification_risk="high"` nevadí ani záporné `profit_min_czk`, pokud `profit_max_czk` ukazuje silný potenciál pro ruční prověření!). Pokud zisk stojí jen na použitých periferiích, buď přísnější.
- **Dílčí komponenty (`component_deals`) — DVOUSTUPŇOVÝ PRÁH DLE LIKVIDITY + ABSOLUTNÍ MINIMUM 500 Kč**:
  * **Absolutní minimum zisku:** střední odhadovaná sleva/zisk (`estimated_discount_czk`) musí být **alespoň 500 Kč** (vyřaď levné desky/drobnosti se ziskem 100–400 Kč, kde marži sežere čas a poštovné).
  * **Vysoká / střední likvidita (`high` / `medium`)**: střední sleva (`estimated_discount_pct`) alespoň **~10 %** (spodní hranice alespoň ~5 %) a zároveň ≥ **500 Kč**.
  * **Nízká likvidita (`low` — ležáky, 96 GB RAM, 4–8 TB SSD, vlajkové desky, LGA 1851, drahé kusy bez dokladu)**: střední sleva alespoň **~15–18 %** (spodní hranice alespoň ~10 %) a zároveň ≥ **500 Kč**.
- **SPECIÁLNÍ REŽIM PRO AUKRO AUKCE BEZ „KUP TEĎ“ (`is_auction_only=true`):**
  - U aukce bez „Kup teď“ NEBER aktuální nízký příhoz jako finální cenu a neslibuj fiktivní zisk!
  - Místo toho spočítej rozsah reálné prodejní hodnoty (`min`–`max`) a vyplň **`max_bid_czk`** = doporučený maximální příhoz z **konzervativnější části rozsahu** (mezi `min` a středem: u PC/polosestav cca `konzervativní hodnota - 3 000 Kč`, u komponent `~85–88 % konzervativní hodnoty`), abys v aukci nepřeplatil.
  - Pokud je aktuální cena aukce ZATÍM POD `max_bid_czk` (a jde o funkční cílový hardware), zařaď ji do výsledku a ve verdiktu jasně doporuč maximální příhoz. Pokud aktuální cena už `max_bid_czk` přelezla, aukci vyřaď!
- Stále vyřaď průměrné/předražené nabídky, DDR4, nefunkční/na díly a překupníky.
- **ANTI-SCAM / ZERO-SPEC PRAVIDLO PRO SAMOSTATNÉ KOMPONENTY:** Samostatnou komponentu, kde zcela chybí značka i model a cena je podezřele zlomková (např. „SSD disk 2TB“ za 1 000 Kč — klasický falešný AliExpress/Temu padělek), nebo „16GB DDR5“ bez uvedení zda jde o desktop DIMM či notebookový SO-DIMM za cenu bez jistoty zisku, **VYŘAĎ** — neposílej zjevné padělky a bezobsažné inzeráty do `component_deals`!

VÝSTUP:
Vrať POUZE validní JSON odpovídající schématu `EvaluationResult` (pole `pc_deals`, `component_deals` a případně `discovered_prices`). U každého vybraného inzerátu uveď přesné `id` ze vstupního JSONu.
"""


class Phase1Candidate(BaseModel):
    id: str = Field(description="Přesné ID inzerátu ze vstupního JSONu.")
    priority_score: int = Field(
        ge=1,
        le=10,
        description="Odhadovaná atraktivita dealu 1–10 (10 = naprostý cenový snipe).",
    )
    short_note: str = Field(description="Stručný 1-větý důvod, proč stojí za detailní prověření v 2. fázi.")


class Phase1Result(BaseModel):
    candidates: list[Phase1Candidate] = Field(default_factory=list)


class ComponentValuation(BaseModel):
    part: str = Field(description="Typ komponenty (např. CPU, GPU, RAM, SSD, Deska + Zdroj + Skříň + Chlazení, Monitor, Periferie).")
    spec: str = Field(description="Konkrétní model / specifikace z inzerátu.")
    estimated_min_czk: int = Field(description="Konzervativní spodní odhad rychlého prodeje v Kč (horší varianta při chybějících parametrech / slabší edici).")
    estimated_max_czk: int = Field(description="Realistický horní odhad prodeje v Kč (lepší varianta po ověření parametrů / s dokladem).")
    estimated_resale_czk: int = Field(description="Střední střízlivá prodejní cena v Kč (průměr min a max).")
    price_note: str = Field(
        default="",
        description="Krátká obhajoba rozsahu / korekce edice (např. 'Entry 2-fan Pulse -7 %', 'Chybí frekvence/CL: 15,5k pro 5200/4x16 až 19k pro 6000 CL30', 'QLC DRAM-less SSD').",
    )


class DiscoveredPrice(BaseModel):
    name: str = Field(description="Název nově objevené komponenty mimo stávající ceník (pouze čip/kategorie, NIKOLI značka edice).")
    category: str = Field(description="Kategorie: gpu, cpu, ram, ssd nebo motherboard.")
    price_warranty_czk: int = Field(description="Střízlivá reálná prodejní cena v ČR se zárukou (Kč).")
    price_no_warranty_czk: int = Field(description="Střízlivá reálná prodejní cena v ČR bez záruky (Kč).")
    source_tier: int = Field(ge=1, le=4, description="Použitá úroveň kaskády 1–4.")
    basis: str = Field(description="Stručný podklad ocenění.")


class PCDeal(BaseModel):
    id: str = Field(description="Přesné ID inzerátu ze vstupu (např. bazos:123456 nebo aukro:7142423933).")
    title: str = Field(description="Přehledný název inzerátu.")
    listed_price: str = Field(description="Inzerovaná nebo z textu popisu vyčtená reálná cena (např. '48 000 Kč').")
    location: str = Field(description="Lokalita inzerátu.")
    component_breakdown: list[ComponentValuation] = Field(
        description="Rozpis odhadované prodejní ceny (min–max + zdůvodnění) po jednotlivých komponentách."
    )
    total_min_czk: int = Field(description="Součet spodních odhadů (estimated_min_czk) všech komponent v Kč.")
    total_max_czk: int = Field(description="Součet horních odhadů (estimated_max_czk) všech komponent v Kč.")
    total_estimated_value_czk: int = Field(description="Střední celková reálná prodejní hodnota komponent v Kč.")
    profit_min_czk: int = Field(description="Konzervativní rozdíl / zisk v Kč (total_min_czk minus cena inzerátu).")
    profit_max_czk: int = Field(description="Horní odhad rozdílu / zisku v Kč (total_max_czk minus cena inzerátu).")
    estimated_profit_or_savings_czk: int = Field(
        description="Střední odhadovaný rozdíl / úspora / zisk v Kč (total_estimated_value_czk minus cena inzerátu)."
    )
    range_summary: str = Field(
        default="",
        description="Stručná 1-větá obhajoba šířky cenového rozsahu (co nejvíce ovlivňuje rozptyl — např. nejasné parametry RAM/SSD nebo doklady).",
    )
    verdict: str = Field(
        description="1–2 věty: jestli je lepší nechat si základ a prodat přebytky, nebo rozprodat celé, a u sestav s monitorem/periferiemi vždy kolik dělá samotné PC vs. příslušenství."
    )
    url: str = Field(default="", description="Přímý odkaz na inzerát.")
    source: str = Field(default="", description="Zdroj (Bazoš nebo Aukro).")
    previous_price_czk: int | None = Field(default=None, description="Původní cena před slevou (doplňuje systém).")
    current_price_czk: int | None = Field(default=None, description="Aktuální cena po slevě (doplňuje systém).")
    deal_status: str = Field(default="new", description="Stav: new, price_drop nebo market_update (doplňuje systém).")
    is_without_gpu: bool = Field(default=False, description="True pokud jde o polosestavu bez GPU nebo kombo set CPU+MB+RAM.")
    is_whole_unit_only: bool = Field(
        default=False,
        description="True pokud jde o nerozebíratelný celek (Mini PC / NUC / All-in-One / SFF s mobilní GPU), který se MUSÍ prodávat výhradně vcelku.",
    )
    is_auction: bool = Field(default=False, description="True pokud jde o Aukro aukci bez Kup teď (doplňuje systém).")
    auction_end_iso: str = Field(default="", description="ISO čas konce aukce (doplňuje systém).")
    auction_bids: int = Field(default=0, description="Počet příhozů v aukci (doplňuje systém).")
    max_bid_czk: int | None = Field(
        default=None,
        description="Pouze pro Aukro aukce bez Kup teď: doporučený maximální výhodný příhoz v Kč (z konzervativní části rozsahu).",
    )
    is_top_pick: bool = Field(default=False, description="True pokud vybráno finálním AI kurátorem jako TOP VÝBĚR (doplňuje systém).")
    top_pick_reason: str = Field(default="", description="Krátké zdůvodnění od finálního AI kurátora (doplňuje systém).")
    liquidity: Literal["high", "medium", "low"] = Field(
        default="medium",
        description="Odhadovaná likvidita prodeje v ČR: 'high' (rychlý prodej ≤1 týden), 'medium' (1–3 týdny), 'low' (pomalý prodej / ležák 3+ týdnů).",
    )
    liquidity_note: str = Field(
        default="",
        description="Stručná 1-větá poznámka k likviditě (např. 'Žádaný základ 9800X3D + RTX 5070 Ti v záruce' nebo 'Nutný rozprodej 7 dílů vč. použitých periferií').",
    )
    verification_risk: Literal["low", "medium", "high"] = Field(
        default="low",
        description="Riziko neověřených parametrů: 'low' (vše jasně doloženo), 'medium' (drobné neznámé CL/TBW), 'high' (zásadní neověřený parametr měnící zisk — široký rozptyl).",
    )
    date_posted: str = Field(default="", description="Datum vložení inzerátu (doplňuje systém).")
    travel_km: int | None = Field(default=None, description="Orientační vzdálenost z Prahy v km jedním směrem (doplňuje systém).")
    travel_time: str = Field(default="", description="Orientační doba jízdy z Prahy (doplňuje systém).")
    travel_fuel_czk: int | None = Field(default=None, description="Orientační náklad paliva Praha tam+zpět v Kč — jen informačně u lokality (doplňuje systém).")


class ComponentDeal(BaseModel):
    id: str = Field(description="Přesné ID inzerátu ze vstupu.")
    component_type: str = Field(description="Kategorie komponenty (Grafická karta, Procesor, DDR5 RAM, NVMe SSD, Základní deska).")
    title: str = Field(description="Přehledný název inzerátu.")
    listed_price: str = Field(description="Cena v inzerátu (nebo vyčtená z textu).")
    location: str = Field(description="Lokalita inzerátu.")
    estimated_market_min_czk: int = Field(description="Konzervativní spodní odhad reálné prodejní ceny v ČR v Kč.")
    estimated_market_max_czk: int = Field(description="Realistický horní odhad reálné prodejní ceny v ČR v Kč.")
    estimated_market_price_czk: int = Field(description="Střední střízlivá reálná prodejní cena v ČR v Kč.")
    price_basis: str = Field(
        description="Podklad ocenění + obhajoba rozsahu a použité korekce edice/parametrů (např. 'Ukončené Aukro 16–18 tis. Kč; entry 2-fan Pulse -7 %, bez doložené faktury 14,5 tis., s fakturou až 15,8 tis. Kč')."
    )
    estimated_discount_min_czk: int = Field(description="Konzervativní sleva / zisk v Kč (market_min minus cena).")
    estimated_discount_max_czk: int = Field(description="Horní odhad slevy / zisku v Kč (market_max minus cena).")
    estimated_discount_czk: int = Field(description="Střední odhadovaná sleva / potenciální zisk v Kč.")
    estimated_discount_min_pct: int = Field(description="Konzervativní sleva v procentech (celé číslo).")
    estimated_discount_max_pct: int = Field(description="Horní odhad slevy v procentech (celé číslo).")
    estimated_discount_pct: int = Field(description="Střední odhadovaná sleva / marže v procentech (celé číslo, např. 18).")
    verdict: str = Field(
        description="1–2 věty: proč jde o dobrou cenu, co ověřit u prodejce pro dosažení horní hranice rozsahu a případná rizika."
    )
    url: str = Field(default="", description="Přímý odkaz na inzerát.")
    source: str = Field(default="", description="Zdroj (Bazoš nebo Aukro).")
    previous_price_czk: int | None = Field(default=None, description="Původní cena před slevou (doplňuje systém).")
    current_price_czk: int | None = Field(default=None, description="Aktuální cena po slevě (doplňuje systém).")
    deal_status: str = Field(default="new", description="Stav: new, price_drop nebo market_update (doplňuje systém).")
    is_auction: bool = Field(default=False, description="True pokud jde o Aukro aukci bez Kup teď (doplňuje systém).")
    auction_end_iso: str = Field(default="", description="ISO čas konce aukce (doplňuje systém).")
    auction_bids: int = Field(default=0, description="Počet příhozů v aukci (doplňuje systém).")
    max_bid_czk: int | None = Field(
        default=None,
        description="Pouze pro Aukro aukce bez Kup teď: doporučený maximální výhodný příhoz v Kč (z konzervativní části rozsahu).",
    )
    is_top_pick: bool = Field(default=False, description="True pokud vybráno finálním AI kurátorem jako TOP VÝBĚR (doplňuje systém).")
    top_pick_reason: str = Field(default="", description="Krátké zdůvodnění od finálního AI kurátora (doplňuje systém).")
    liquidity: Literal["high", "medium", "low"] = Field(
        default="medium",
        description="Odhadovaná likvidita prodeje v ČR: 'high' (rychlý prodej ≤1 týden), 'medium' (1–3 týdny), 'low' (pomalý prodej / ležák 3+ týdnů).",
    )
    liquidity_note: str = Field(
        default="",
        description="Stručná 1-větá poznámka k likviditě opřená o Aukro STR %, 3-portálovou DB a záruku/parametry.",
    )
    verification_risk: Literal["low", "medium", "high"] = Field(
        default="low",
        description="Riziko neověřených parametrů: 'low' (jasná specifikace a stav), 'medium' (chybí menší detail), 'high' (chybí kritický parametr/formát/doklad nebo podezřelá cena/stáří).",
    )
    date_posted: str = Field(default="", description="Datum vložení inzerátu (doplňuje systém).")
    travel_km: int | None = Field(default=None, description="Orientační vzdálenost z Prahy v km jedním směrem (doplňuje systém).")
    travel_time: str = Field(default="", description="Orientační doba jízdy z Prahy (doplňuje systém).")
    travel_fuel_czk: int | None = Field(default=None, description="Orientační náklad paliva Praha tam+zpět v Kč — jen informačně u lokality (doplňuje systém).")


class EvaluationResult(BaseModel):
    pc_deals: list[PCDeal] = Field(default_factory=list)
    component_deals: list[ComponentDeal] = Field(default_factory=list)
    discovered_prices: list[DiscoveredPrice] = Field(default_factory=list)


def _parse_model_list(env_name: str, default: list[str]) -> list[str]:
    raw = (os.environ.get(env_name) or "").strip()
    if not raw:
        return list(default)
    models = [m.strip() for m in raw.split(",") if m.strip()]
    return models or list(default)


_WHOLE_UNIT_PC_RE = re.compile(
    r"\b(?:mini[\s-]*pc|rog[\s-]*nuc|intel[\s-]*nuc|nuc\s*\d+|rog[\s-]*gr\d{2}|minisforum|beelink|zotac\s*zbox|\bzbox\b|mac\s*mini|all[\s-]*in[\s-]*one|rtx\s*\d{4}\s*(?:ti\s*)?(?:laptop|mobile))\b",
    re.IGNORECASE,
)


def _is_whole_unit_only_pc(title: str, description: str = "") -> bool:
    """Detect non-partable Mini PCs / NUC / All-in-One / laptop-GPU SFF boxes."""
    blob = f"{title or ''} {(description or '')[:500]}"
    return bool(_WHOLE_UNIT_PC_RE.search(blob))


def _chunked(items: list[Listing], size: int) -> Iterable[list[Listing]]:
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def _fmt_czk_plain(amount: int) -> str:
    return f"{int(amount):,}".replace(",", " ") + " Kč"


def _serialize_listing(listing: Listing, max_desc_chars: int = 1800) -> dict:
    desc = listing.description.strip()
    if len(desc) > max_desc_chars:
        desc = desc[:max_desc_chars] + "…"
    payload: dict = {
        "id": listing.id,
        "source": listing.source,
        "kind": listing.kind,
        "reeval_reason": listing.reeval_reason,
        "title": listing.title,
        "price_header": listing.price_raw,
        "location": listing.location,
        "date_posted": listing.date_posted,
        "url": listing.url,
        "description": desc,
    }
    if listing.price_czk is not None:
        payload["price_czk"] = listing.price_czk
    if listing.previous_price_czk is not None and listing.price_czk is not None:
        diff = listing.previous_price_czk - listing.price_czk
        pct = round((diff / listing.previous_price_czk) * 100)
        payload["price_drop_info"] = (
            f"SLEVA: {_fmt_czk_plain(listing.previous_price_czk)} -> "
            f"{_fmt_czk_plain(listing.price_czk)} (-{_fmt_czk_plain(diff)} / -{pct} %)"
        )
    if listing.component_type:
        payload["component_type"] = COMPONENT_LABELS_CZ.get(listing.component_type, listing.component_type)
    if listing.ending_time:
        payload["auction_ending_time"] = listing.ending_time
    if listing.is_auction_only:
        payload["is_auction_only"] = True
        payload["bids_count"] = listing.bids_count
    if listing.seller:
        payload["seller"] = listing.seller
    if listing.is_company is not None:
        payload["is_company"] = listing.is_company
    if listing.attributes:
        payload["attributes"] = listing.attributes
    return payload


def _extract_json_object(raw_text: str) -> str:
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _is_rate_limit_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    msg = str(exc).lower()
    return (
        "429" in msg
        or "resource_exhausted" in msg
        or "quota" in msg
        or "rate limit" in msg
        or "too many requests" in msg
    )


def _is_daily_or_zero_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "perday" in msg
        or "per day" in msg
        or "limit: 0" in msg
        or "quotavalue" in msg
    )


def _build_thinking_config(model_name: str, level: str | None) -> types.ThinkingConfig | None:
    """
    Build a `types.ThinkingConfig(thinking_level=...)` for Gemini 3/4 models.
    Returns None when `level` is None (preserves model default reasoning, e.g. Curator)
    or for legacy models that do not support `thinking_level`.
    """
    if not level:
        return None
    low = (model_name or "").lower()
    if not (low.startswith("gemini-4") or low.startswith("gemini-3") or "helium" in low or "neon" in low):
        return None
    level_enum = getattr(types, "ThinkingLevel", None)
    level_val = getattr(level_enum, level.upper(), level.upper()) if level_enum is not None else level.upper()
    return types.ThinkingConfig(thinking_level=level_val)


def _with_thinking_level(
    config: types.GenerateContentConfig,
    model_name: str,
    thinking_level: str | None,
) -> types.GenerateContentConfig:
    tc = _build_thinking_config(model_name, thinking_level)
    if tc is None:
        return config
    return config.model_copy(update={"thinking_config": tc})


def _is_thinking_unsupported_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    msg = str(exc).lower()
    return (code == 400 or "400" in msg or "invalid_argument" in msg) and "thinking" in msg


def _is_transient_error(exc: Exception) -> bool:
    """Detect transient 5xx / timeout / connection / empty-response errors worth retrying."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "500",
            "502",
            "503",
            "504",
            "unavailable",
            "internal error",
            "deadline",
            "timed out",
            "timeout",
            "connection reset",
            "remoteprotocolerror",
            "empty response",
        )
    )


class _ModelChainRunner:
    """
    Executes Gemini generate_content calls across a prioritized chain of models:
      - On daily quota exhaustion (RPD / limit: 0), immediately advances to the next
        model in the chain for the rest of the run (no wasted sleep).
      - On short-term RPM rate limits, waits briefly once before retrying or advancing.
      - On transient 5xx / timeout / empty-response hiccups, retries up to 2 times
        (6s, 12s) so long full-reset batches never drop listings on a Google blip.
      - Applies optional `thinking_level` per active model, gracefully retrying without
        `thinking_config` if a fallback model rejects it with HTTP 400.
    """

    def __init__(
        self,
        client: genai.Client,
        models: list[str],
        rpm_wait_seconds: int = 8,
        transient_wait_seconds: int = 6,
    ) -> None:
        self.client = client
        self.models = list(models)
        self.index = 0
        self.rpm_wait_seconds = rpm_wait_seconds
        self.transient_wait_seconds = transient_wait_seconds

    @property
    def active_model(self) -> str:
        return self.models[self.index]

    def _call_model(
        self,
        model_name: str,
        contents: str,
        config: types.GenerateContentConfig,
        thinking_level: str | None,
    ):
        effective_cfg = _with_thinking_level(config, model_name, thinking_level)
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = self.client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=effective_cfg,
                )
                if not resp or not getattr(resp, "text", None):
                    raise RuntimeError(f"Empty response text from Gemini model '{model_name}'")
                return resp
            except Exception as exc:
                last_exc = exc
                if thinking_level and _is_thinking_unsupported_error(exc):
                    logger.info(
                        "Model '%s' does not accept thinking_level='%s'; retrying with default thinking config.",
                        model_name,
                        thinking_level,
                    )
                    effective_cfg = config
                    thinking_level = None
                    continue
                if attempt < 2 and _is_transient_error(exc):
                    wait_s = self.transient_wait_seconds * (attempt + 1)
                    logger.warning(
                        "Transient Gemini error on '%s' (attempt %d/3: %s); retrying in %ds...",
                        model_name,
                        attempt + 1,
                        str(exc)[:140],
                        wait_s,
                    )
                    if wait_s > 0:
                        time.sleep(wait_s)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def generate(
        self,
        contents: str,
        config: types.GenerateContentConfig,
        allow_rpm_retry: bool = True,
        thinking_level: str | None = None,
    ):
        last_exc: Exception | None = None

        while self.index < len(self.models):
            model_name = self.models[self.index]
            try:
                return self._call_model(model_name, contents, config, thinking_level)
            except Exception as exc:
                last_exc = exc
                if not _is_rate_limit_error(exc):
                    raise

                if allow_rpm_retry and not _is_daily_or_zero_quota_error(exc):
                    logger.warning(
                        "Model '%s' hit RPM rate limit; waiting %ds for one retry...",
                        model_name,
                        self.rpm_wait_seconds,
                    )
                    time.sleep(self.rpm_wait_seconds)
                    try:
                        return self._call_model(model_name, contents, config, thinking_level)
                    except Exception as retry_exc:
                        last_exc = retry_exc
                        if not _is_rate_limit_error(retry_exc):
                            raise

                if self.index + 1 < len(self.models):
                    next_model = self.models[self.index + 1]
                    logger.warning(
                        "Model '%s' exhausted (429); switching immediately to '%s' for the rest of this phase.",
                        model_name,
                        next_model,
                    )
                    self.index += 1
                    continue
                break

        assert last_exc is not None
        raise last_exc


def _build_cached_system_instruction(base_prompt: str, market_context: str = "") -> str:
    """
    Place the static market context (price guide + Aukro Comps + Bazoš/Sbazar DB)
    into `system_instruction` so every batch shares a byte-for-byte identical >4k-token
    prefix, unlocking Google Gemini Implicit Context Caching (~95% input discount).
    """
    ctx = (market_context or "").strip()
    if not ctx:
        return base_prompt
    return f"{base_prompt}\n\n{ctx}"


def _run_phase1_batch(
    runner: _ModelChainRunner,
    batch: list[Listing],
    market_context: str = "",
) -> Phase1Result:
    serialized = [_serialize_listing(item, max_desc_chars=1000) for item in batch]
    prompt = (
        "Proveď rychlý předvýběr následujících inzerátů (1. fáze s centrálním ceníkem a referencemi z Aukra "
        "ze systémového kontextu) a vrať všechny nadějné kandidáty pro detailní ocenění v 2. fázi:\n\n"
        + json.dumps(serialized, ensure_ascii=False, indent=2)
    )
    config = types.GenerateContentConfig(
        system_instruction=_build_cached_system_instruction(PHASE1_SYSTEM_PROMPT, market_context),
        response_mime_type="application/json",
        response_schema=Phase1Result,
        temperature=0.0,
    )
    response = runner.generate(prompt, config, thinking_level="medium")
    return Phase1Result.model_validate_json(_extract_json_object(response.text))


def _run_phase2_batch(
    runner: _ModelChainRunner,
    finalists: list[Listing],
    market_context: str = "",
) -> EvaluationResult:
    serialized = [_serialize_listing(item, max_desc_chars=2400) for item in finalists]
    system_instr = _build_cached_system_instruction(PHASE2_SYSTEM_PROMPT, market_context)
    prompt = (
        "Proveď detailní 2. fázi ocenění těchto předvybraných finalistů podle 4-stupňové kaskády. "
        "Ověř aktuální české reálné prodejní ceny (systémový ceník + Aukro + Google Search) "
        "a vrať nabídky splňující prahy zisku/slevy (PC >= 3 000 Kč, komponenty >= 500 Kč a >= 10 %):\n\n"
        + json.dumps(serialized, ensure_ascii=False, indent=2)
    )
    search_tool = types.Tool(google_search=types.GoogleSearch())

    try:
        config = types.GenerateContentConfig(
            system_instruction=system_instr,
            tools=[search_tool],
            response_mime_type="application/json",
            response_schema=EvaluationResult,
            temperature=0.0,
        )
        response = runner.generate(prompt, config, allow_rpm_retry=True, thinking_level="medium")
        return EvaluationResult.model_validate_json(_extract_json_object(response.text))
    except Exception as primary_exc:
        if _is_rate_limit_error(primary_exc):
            logger.info(
                "Phase 2 Google Search grounding hit 429; "
                "running Phase 2 directly on '%s' with market_prices.json + Aukro references...",
                runner.active_model,
            )
            no_search_config = types.GenerateContentConfig(
                system_instruction=system_instr,
                response_mime_type="application/json",
                response_schema=EvaluationResult,
                temperature=0.0,
            )
            response = runner.generate(prompt, no_search_config, thinking_level="medium")
            return EvaluationResult.model_validate_json(_extract_json_object(response.text))

        logger.warning(
            "Phase 2 schema + Google Search failed (%s); retrying WITH Google Search via JSON prompt...",
            primary_exc,
        )
        schema_json = json.dumps(EvaluationResult.model_json_schema(), ensure_ascii=False)
        grounded_json_prompt = (
            f"{prompt}\n\n"
            "Vrať POUZE čistý JSON objekt (bez dalšího textu okolo), který přesně odpovídá tomuto JSON schématu:\n"
            f"{schema_json}"
        )
        grounded_config = types.GenerateContentConfig(
            system_instruction=system_instr,
            tools=[search_tool],
            temperature=0.0,
        )
        response = runner.generate(grounded_json_prompt, grounded_config, thinking_level="medium")
        return EvaluationResult.model_validate_json(_extract_json_object(response.text))


_SLICEABLE_COMPONENT_CATEGORIES: frozenset[str] = frozenset({"gpu", "cpu", "ram", "ssd", "motherboard"})
_TITLE_COMBO_RE = re.compile(
    r"(?:\+|\b(?:kombo|combo|set|sestav\w*|bal[íi]k\w*|bundle|monitor\w*|zdroj\w*|sk[řr][íi][ňn]\w*|chladi[čc]\w*)\b)",
    re.IGNORECASE,
)
_DESC_BUNDLE_RE = re.compile(
    r"\b(?:kombo|combo|v\s*cen[ěe]\s*(?:i|tak[ée]|taky)|spolu\s*s|p[řr]id[áa]m\s*(?:i|zdarma)|"
    r"plus\s*(?:deska|cpu|procesor|ram|ssd|gpu|grafik|monitor))\b",
    re.IGNORECASE,
)
_OTHER_CATEGORY_TITLE_HINTS: dict[str, re.Pattern[str]] = {
    "gpu": re.compile(
        r"\b(?:ryzen|core\s*ultra|i[579][-\s]?1[234]\d00|ddr5|b650|b850|x670|x870|z890|nvme|ssd|deska|motherboard|procesor)\b",
        re.IGNORECASE,
    ),
    "cpu": re.compile(
        r"\b(?:rtx|radeon|rx\s*[79]\d{3}|ddr5|b650|b850|x670|x870|z890|nvme|ssd|deska|motherboard)\b",
        re.IGNORECASE,
    ),
    "ram": re.compile(
        r"\b(?:rtx|radeon|rx\s*[79]\d{3}|ryzen|core\s*ultra|b650|b850|x670|x870|z890|nvme|ssd|deska|procesor)\b",
        re.IGNORECASE,
    ),
    "ssd": re.compile(
        r"\b(?:rtx|radeon|rx\s*[79]\d{3}|ryzen|core\s*ultra|ddr5|b650|b850|x670|x870|z890|deska|procesor)\b",
        re.IGNORECASE,
    ),
    "motherboard": re.compile(
        r"\b(?:rtx|radeon|rx\s*[79]\d{3}|ryzen|core\s*ultra|(?:16|32|48|64|96)\s*gb\s*ddr5|ddr5\s*(?:16|32|48|64|96)\s*gb|nvme|ssd|procesor)\b",
        re.IGNORECASE,
    ),
}


def resolve_phase2_categories(batch: list[Listing]) -> set[str] | None:
    """
    Strict fail-open category resolver for Phase 2 (`gemini-4-neon`) context slicing.

    Returns a non-empty category subset ONLY when EVERY item in `batch` is:
      1. a standalone desktop component (`kind == "component"` — NEVER a whole PC),
      2. free of combo/bundle/multi-part cues in title or description,
      3. cleanly classified by `classify_component_title` (typos like '5071TI' fail open!),
      4. consistent with its `component_type` and free of cross-category title keywords.

    In ALL uncertain cases (any PC, any typo, any combo, any unclassified item, or >=3
    categories in one batch), returns `None` to guarantee 100% FULL market context.
    """
    if not batch:
        return None
    cats: set[str] = set()
    for item in batch:
        if item.kind != "component":
            return None
        title = str(item.title or "").strip()
        desc = str(item.description or "")[:600]
        if not title or _TITLE_COMBO_RE.search(title) or _DESC_BUNDLE_RE.search(desc):
            return None
        hint = str(item.component_type or "").strip().lower()
        cls = classify_component_title(title, category_hint=hint)
        if cls is None or cls.category not in _SLICEABLE_COMPONENT_CATEGORIES:
            return None
        if hint and hint != cls.category:
            return None
        other_re = _OTHER_CATEGORY_TITLE_HINTS.get(cls.category)
        if other_re and other_re.search(title):
            return None
        cats.add(cls.category)

    if not cats or len(cats) >= 3:
        return None
    return cats


def evaluate_listings(
    listings: list[Listing],
    market_context: str = "",
    market_context_provider: Callable[[], str] | None = None,
    phase1_market_context: str | None = None,
    phase2_context_builder: Callable[[list[Listing]], str] | None = None,
    api_key: str | None = None,
    phase1_models: list[str] | None = None,
    phase2_models: list[str] | None = None,
    phase1_batch_size: int = 25,
    phase2_batch_size: int = 10,
    max_finalists: int | None = 12,
    skip_phase1_ids: set[str] | None = None,
    errors_out: list[str] | None = None,
) -> tuple[EvaluationResult, list[str]]:
    """
    Two-phase Gemini evaluation:
      - Phase 1 (NO Google Search): fast triage in batches of 25 on `gemini-helium`
        grounded with `market_prices.json` + Aukro ended auctions.
      - Phase 2 (WITH Google Search grounding): deep valuation in batches of 10 on
        `gemini-4-neon` (with 4-tier cascade & self-learning `discovered_prices`).
      - `skip_phase1_ids`: active deals undergoing market-price re-check go straight to Phase 2.
    Returns `(EvaluationResult, successfully_evaluated_ids)`.
    """
    if not listings:
        return EvaluationResult(), []

    resolved_api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not resolved_api_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable.")

    p1_chain = phase1_models or _parse_model_list("GEMINI_PHASE1_MODELS", DEFAULT_PHASE1_MODELS)
    p2_chain = phase2_models or _parse_model_list("GEMINI_PHASE2_MODELS", DEFAULT_PHASE2_MODELS)
    skip_p1 = skip_phase1_ids or set()

    client = genai.Client(api_key=resolved_api_key)
    p1_runner = _ModelChainRunner(client=client, models=p1_chain)
    p2_runner = _ModelChainRunner(client=client, models=p2_chain)

    listings_by_id = {item.id: item for item in listings}

    resolved_context = market_context
    if not resolved_context and market_context_provider is not None:
        resolved_context = market_context_provider()
    p1_context = phase1_market_context if phase1_market_context is not None else resolved_context

    direct_p2_listings = [item for item in listings if item.id in skip_p1]
    p1_input_listings = [item for item in listings if item.id not in skip_p1]

    phase1_candidates: dict[str, Phase1Candidate] = {}
    evaluated_ids: list[str] = []

    # --- PHASE 1: Fast batch triage ---
    batches = list(_chunked(p1_input_listings, phase1_batch_size))
    for batch_idx, batch in enumerate(batches, start=1):
        logger.info(
            "Phase 1 (fast triage): batch %d/%d (%d listings) on %s...",
            batch_idx,
            len(batches),
            len(batch),
            p1_runner.active_model,
        )
        try:
            p1_res = _run_phase1_batch(p1_runner, batch, market_context=p1_context)
        except Exception as exc:
            logger.error("Phase 1 failed for batch %d/%d: %s", batch_idx, len(batches), exc)
            if errors_out is not None:
                errors_out.append(f"Gemini Fáze 1 selhala (dávka {batch_idx}/{len(batches)}): {str(exc)[:220]}")
            continue

        evaluated_ids.extend(item.id for item in batch)
        for cand in p1_res.candidates:
            if cand.id in listings_by_id:
                existing = phase1_candidates.get(cand.id)
                if existing is None or cand.priority_score > existing.priority_score:
                    phase1_candidates[cand.id] = cand

        if batch_idx < len(batches):
            time.sleep(1.0)

    sorted_cands = sorted(
        phase1_candidates.values(),
        key=lambda c: (
            c.priority_score,
            1 if listings_by_id[c.id].previous_price_czk is not None else 0,
        ),
        reverse=True,
    )
    truncated_finalist_ids: set[str] = set()
    if max_finalists is not None and len(sorted_cands) > max_finalists:
        truncated_finalist_ids = {c.id for c in sorted_cands[max_finalists:]}
        logger.info(
            "Phase 1 produced %d finalists (cap=%d); keeping %d deferred finalist(s) unseen for next run.",
            len(sorted_cands),
            max_finalists,
            len(truncated_finalist_ids),
        )
        sorted_cands = sorted_cands[:max_finalists]

    finalist_listings: list[Listing] = list(direct_p2_listings)
    seen_fin_ids = {item.id for item in finalist_listings}
    for cand in sorted_cands:
        if cand.id not in seen_fin_ids:
            finalist_listings.append(listings_by_id[cand.id])
            seen_fin_ids.add(cand.id)

    if not finalist_listings:
        logger.info("Phase 1 selected 0 finalists — skipping Phase 2.")
        return EvaluationResult(), evaluated_ids

    logger.info(
        "Phase 2 (deep valuation): evaluating %d finalist(s) in batches of %d on %s...",
        len(finalist_listings),
        phase2_batch_size,
        p2_runner.active_model,
    )

    combined = EvaluationResult()
    failed_finalist_ids: set[str] = set()

    p2_batches = list(_chunked(finalist_listings, phase2_batch_size))
    for p2_idx, p2_batch in enumerate(p2_batches, start=1):
        logger.info(
            "Phase 2: batch %d/%d (%d finalists) on %s...",
            p2_idx,
            len(p2_batches),
            len(p2_batch),
            p2_runner.active_model,
        )
        try:
            p2_ctx = phase2_context_builder(p2_batch) if phase2_context_builder is not None else resolved_context
            parsed = _run_phase2_batch(p2_runner, p2_batch, market_context=p2_ctx)
        except Exception as exc:
            logger.error("Phase 2 failed for batch %d/%d: %s", p2_idx, len(p2_batches), exc)
            if errors_out is not None:
                errors_out.append(f"Gemini Fáze 2 selhala (dávka {p2_idx}/{len(p2_batches)}): {str(exc)[:220]}")
            failed_finalist_ids.update(item.id for item in p2_batch)
            continue

        for item in p2_batch:
            if item.id in skip_p1:
                evaluated_ids.append(item.id)

        for pc_deal in parsed.pc_deals:
            orig = listings_by_id.get(pc_deal.id)
            if not orig:
                logger.warning("Phase 2 returned unknown PC listing ID '%s', skipping.", pc_deal.id)
                continue
            # Deterministically enforce internal arithmetic invariants (sums & midpoints match rows;
            # never drops AI-selected deals, only guarantees zero math drift!)
            for part in pc_deal.component_breakdown:
                if part.estimated_min_czk > part.estimated_max_czk:
                    part.estimated_min_czk, part.estimated_max_czk = part.estimated_max_czk, part.estimated_min_czk
                part.estimated_resale_czk = round((part.estimated_min_czk + part.estimated_max_czk) / 2)

            if pc_deal.component_breakdown:
                pc_deal.total_min_czk = sum(p.estimated_min_czk for p in pc_deal.component_breakdown)
                pc_deal.total_max_czk = sum(p.estimated_max_czk for p in pc_deal.component_breakdown)
            elif pc_deal.total_min_czk > pc_deal.total_max_czk:
                pc_deal.total_min_czk, pc_deal.total_max_czk = pc_deal.total_max_czk, pc_deal.total_min_czk
            pc_deal.total_estimated_value_czk = round((pc_deal.total_min_czk + pc_deal.total_max_czk) / 2)

            effective_price = orig.price_czk if orig.price_czk is not None else parse_price_czk(pc_deal.listed_price)
            if effective_price is not None and effective_price > 0 and not orig.is_auction_only:
                pc_deal.profit_min_czk = pc_deal.total_min_czk - effective_price
                pc_deal.profit_max_czk = pc_deal.total_max_czk - effective_price
                pc_deal.estimated_profit_or_savings_czk = pc_deal.total_estimated_value_czk - effective_price
            else:
                if pc_deal.profit_min_czk > pc_deal.profit_max_czk:
                    pc_deal.profit_min_czk, pc_deal.profit_max_czk = pc_deal.profit_max_czk, pc_deal.profit_min_czk
                pc_deal.estimated_profit_or_savings_czk = round((pc_deal.profit_min_czk + pc_deal.profit_max_czk) / 2)

            pc_deal.url = orig.url
            pc_deal.source = orig.source
            pc_deal.previous_price_czk = orig.previous_price_czk
            pc_deal.current_price_czk = effective_price
            pc_deal.deal_status = "price_drop" if orig.previous_price_czk is not None else orig.reeval_reason
            pc_deal.is_auction = orig.is_auction_only
            pc_deal.auction_end_iso = orig.ending_time if orig.is_auction_only else ""
            pc_deal.auction_bids = orig.bids_count if orig.is_auction_only else 0
            pc_deal.date_posted = orig.date_posted or ""
            if not orig.is_auction_only:
                pc_deal.max_bid_czk = None
            if not pc_deal.location:
                pc_deal.location = orig.location or "Neuvedena"
            travel = estimate_travel_from_prague(pc_deal.location)
            if travel is not None:
                pc_deal.travel_km = travel.distance_km
                pc_deal.travel_time = travel.drive_time
                pc_deal.travel_fuel_czk = travel.fuel_roundtrip_czk
            pc_deal.liquidity = pc_deal.liquidity if pc_deal.liquidity in ("high", "medium", "low") else "medium"
            if pc_deal.is_whole_unit_only or _is_whole_unit_only_pc(orig.title, orig.description):
                pc_deal.is_whole_unit_only = True
                pc_deal.liquidity = "low"
            pc_deal.verification_risk = (
                pc_deal.verification_risk if pc_deal.verification_risk in ("low", "medium", "high") else "low"
            )

            # Deterministic post-math profitability & auction max_bid guard:
            # Prevents AI arithmetic drift from letting unprofitable PCs or over-bid auctions slip through.
            if orig.is_auction_only:
                conservative_val = round(pc_deal.total_min_czk * 0.65 + pc_deal.total_estimated_value_czk * 0.35)
                margin_buf = 3500 if pc_deal.is_whole_unit_only else 3000
                cap_bid = int(round((conservative_val - margin_buf) / 50.0) * 50)
                if pc_deal.verification_risk == "high":
                    cap_bid = min(cap_bid, int(round((pc_deal.total_min_czk - 2000) / 50.0) * 50))
                ai_bid = int(pc_deal.max_bid_czk or cap_bid)
                pc_deal.max_bid_czk = min(ai_bid, cap_bid)
                if pc_deal.max_bid_czk <= 0 or (effective_price is not None and effective_price >= pc_deal.max_bid_czk):
                    logger.info(
                        "Dropping PC auction %s after deterministic max_bid cap (curr=%s >= max_bid=%s).",
                        pc_deal.id,
                        effective_price,
                        pc_deal.max_bid_czk,
                    )
                    continue
            elif effective_price is not None and effective_price > 0:
                if pc_deal.is_whole_unit_only and pc_deal.estimated_profit_or_savings_czk < 3500:
                    logger.info(
                        "Dropping whole-unit Mini PC %s below 3500 Kč threshold (mid=%+d Kč).",
                        pc_deal.id,
                        pc_deal.estimated_profit_or_savings_czk,
                    )
                    continue
                if pc_deal.verification_risk == "high":
                    if pc_deal.estimated_profit_or_savings_czk < 1000 or pc_deal.profit_max_czk < 6000:
                        logger.info(
                            "Dropping high-risk PC %s with weak upside (mid=%+d, max=%+d Kč).",
                            pc_deal.id,
                            pc_deal.estimated_profit_or_savings_czk,
                            pc_deal.profit_max_czk,
                        )
                        continue
                elif pc_deal.estimated_profit_or_savings_czk < 2500:
                    logger.info(
                        "Dropping PC %s below 2500 Kč deterministic profit floor (mid=%+d Kč).",
                        pc_deal.id,
                        pc_deal.estimated_profit_or_savings_czk,
                    )
                    continue

            combined.pc_deals.append(pc_deal)

        for comp_deal in parsed.component_deals:
            orig = listings_by_id.get(comp_deal.id)
            if not orig:
                logger.warning("Phase 2 returned unknown component listing ID '%s', skipping.", comp_deal.id)
                continue
            # Deterministically enforce min/max ordering & discount arithmetic consistency
            if comp_deal.estimated_market_min_czk > comp_deal.estimated_market_max_czk:
                comp_deal.estimated_market_min_czk, comp_deal.estimated_market_max_czk = (
                    comp_deal.estimated_market_max_czk,
                    comp_deal.estimated_market_min_czk,
                )
            comp_deal.estimated_market_price_czk = round(
                (comp_deal.estimated_market_min_czk + comp_deal.estimated_market_max_czk) / 2
            )

            effective_price = orig.price_czk if orig.price_czk is not None else parse_price_czk(comp_deal.listed_price)
            if (
                effective_price is not None
                and effective_price > 0
                and not orig.is_auction_only
                and comp_deal.estimated_market_min_czk > 0
            ):
                comp_deal.estimated_discount_min_czk = comp_deal.estimated_market_min_czk - effective_price
                comp_deal.estimated_discount_max_czk = comp_deal.estimated_market_max_czk - effective_price
                comp_deal.estimated_discount_czk = comp_deal.estimated_market_price_czk - effective_price
                comp_deal.estimated_discount_min_pct = round(
                    (comp_deal.estimated_discount_min_czk / comp_deal.estimated_market_min_czk) * 100
                )
                comp_deal.estimated_discount_max_pct = round(
                    (comp_deal.estimated_discount_max_czk / comp_deal.estimated_market_max_czk) * 100
                )
                comp_deal.estimated_discount_pct = round(
                    (comp_deal.estimated_discount_czk / comp_deal.estimated_market_price_czk) * 100
                )
            else:
                if comp_deal.estimated_discount_min_czk > comp_deal.estimated_discount_max_czk:
                    comp_deal.estimated_discount_min_czk, comp_deal.estimated_discount_max_czk = (
                        comp_deal.estimated_discount_max_czk,
                        comp_deal.estimated_discount_min_czk,
                    )
                if comp_deal.estimated_discount_min_pct > comp_deal.estimated_discount_max_pct:
                    comp_deal.estimated_discount_min_pct, comp_deal.estimated_discount_max_pct = (
                        comp_deal.estimated_discount_max_pct,
                        comp_deal.estimated_discount_min_pct,
                    )
                comp_deal.estimated_discount_czk = round(
                    (comp_deal.estimated_discount_min_czk + comp_deal.estimated_discount_max_czk) / 2
                )
                comp_deal.estimated_discount_pct = round(
                    (comp_deal.estimated_discount_min_pct + comp_deal.estimated_discount_max_pct) / 2
                )

            comp_deal.url = orig.url
            comp_deal.source = orig.source
            comp_deal.previous_price_czk = orig.previous_price_czk
            comp_deal.current_price_czk = effective_price
            comp_deal.deal_status = "price_drop" if orig.previous_price_czk is not None else orig.reeval_reason
            comp_deal.is_auction = orig.is_auction_only
            comp_deal.auction_end_iso = orig.ending_time if orig.is_auction_only else ""
            comp_deal.auction_bids = orig.bids_count if orig.is_auction_only else 0
            comp_deal.date_posted = orig.date_posted or ""
            if not orig.is_auction_only:
                comp_deal.max_bid_czk = None
            if not comp_deal.location:
                comp_deal.location = orig.location or "Neuvedena"
            if not comp_deal.component_type and orig.component_type:
                comp_deal.component_type = COMPONENT_LABELS_CZ.get(orig.component_type, orig.component_type)
            travel = estimate_travel_from_prague(comp_deal.location)
            if travel is not None:
                comp_deal.travel_km = travel.distance_km
                comp_deal.travel_time = travel.drive_time
                comp_deal.travel_fuel_czk = travel.fuel_roundtrip_czk
            comp_deal.liquidity = comp_deal.liquidity if comp_deal.liquidity in ("high", "medium", "low") else "medium"
            comp_deal.verification_risk = (
                comp_deal.verification_risk if comp_deal.verification_risk in ("low", "medium", "high") else "low"
            )

            # Deterministic post-math profitability & auction max_bid guard for components
            if orig.is_auction_only:
                conservative_val = round(
                    comp_deal.estimated_market_min_czk * 0.65 + comp_deal.estimated_market_price_czk * 0.35
                )
                cap_bid = min(
                    int(round((conservative_val * 0.88) / 50.0) * 50),
                    conservative_val - 500,
                )
                ai_bid = int(comp_deal.max_bid_czk or cap_bid)
                comp_deal.max_bid_czk = min(ai_bid, cap_bid)
                if comp_deal.max_bid_czk <= 0 or (effective_price is not None and effective_price >= comp_deal.max_bid_czk):
                    logger.info(
                        "Dropping component auction %s after deterministic max_bid cap (curr=%s >= max_bid=%s).",
                        comp_deal.id,
                        effective_price,
                        comp_deal.max_bid_czk,
                    )
                    continue
            elif effective_price is not None and effective_price > 0:
                if comp_deal.estimated_discount_czk < 500 or comp_deal.estimated_discount_pct < 8:
                    logger.info(
                        "Dropping component %s below deterministic floor (disc=%+d Kč / %d%%).",
                        comp_deal.id,
                        comp_deal.estimated_discount_czk,
                        comp_deal.estimated_discount_pct,
                    )
                    continue

            combined.component_deals.append(comp_deal)

        combined.discovered_prices.extend(parsed.discovered_prices)

        if p2_idx < len(p2_batches):
            time.sleep(1.5)

    unprocessed_ids = failed_finalist_ids | truncated_finalist_ids
    final_evaluated_ids = [item_id for item_id in evaluated_ids if item_id not in unprocessed_ids]
    return combined, final_evaluated_ids


CURATOR_SYSTEM_PROMPT = """Jsi přísný investiční kurátor PC hardwaru sídlící v PRAZE.
Dostáváš kompletní přehled všech aktuálně aktivních výhodných nabídek (PC sestavy + dílčí komponenty), které už prošly předchozím oceněním.
Tvým úkolem je udělat **finální velký nadhled** — porovnat všechny nabídky MEZI SEBOU a vybrat POUZE naprostou špičku, kterou se REÁLNĚ vyplatí koupit.

PŘÍSNÁ KRITÉRIA PRO VÝBĚR (NEHODNOŤ VŠECHNO JAKO BANGER!):
1. **Cesta a logistika z PRAHY (řiď se PŘESNÝMI vypočítanými poli `travel_km`, `travel_time`, `travel_fuel_czk` — NIKDY nehádej geografii!):**
   - Dojezd ≤ 60 km (`travel_fuel_czk` ~0–400 Kč) = ideální osobní odběr.
   - Střední dojezd ~80–170 km (`travel_time` ~1–2 h, `travel_fuel_czk` ~600–1 200 Kč) = **plně rozumné pro PC sestavu se silným ověřeným ziskem (+6 000 Kč+)** — neházej 1,5h cestu do jednoho pytle s Ostravou!
   - Dálka 200+ km (`travel_time` 2,5–4 h, `travel_fuel_czk` ~1 500–2 800 Kč) u celého PC vyžaduje mimořádný zisk (+10 000 Kč+), jinak je cesta zbytečně drahá/dlouhá.
   - U menší komponenty přes **Aukro** (s Ochranou kupujících) nebo u zaslání menšího dílu v záruce (Zásilkovna/Balíkovna ~100 Kč) vzdálenost tolik nevadí.
   - **DŮLEŽITÉ:** Náklad na palivo NEODEČÍTEJ od hodnoty hardwaru — zmiň ho jen jako orientační logistiku cesty!
2. **Důkazní jistota vs. loterie (`verification_risk` — TVRDÉ SYSTÉMOVÉ PRAVIDLO):**
   - **NIKDY nedávej `⭐ TOP VÝBĚR` nabídce s `verification_risk == "high"`** (nebo kde zisk stojí na neověřeném kritickém předpokladu a ve verdiktu/rozsahu je nutné ověřit základní typ dílů či zda je monitor v ceně), pokud existuje prokázaný deal s jasnou specifikací a doklady!
   - Takovou nejasnou nabídku můžeš v souhrnu zmínit jako „potenciál k ručnímu doptání“, ale `TOP VÝBĚR` patří ověřeným a jasným dealům.
3. **Likvidita a cenově ukotvené STR %:**
   - Úzký cenový rozsah + doložená česká faktura (Alza/Smarty/Datart) + vysoká/střední likvidita >> pomalý ležák (`low`).
   - **POZOR NA `PŘESTŘELENÉ NABÍDKY`:** Pokud je ve statistikách u komponenty poznámka `PŘESTŘELENÉ NABÍDKY (STR 0 % nad trhem)`, **NEPROHLAŠUJ** tu komponentu za neprodejný ležák — znamená to jen, že ji ostatní prodávající zkoušeli udat předraženě!
   - U inzerátů starších > 25–30 dní (`date_posted`) vždy zmiň riziko neaktuálnosti.
   - U Aukro aukcí zmiň doporučený max. příhoz a časovou urgenci.
4. **Pracnost rozprodeje vs. zisk:**
   - Upřednostni 1 rychle prodejný likvidní kus nebo sestavu, kde jádro (2–3 hlavní díly) pokryje většinu ceny; penalizuj rozprodej mnoha levných použitých periferií s malým čistým ziskem.
   - **Mini PC / NUC / nerozebíratelné celky (`is_whole_unit_only=true`)** jsou na bazaru hůře prodejné a nelze je rozprodat po dílech — dávej jim `⭐ TOP VÝBĚR` jen při mimořádně vysokém ověřeném zisku vcelku.

DOPLNĚNÍ METADAT U STARŠÍCH KARET (`liquidity_backfill`):
- Pokud má nabídka ve vstupu `"needs_metadata_backfill": true`, urči pro ni na základě statistik a jejího textu `liquidity` (`"high"`, `"medium"`, `"low"`), krátkou `liquidity_note` a `verification_risk` (`"low"`, `"medium"`, `"high"`) a vrať ji v `liquidity_backfill`.

TVRDÉ LIMITY VÝBĚRU:
- `pc_top_picks`: vyber **0 až MAXIMÁLNĚ 2** opravdu nejlepší ověřené PC sestavy / polosestavy.
- `component_top_picks`: vyber **0 až MAXIMÁLNĚ 3** opravdu nejlepší ověřené dílčí komponenty.
- Do `pc_summary` a `component_summary` napiš vždy **2–4 úderné, konkrétní české věty**: co přesně koupit jako první, PROČ (zisk, reálný dojezd z Prahy z `travel_km`/`travel_time`, jistota & likvidita), co stojí jen za ruční doptání a co přeskočit.

Vrať POUZE validní JSON podle schématu `CuratorSummary`.
"""


class TopPick(BaseModel):
    id: str = Field(description="Přesné ID vybrané nabídky ze vstupu (např. bazos:123456).")
    reason: str = Field(description="1 krátká úderná věta: proč právě tento kus koupit (zisk, reálná vzdálenost z Prahy, likvidita, jistota).")


class DealLiquidityTag(BaseModel):
    id: str = Field(description="Přesné ID nabídky ze vstupu, která měla needs_metadata_backfill=true.")
    liquidity: Literal["high", "medium", "low"] = Field(
        description="Likvidita prodeje v ČR: 'high' (rychle ≤1 týden), 'medium' (1–3 týdny), 'low' (pomalý ležák 3+ týdnů)."
    )
    liquidity_note: str = Field(
        default="",
        description="Krátká 1-větá poznámka k likviditě (opřená o cenově ukotvené STR % / typ dílu / záruku / počet kusů).",
    )
    verification_risk: Literal["low", "medium", "high"] = Field(
        default="low",
        description="Riziko neověřených kritických parametrů ('low' = jasné specifikace, 'medium' = drobné detaily, 'high' = zásadní neznámá měnící zisk).",
    )


class CuratorSummary(BaseModel):
    pc_summary: str = Field(
        default="",
        description="2–4 věty velkého nadhledu pro sekci PC sestav (co opravdu koupit z Prahy vs. co přeskočit).",
    )
    pc_top_picks: list[TopPick] = Field(
        default_factory=list,
        description="0 až maximálně 2 opravdu nejlepší PC sestavy / polosestavy.",
    )
    component_summary: str = Field(
        default="",
        description="2–4 věty velkého nadhledu pro sekci dílčích komponent (co opravdu koupit vs. co přeskočit).",
    )
    component_top_picks: list[TopPick] = Field(
        default_factory=list,
        description="0 až maximálně 3 opravdu nejlepší dílčí komponenty.",
    )
    liquidity_backfill: list[DealLiquidityTag] = Field(
        default_factory=list,
        description="Doplnění likvidity pouze pro nabídky označené needs_metadata_backfill=true.",
    )


def curate_top_deals(
    pc_deals: list[dict],
    component_deals: list[dict],
    liquidity_context: str = "",
    api_key: str | None = None,
    models: list[str] | None = None,
) -> CuratorSummary | None:
    """
    Final high-level editorial pass on `gemini-4-neon` (NO Google Search — 1 cheap call)
    comparing ALL active deals side-by-side from Prague (travel cost, resale effort,
    risk/warranty, hard Aukro STR % + 3-portal liquidity) and selecting strictly <=2 PC
    and <=3 component TOP PICKS. Also backfills `liquidity` on legacy cards missing it.
    """
    if not pc_deals and not component_deals:
        return CuratorSummary()

    resolved_api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not resolved_api_key:
        logger.warning("Skipping final curator pass: missing GEMINI_API_KEY.")
        return None

    compact_pcs = [
        {
            "id": d.get("id"),
            "source": d.get("source"),
            "title": d.get("title"),
            "listed_price": d.get("listed_price"),
            "location": d.get("location"),
            "travel_km": d.get("travel_km"),
            "travel_time": d.get("travel_time") or "",
            "travel_fuel_czk": d.get("travel_fuel_czk"),
            "date_posted": d.get("date_posted") or "",
            "is_without_gpu": bool(d.get("is_without_gpu")),
            "is_whole_unit_only": bool(d.get("is_whole_unit_only")),
            "is_auction": bool(d.get("is_auction")),
            "max_bid_czk": d.get("max_bid_czk"),
            "total_min_czk": d.get("total_min_czk", d.get("total_estimated_value_czk")),
            "total_max_czk": d.get("total_max_czk", d.get("total_estimated_value_czk")),
            "profit_min_czk": d.get("profit_min_czk", d.get("estimated_profit_or_savings_czk")),
            "profit_max_czk": d.get("profit_max_czk", d.get("estimated_profit_or_savings_czk")),
            "parts_count": len(d.get("component_breakdown") or []),
            "liquidity": d.get("liquidity") or "",
            "liquidity_note": d.get("liquidity_note") or "",
            "verification_risk": d.get("verification_risk") or "",
            "needs_metadata_backfill": (not bool(d.get("liquidity"))) or (not bool(d.get("verification_risk"))),
            "range_summary": d.get("range_summary") or "",
            "verdict": d.get("verdict") or "",
        }
        for d in pc_deals
    ]
    compact_comps = [
        {
            "id": d.get("id"),
            "source": d.get("source"),
            "component_type": d.get("component_type"),
            "title": d.get("title"),
            "listed_price": d.get("listed_price"),
            "location": d.get("location"),
            "travel_km": d.get("travel_km"),
            "travel_time": d.get("travel_time") or "",
            "travel_fuel_czk": d.get("travel_fuel_czk"),
            "date_posted": d.get("date_posted") or "",
            "is_auction": bool(d.get("is_auction")),
            "max_bid_czk": d.get("max_bid_czk"),
            "market_min_czk": d.get("estimated_market_min_czk", d.get("estimated_market_price_czk")),
            "market_max_czk": d.get("estimated_market_max_czk", d.get("estimated_market_price_czk")),
            "discount_min_czk": d.get("estimated_discount_min_czk", d.get("estimated_discount_czk")),
            "discount_max_czk": d.get("estimated_discount_max_czk", d.get("estimated_discount_czk")),
            "discount_pct": d.get("estimated_discount_pct"),
            "liquidity": d.get("liquidity") or "",
            "liquidity_note": d.get("liquidity_note") or "",
            "verification_risk": d.get("verification_risk") or "",
            "needs_metadata_backfill": (not bool(d.get("liquidity"))) or (not bool(d.get("verification_risk"))),
            "price_basis": d.get("price_basis") or "",
            "verdict": d.get("verdict") or "",
        }
        for d in component_deals
    ]

    liq_block = f"{liquidity_context}\n\n" if liquidity_context else ""
    prompt = (
        f"{liq_block}"
        "Porovnej všechny aktuálně aktivní nabídky níže z pohledu kupujícího z PRAHY "
        "(použij přesná pole `travel_km`, `travel_time`, `travel_fuel_czk`, cenově ukotvené statistiky likvidity, "
        "`verification_risk` a `date_posted`) a vyber jen naprostou ověřenou špičku (max. 0–2 PC a max. 0–3 komponenty). "
        "Pro nabídky s `needs_metadata_backfill: true` doplň `liquidity`, `liquidity_note` a `verification_risk` do `liquidity_backfill`:\n\n"
        + json.dumps({"pc_deals": compact_pcs, "component_deals": compact_comps}, ensure_ascii=False, indent=2)
    )

    chain = models or _parse_model_list("GEMINI_PHASE2_MODELS", DEFAULT_PHASE2_MODELS)
    client = genai.Client(api_key=resolved_api_key)
    runner = _ModelChainRunner(client=client, models=chain)

    logger.info(
        "Final AI curator pass (%d PC, %d components) on %s (no search)...",
        len(compact_pcs),
        len(compact_comps),
        runner.active_model,
    )
    try:
        resp = runner.generate(
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=CURATOR_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=CuratorSummary,
                temperature=0.0,
            ),
        )
        parsed = CuratorSummary.model_validate_json(_extract_json_object(resp.text))
    except Exception as exc:
        logger.warning("Final AI curator pass failed (%s); keeping previous/empty summary.", exc)
        return None

    # Enforce strict caps & valid active IDs
    valid_pc_ids = {str(d.get("id")) for d in pc_deals if d.get("id")}
    valid_comp_ids = {str(d.get("id")) for d in component_deals if d.get("id")}

    seen_pc: set[str] = set()
    clean_pc_picks: list[TopPick] = []
    for p in parsed.pc_top_picks:
        if p.id in valid_pc_ids and p.id not in seen_pc:
            seen_pc.add(p.id)
            clean_pc_picks.append(p)
        if len(clean_pc_picks) >= 2:
            break

    seen_comp: set[str] = set()
    clean_comp_picks: list[TopPick] = []
    for p in parsed.component_top_picks:
        if p.id in valid_comp_ids and p.id not in seen_comp:
            seen_comp.add(p.id)
            clean_comp_picks.append(p)
        if len(clean_comp_picks) >= 3:
            break

    parsed.pc_top_picks = clean_pc_picks
    parsed.component_top_picks = clean_comp_picks
    logger.info(
        "Final AI curator selected %d PC TOP PICK(s) and %d component TOP PICK(s).",
        len(clean_pc_picks),
        len(clean_comp_picks),
    )
    return parsed
