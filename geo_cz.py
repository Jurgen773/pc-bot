"""
Deterministic Czech travel distance, drive time, and round-trip fuel estimator from Prague.

Uses Czech 5-digit postal codes (PSČ) first (present on nearly every Bazoš listing),
then falls back to Czech city/district/region matching (Sbazar & Aukro).
Fuel cost is calculated purely for informational display next to the seller's location
and for the AI Curator's logistics comparison — NEVER subtracted from hardware prices.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

DEFAULT_FUEL_CZK_PER_KM = 3.5  # ~7 l/100 km * ~36 Kč/l + modest wear buffer -> 3.5 Kč/km one-way (7 Kč/km round-trip)

_PSC_RE = re.compile(r"\b([1-7]\d{2})\s?(\d{2})\b")


@dataclass(frozen=True)
class TravelEstimate:
    distance_km: int  # approximate one-way road km from Prague
    drive_time: str  # e.g. "0 min", "~1 h 45 min"
    fuel_roundtrip_czk: int  # approximate round-trip fuel cost in CZK (rounded to 50 Kč)
    label: str  # compact human-readable label for UI / Curator


def _fold(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _round50(amount: float) -> int:
    if amount <= 0:
        return 0
    return int(round(amount / 50.0) * 50)


def _format_drive_time(km: int) -> str:
    if km <= 15:
        return "v Praze"
    # Average Czech highway/regional road speed ~75–85 km/h depending on distance
    avg_speed = 65.0 if km < 50 else (80.0 if km < 140 else 88.0)
    total_mins = int(round((km / avg_speed) * 60.0 / 5.0) * 5)
    hours, mins = divmod(total_mins, 60)
    if hours == 0:
        return f"~{mins} min"
    if mins == 0:
        return f"~{hours} h"
    return f"~{hours} h {mins} min"


def _build_estimate(km: int) -> TravelEstimate:
    km_clean = max(0, int(km))
    drive = _format_drive_time(km_clean)
    fuel = 0 if km_clean <= 15 else _round50(km_clean * 2 * DEFAULT_FUEL_CZK_PER_KM)
    if km_clean <= 15:
        label = "Praha (0 km)"
    else:
        fuel_str = f"{fuel:,}".replace(",", " ")
        label = f"~{km_clean} km od Prahy ({drive}, palivo ~{fuel_str} Kč)"
    return TravelEstimate(
        distance_km=km_clean,
        drive_time=drive,
        fuel_roundtrip_czk=fuel,
        label=label,
    )


# 2-digit Czech PSČ prefix -> approximate one-way road distance from Prague (km)
_PSC2_KM: dict[str, int] = {
    # 10–19: Praha
    "10": 0, "11": 0, "12": 0, "13": 0, "14": 0, "15": 0, "16": 0, "17": 0, "18": 0, "19": 0,
    # 25–29: Středočeský kraj
    "25": 30,   # Praha-východ / Praha-západ / Kostelec / Říčany / Brandýs
    "26": 50,   # Beroun / Příbram / Hořovice / Rakovník
    "27": 40,   # Kladno / Slaný / Mělník / Kralupy
    "28": 60,   # Kolín / Nymburk / Kutná Hora / Poděbrady
    "29": 65,   # Mladá Boleslav / Mnichovo Hradiště
    # 30–39: Plzeňský, Karlovarský, Jihočeský kraj
    "30": 95,   # Plzeň-město
    "31": 95,   # Plzeň-město
    "32": 95,   # Plzeň-město
    "33": 105,  # Plzeň-jih/sever / Rokycany / Klatovy
    "34": 145,  # Domažlice / Tachov / Sušice
    "35": 165,  # Cheb / Sokolov
    "36": 130,  # Karlovy Vary
    "37": 150,  # České Budějovice / Jindřichův Hradec / Český Krumlov
    "38": 125,  # Strakonice / Písek / Prachatice
    "39": 100,  # Tábor / Pelhřimov
    # 40–47: Ústecký a Liberecký kraj
    "40": 95,   # Ústí nad Labem / Děčín
    "41": 80,   # Teplice / Litoměřice / Lovosice
    "43": 95,   # Chomutov / Most / Louny
    "44": 70,   # Louny / Žatec
    "46": 110,  # Liberec / Jablonec nad Nisou
    "47": 95,   # Česká Lípa
    # 50–59: Královéhradecký, Pardubický, Vysočina
    "50": 115,  # Hradec Králové / Jičín
    "51": 135,  # Semily / Rychnov nad Kněžnou / Vrchlabí
    "53": 115,  # Pardubice / Chrudim
    "54": 150,  # Trutnov / Náchod
    "56": 165,  # Ústí nad Orlicí / Letohrad / Svitavy
    "58": 130,  # Jihlava / Havlíčkův Brod
    "59": 155,  # Žďár nad Sázavou
    # 60–69: Jihomoravský kraj
    "60": 205,  # Brno
    "61": 205,  # Brno
    "62": 205,  # Brno
    "63": 205,  # Brno
    "64": 205,  # Brno
    "65": 205,  # Brno
    "66": 205,  # Brno-venkov / Tišnov / Znojmo
    "67": 185,  # Třebíč / Znojmo
    "68": 240,  # Vyškov / Uherské Hradiště
    "69": 265,  # Břeclav / Hodonín
    # 70–79: Moravskoslezský, Olomoucký, Zlínský kraj
    "70": 375,  # Ostrava
    "71": 375,  # Ostrava
    "72": 375,  # Ostrava
    "73": 395,  # Karviná / Havířov / Frýdek-Místek / Český Těšín
    "74": 345,  # Opava / Nový Jičín / Frenštát pod Radhoštěm
    "75": 310,  # Přerov / Vsetín / Valašské Meziříčí
    "76": 300,  # Zlín / Kroměříž
    "77": 280,  # Olomouc
    "78": 250,  # Šumperk / Prostějov / Jeseník
    "79": 295,  # Bruntál / Krnov / Prostějov
}

# Fallback normalized city / district / region keywords — covers ALL 76 Czech districts (okresy) + 14 regions
_PLACE_KM: list[tuple[str, int]] = [
    ("praha-vychod", 25),
    ("praha-zapad", 25),
    ("praha", 0),
    ("ricany", 25),
    ("brandys nad labem", 25),
    ("kladno", 30),
    ("kralupy nad vltavou", 30),
    ("beroun", 35),
    ("kostelec nad cernymi lesy", 35),
    ("melnik", 35),
    ("slany", 40),
    ("benesov", 45),
    ("horovice", 55),
    ("nymburk", 55),
    ("podebrady", 55),
    ("mlada boleslav", 60),
    ("kolin", 60),
    ("pribram", 60),
    ("rakovnik", 60),
    ("kutna hora", 75),
    ("litomerice", 70),
    ("louny", 70),
    ("rokycany", 75),
    ("zatec", 80),
    ("teplice", 85),
    ("tabor", 90),
    ("plzen-sever", 95),
    ("plzen-jih", 105),
    ("plzen", 95),
    ("usti nad labem", 95),
    ("ceska lipa", 95),
    ("most", 95),
    ("jicin", 95),
    ("chomutov", 100),
    ("pelhrimov", 105),
    ("liberec", 110),
    ("jablonec nad nisou", 110),
    ("jablonec", 110),
    ("semily", 110),
    ("pisek", 110),
    ("hradec kralove", 115),
    ("pardubice", 115),
    ("havlickuv brod", 115),
    ("decin", 120),
    ("strakonice", 120),
    ("chrudim", 125),
    ("karlovy vary", 130),
    ("klatovy", 130),
    ("jihlava", 130),
    ("tachov", 135),
    ("prachatice", 140),
    ("domazlice", 145),
    ("jindrichuv hradec", 145),
    ("rychnov nad kneznou", 145),
    ("vrchlabi", 145),
    ("ceske budejovice", 150),
    ("trutnov", 150),
    ("nachod", 155),
    ("sokolov", 155),
    ("zdar nad sazavou", 155),
    ("usti nad orlici", 165),
    ("cesky krumlov", 170),
    ("letohrad", 170),
    ("trebic", 170),
    ("cheb", 175),
    ("svitavy", 175),
    ("vyssi brod", 185),
    ("blansko", 205),
    ("brno-venkov", 205),
    ("brno", 205),
    ("znojmo", 205),
    ("sumperk", 230),
    ("vyskov", 240),
    ("jesenik", 250),
    ("prostejov", 260),
    ("breclav", 265),
    ("hodonin", 270),
    ("kromeriz", 275),
    ("olomouc", 280),
    ("uherske hradiste", 280),
    ("prerov", 295),
    ("zlin", 300),
    ("bruntal", 315),
    ("krnov", 315),
    ("valasske mezirici", 325),
    ("vsetin", 335),
    ("opava", 345),
    ("novy jicin", 345),
    ("frenstat", 355),
    ("ostrava", 375),
    ("frydek-mistek", 385),
    ("havirov", 390),
    ("karvina", 395),
    ("cesky tesin", 405),
    ("stredocesky", 45),
    ("plzensky", 105),
    ("ustecky", 95),
    ("liberecky", 110),
    ("kralovehradecky", 130),
    ("pardubicky", 140),
    ("karlovarsky", 145),
    ("jihocesky", 145),
    ("vysocina", 145),
    ("jihomoravsky", 215),
    ("olomoucky", 275),
    ("zlinsky", 300),
    ("moravskoslezsky", 370),
]


# Sorted longest-token-first at import time with word-boundary matching so
# specific towns/multi-word names ('novy jicin', 'kostelec nad cernymi lesy',
# 'cesky tesin') ALWAYS win over shorter substrings ('jicin', 'praha-vychod', 'karvina').
_PLACE_PATTERNS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(rf"(?<!\w){re.escape(token)}(?!\w)"), km)
    for token, km in sorted(_PLACE_KM, key=lambda pair: -len(pair[0]))
]


def estimate_travel_from_prague(location: str | None) -> TravelEstimate | None:
    """
    Deterministically estimate one-way road distance, drive time, and round-trip
    fuel cost from Prague using Czech PSČ or city/district/region name.
    Returns None if location is empty or unrecognizable (e.g. 'Neuvedena').
    """
    if not location or not location.strip():
        return None

    raw = location.strip()
    m = _PSC_RE.search(raw)
    if m:
        prefix2 = m.group(1)[:2]
        if prefix2 in _PSC2_KM:
            return _build_estimate(_PSC2_KM[prefix2])

    folded = _fold(raw)
    for pat, km in _PLACE_PATTERNS:
        if pat.search(folded):
            return _build_estimate(km)

    return None
