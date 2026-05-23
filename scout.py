"""Daily fixture scout — pulls today's games from ESPN's public API.

Zero API key required. ESPN's scoreboard endpoint is the same JSON their
own website consumes. For each major European league we fetch the day's
fixtures, look up team strength from the built-in ratings table (or fall
back to defaults for unknown clubs), and derive fair bookmaker prices via
the Poisson model. The output rewrites sample_matches.json.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from predictor import Match, TeamForm, model_probabilities

HERE = Path(__file__).parent
TARGET = HERE / "sample_matches.json"
TIMEOUT = 15
BOOK_MARGIN = 1.06  # 6% overround to look like real bookmaker prices

LEAGUES = {
    # Europe — top flights
    "eng.1": "Premier League",
    "eng.2": "Championship",
    "esp.1": "La Liga",
    "ger.1": "Bundesliga",
    "ita.1": "Serie A",
    "fra.1": "Ligue 1",
    "ned.1": "Eredivisie",
    "por.1": "Primeira Liga",
    "sco.1": "Scottish Premiership",
    "tur.1": "Super Lig",
    # UEFA competitions
    "uefa.champions": "Champions League",
    "uefa.europa": "Europa League",
    "uefa.europa.conf": "Conference League",
    # Americas (run through Northern Hemisphere summer — fill spring/summer gaps)
    "usa.1": "MLS",
    "mex.1": "Liga MX",
    "bra.1": "Brasileirao",
    "arg.1": "Primera Division",
    "conmebol.libertadores": "Copa Libertadores",
    # Asia / MENA
    "jpn.1": "J1 League",
    "ksa.1": "Saudi Pro League",
    "aus.1": "A-League",
}

# last5_points (0..15), goals_scored_avg, goals_conceded_avg, elo-like rating
TEAM_STATS: dict[str, tuple[int, float, float, int]] = {
    # Premier League
    "Manchester City": (13, 2.6, 0.9, 2050),
    "Arsenal": (12, 2.3, 0.8, 2010),
    "Liverpool": (12, 2.5, 1.0, 1995),
    "Chelsea": (10, 1.9, 1.1, 1950),
    "Tottenham Hotspur": (10, 2.1, 1.3, 1920),
    "Manchester United": (9, 1.8, 1.2, 1930),
    "Newcastle United": (10, 2.0, 1.2, 1920),
    "Aston Villa": (11, 2.1, 1.3, 1910),
    "Brighton & Hove Albion": (8, 1.7, 1.4, 1870),
    "Wolverhampton Wanderers": (7, 1.5, 1.5, 1820),
    "Crystal Palace": (7, 1.3, 1.4, 1810),
    "Brentford": (7, 1.6, 1.5, 1820),
    "Fulham": (7, 1.4, 1.5, 1810),
    "West Ham United": (8, 1.6, 1.5, 1830),
    "Everton": (6, 1.2, 1.5, 1790),
    "AFC Bournemouth": (6, 1.3, 1.6, 1780),
    "Bournemouth": (6, 1.3, 1.6, 1780),
    "Nottingham Forest": (5, 1.2, 1.7, 1770),
    "Burnley": (3, 0.9, 2.0, 1500),
    "Luton Town": (3, 0.9, 2.1, 1480),
    "Sheffield United": (1, 0.7, 2.4, 1410),
    "Sunderland": (5, 1.1, 1.7, 1650),
    "Leeds United": (6, 1.4, 1.5, 1760),
    # La Liga
    "Real Madrid": (12, 2.4, 0.9, 2030),
    "FC Barcelona": (11, 2.2, 1.0, 1990),
    "Barcelona": (11, 2.2, 1.0, 1990),
    "Atletico Madrid": (10, 1.9, 0.9, 1960),
    "Atlético Madrid": (10, 1.9, 0.9, 1960),
    "Atlético de Madrid": (10, 1.9, 0.9, 1960),
    "Club Atletico de Madrid": (10, 1.9, 0.9, 1960),
    "Girona FC": (11, 2.1, 1.2, 1900),
    "Athletic Club": (9, 1.8, 1.2, 1880),
    "Levante": (6, 1.3, 1.5, 1700),
    "Levante UD": (6, 1.3, 1.5, 1700),
    "Real Sociedad": (8, 1.7, 1.2, 1870),
    "Valencia": (7, 1.4, 1.4, 1780),
    "Real Betis": (7, 1.5, 1.4, 1820),
    "Sevilla FC": (7, 1.5, 1.4, 1830),
    "Villarreal": (7, 1.7, 1.5, 1830),
    "UD Almeria": (2, 0.8, 2.0, 1450),
    "Granada CF": (3, 1.0, 2.0, 1470),
    "Cadiz CF": (4, 0.9, 1.7, 1550),
    "Rayo Vallecano": (6, 1.3, 1.5, 1720),
    "Celta Vigo": (6, 1.4, 1.5, 1740),
    "Getafe": (6, 1.2, 1.3, 1740),
    "Osasuna": (6, 1.3, 1.4, 1720),
    "Mallorca": (5, 1.2, 1.4, 1700),
    "Las Palmas": (6, 1.3, 1.5, 1710),
    "Deportivo Alaves": (5, 1.2, 1.5, 1690),
    # Bundesliga
    "Bayern Munich": (13, 3.0, 1.0, 2020),
    "FC Bayern Munich": (13, 3.0, 1.0, 2020),
    "Bayer Leverkusen": (14, 2.7, 0.9, 2010),
    "VfB Stuttgart": (11, 2.3, 1.2, 1920),
    "Borussia Dortmund": (10, 2.1, 1.2, 1960),
    "RB Leipzig": (11, 2.4, 1.2, 1970),
    "Eintracht Frankfurt": (8, 1.7, 1.4, 1840),
    "1899 Hoffenheim": (8, 1.8, 1.5, 1810),
    "FC Augsburg": (7, 1.4, 1.5, 1780),
    "1. FC Union Berlin": (5, 1.1, 1.6, 1770),
    "SV Darmstadt 98": (1, 0.7, 2.6, 1420),
    "SC Freiburg": (7, 1.6, 1.5, 1800),
    "Werder Bremen": (6, 1.4, 1.6, 1760),
    "VfL Wolfsburg": (6, 1.5, 1.6, 1780),
    "Borussia Monchengladbach": (5, 1.5, 1.8, 1750),
    "1. FSV Mainz 05": (4, 1.2, 1.7, 1680),
    "1. FC Koln": (3, 1.0, 1.9, 1620),
    "VfL Bochum 1848": (4, 1.1, 1.9, 1640),
    "FC Heidenheim 1846": (5, 1.2, 1.7, 1650),
    # Serie A
    "Inter Milan": (13, 2.3, 0.7, 1990),
    "Juventus": (11, 1.8, 0.9, 1960),
    "AC Milan": (11, 2.1, 1.1, 1950),
    "AS Roma": (9, 1.9, 1.2, 1900),
    "Napoli": (8, 2.0, 1.3, 1940),
    "Atalanta": (10, 2.2, 1.3, 1930),
    "Lazio": (9, 1.8, 1.2, 1910),
    "Fiorentina": (8, 1.8, 1.3, 1870),
    "Bologna": (11, 1.8, 1.1, 1900),
    "Torino": (6, 1.3, 1.2, 1790),
    "US Salernitana 1919": (2, 0.8, 2.2, 1430),
    "Frosinone Calcio": (4, 1.2, 1.9, 1500),
    "Empoli FC": (5, 1.0, 1.7, 1560),
    "Genoa CFC": (6, 1.3, 1.5, 1720),
    "Cagliari": (4, 1.1, 1.8, 1620),
    "Hellas Verona": (4, 1.0, 1.7, 1640),
    "Lecce": (5, 1.2, 1.7, 1660),
    "Udinese": (5, 1.2, 1.5, 1700),
    "Monza": (6, 1.3, 1.4, 1720),
    "Sassuolo": (4, 1.3, 1.8, 1660),
    # Ligue 1
    "Paris Saint-Germain": (12, 2.7, 0.9, 2000),
    "Monaco": (10, 2.0, 1.2, 1900),
    "AS Monaco": (10, 2.0, 1.2, 1900),
    "Olympique Marseille": (8, 1.7, 1.3, 1880),
    "Marseille": (8, 1.7, 1.3, 1880),
    "Olympique Lyonnais": (7, 1.6, 1.4, 1840),
    "Lyon": (7, 1.6, 1.4, 1840),
    "OGC Nice": (9, 1.4, 1.0, 1880),
    "Lille OSC": (9, 1.7, 1.1, 1870),
    "RC Lens": (8, 1.6, 1.2, 1860),
    "Stade Rennais FC": (8, 1.8, 1.3, 1840),
    "Stade de Reims": (7, 1.5, 1.4, 1790),
    "Racing Club de Strasbourg Alsace": (6, 1.3, 1.5, 1760),
    "Toulouse FC": (6, 1.4, 1.5, 1770),
    "FC Nantes": (5, 1.3, 1.6, 1750),
    "FC Metz": (3, 1.0, 1.9, 1530),
    "Clermont Foot 63": (3, 0.9, 2.1, 1440),
    "FC Lorient": (4, 1.1, 1.9, 1550),
    "Le Havre AC": (5, 1.2, 1.7, 1660),
    "Montpellier HSC": (5, 1.3, 1.6, 1700),
    "Stade Brestois 29": (7, 1.5, 1.3, 1790),
    # Primeira Liga / Europa regulars
    "FC Porto": (11, 2.1, 0.9, 1920),
    "Porto": (11, 2.1, 0.9, 1920),
    "SL Benfica": (11, 2.2, 0.9, 1930),
    "Benfica": (11, 2.2, 0.9, 1930),
    "Sporting CP": (12, 2.3, 0.9, 1940),
    "Braga": (9, 1.8, 1.2, 1810),
    "SC Braga": (9, 1.8, 1.2, 1810),
    # Eredivisie
    "AFC Ajax": (9, 2.0, 1.2, 1850),
    "Ajax": (9, 2.0, 1.2, 1850),
    "PSV Eindhoven": (12, 2.5, 1.0, 1890),
    "Feyenoord": (11, 2.2, 1.1, 1870),
    "AZ Alkmaar": (8, 1.8, 1.3, 1780),
    "FC Twente": (8, 1.7, 1.2, 1770),
    "FC Utrecht": (7, 1.5, 1.4, 1720),
    "SC Heerenveen": (6, 1.4, 1.5, 1690),
    "Sparta Rotterdam": (6, 1.3, 1.5, 1680),
    "Go Ahead Eagles": (5, 1.2, 1.5, 1660),
    "NEC Nijmegen": (6, 1.3, 1.5, 1680),
    "FC Groningen": (6, 1.4, 1.5, 1690),
    "PEC Zwolle": (5, 1.2, 1.6, 1650),
    # English Championship
    "Leicester City": (10, 2.0, 1.1, 1800),
    "Ipswich Town": (10, 1.9, 1.2, 1770),
    "Leeds": (10, 2.0, 1.2, 1780),
    "Southampton": (9, 1.9, 1.2, 1760),
    "Norwich City": (8, 1.7, 1.4, 1720),
    "West Bromwich Albion": (8, 1.5, 1.3, 1720),
    "Coventry City": (8, 1.6, 1.3, 1720),
    "Hull City": (8, 1.5, 1.4, 1710),
    "Middlesbrough": (7, 1.5, 1.4, 1710),
    "Preston North End": (7, 1.4, 1.4, 1700),
    "Cardiff City": (7, 1.4, 1.4, 1690),
    "Bristol City": (7, 1.4, 1.4, 1690),
    "Swansea City": (7, 1.4, 1.5, 1680),
    "Watford": (7, 1.4, 1.5, 1700),
    "Millwall": (7, 1.3, 1.4, 1680),
    "Blackburn Rovers": (7, 1.4, 1.5, 1680),
    "Sheffield Wednesday": (6, 1.3, 1.5, 1660),
    "Stoke City": (6, 1.3, 1.5, 1680),
    "Queens Park Rangers": (6, 1.3, 1.5, 1660),
    "Birmingham City": (6, 1.3, 1.5, 1660),
    "Huddersfield Town": (5, 1.2, 1.6, 1640),
    "Plymouth Argyle": (6, 1.3, 1.6, 1650),
    "Rotherham United": (4, 1.1, 1.8, 1570),
    # Scottish Premiership
    "Celtic": (13, 2.7, 0.8, 1900),
    "Rangers": (12, 2.4, 0.9, 1880),
    "Aberdeen": (8, 1.7, 1.4, 1710),
    "Heart of Midlothian": (9, 1.7, 1.3, 1720),
    "Hibernian": (7, 1.6, 1.5, 1690),
    "Kilmarnock": (7, 1.4, 1.5, 1680),
    "St. Mirren": (7, 1.4, 1.4, 1680),
    "Motherwell": (6, 1.3, 1.5, 1650),
    "Dundee": (6, 1.3, 1.6, 1640),
    "Ross County": (5, 1.2, 1.6, 1620),
    "St. Johnstone": (5, 1.2, 1.6, 1620),
    "Livingston": (4, 1.1, 1.7, 1590),
    # Primeira Liga additions
    "Vitoria SC": (7, 1.5, 1.4, 1730),
    "Rio Ave FC": (6, 1.3, 1.5, 1680),
    "Famalicao": (7, 1.4, 1.4, 1700),
    "Casa Pia": (6, 1.3, 1.5, 1680),
    "Boavista": (5, 1.2, 1.6, 1650),
    "Portimonense": (4, 1.1, 1.7, 1610),
    "Moreirense": (5, 1.2, 1.6, 1640),
    "Gil Vicente": (5, 1.2, 1.6, 1650),
    "Estoril Praia": (6, 1.3, 1.5, 1670),
    # Turkish Super Lig
    "Galatasaray": (13, 2.6, 0.9, 1890),
    "Fenerbahce": (13, 2.5, 0.9, 1880),
    "Besiktas": (9, 1.9, 1.2, 1810),
    "Trabzonspor": (8, 1.8, 1.3, 1780),
    "Istanbul Basaksehir": (8, 1.7, 1.3, 1760),
    "Adana Demirspor": (7, 1.6, 1.4, 1720),
    "Konyaspor": (6, 1.3, 1.5, 1680),
    "Kayserispor": (6, 1.3, 1.5, 1670),
    "Alanyaspor": (6, 1.4, 1.5, 1690),
    "Antalyaspor": (6, 1.3, 1.5, 1680),
    "Kasimpasa": (5, 1.2, 1.6, 1650),
    "Samsunspor": (5, 1.2, 1.6, 1640),
    # MLS
    "Inter Miami CF": (11, 2.3, 1.1, 1830),
    "Inter Miami": (11, 2.3, 1.1, 1830),
    "LAFC": (11, 2.1, 1.1, 1820),
    "Los Angeles FC": (11, 2.1, 1.1, 1820),
    "LA Galaxy": (9, 1.9, 1.3, 1780),
    "Seattle Sounders FC": (9, 1.8, 1.2, 1780),
    "Columbus Crew": (10, 2.0, 1.1, 1800),
    "Cincinnati": (10, 2.0, 1.2, 1790),
    "FC Cincinnati": (10, 2.0, 1.2, 1790),
    "New England Revolution": (7, 1.5, 1.4, 1710),
    "New York City FC": (8, 1.6, 1.3, 1750),
    "New York Red Bulls": (8, 1.6, 1.3, 1740),
    "Philadelphia Union": (8, 1.7, 1.3, 1760),
    "Atlanta United FC": (7, 1.6, 1.4, 1740),
    "Orlando City SC": (8, 1.7, 1.3, 1750),
    "Nashville SC": (7, 1.5, 1.4, 1720),
    "Minnesota United FC": (7, 1.5, 1.4, 1710),
    "FC Dallas": (7, 1.5, 1.4, 1710),
    "Austin FC": (6, 1.4, 1.4, 1700),
    "CF Montreal": (6, 1.3, 1.5, 1680),
    "Houston Dynamo FC": (7, 1.5, 1.4, 1710),
    "Portland Timbers": (7, 1.5, 1.4, 1710),
    "Vancouver Whitecaps FC": (7, 1.5, 1.4, 1710),
    "Colorado Rapids": (6, 1.3, 1.5, 1680),
    "Real Salt Lake": (8, 1.7, 1.4, 1740),
    "San Jose Earthquakes": (5, 1.3, 1.6, 1650),
    "Sporting Kansas City": (6, 1.4, 1.5, 1690),
    "St. Louis City SC": (7, 1.5, 1.4, 1720),
    "Chicago Fire FC": (6, 1.4, 1.5, 1690),
    "D.C. United": (6, 1.3, 1.5, 1680),
    "Toronto FC": (6, 1.3, 1.5, 1680),
    "Charlotte FC": (6, 1.4, 1.5, 1690),
    # Liga MX
    "Club America": (12, 2.3, 1.0, 1840),
    "Club Am\u00e9rica": (12, 2.3, 1.0, 1840),
    "Tigres UANL": (10, 1.9, 1.0, 1800),
    "C.F. Monterrey": (10, 2.0, 1.1, 1800),
    "Monterrey": (10, 2.0, 1.1, 1800),
    "Cruz Azul": (9, 1.8, 1.2, 1760),
    "C.D. Guadalajara": (8, 1.7, 1.3, 1750),
    "Guadalajara Chivas": (8, 1.7, 1.3, 1750),
    "Pumas UNAM": (8, 1.6, 1.3, 1730),
    "Club Leon": (7, 1.6, 1.4, 1710),
    "Club Le\u00f3n": (7, 1.6, 1.4, 1710),
    "Toluca": (8, 1.7, 1.3, 1730),
    "Deportivo Toluca": (8, 1.7, 1.3, 1730),
    "Santos Laguna": (6, 1.4, 1.5, 1690),
    "Atlas": (6, 1.4, 1.5, 1690),
    "Pachuca": (9, 1.8, 1.2, 1760),
    "Tijuana": (5, 1.3, 1.5, 1660),
    "Puebla": (5, 1.2, 1.5, 1650),
    "Necaxa": (5, 1.2, 1.5, 1650),
    "Queretaro FC": (4, 1.1, 1.7, 1600),
    "Mazatlan FC": (4, 1.1, 1.7, 1600),
    "Juarez": (5, 1.2, 1.6, 1650),
    "Atletico San Luis": (6, 1.3, 1.5, 1680),
    # Brasileirao
    "Flamengo": (12, 2.2, 0.9, 1870),
    "Palmeiras": (12, 2.1, 0.9, 1870),
    "Atletico Mineiro": (10, 1.9, 1.1, 1810),
    "Atl\u00e9tico Mineiro": (10, 1.9, 1.1, 1810),
    "Botafogo": (11, 2.0, 1.0, 1830),
    "Fluminense": (10, 1.8, 1.1, 1790),
    "Corinthians": (8, 1.6, 1.3, 1740),
    "Sao Paulo": (9, 1.7, 1.2, 1770),
    "S\u00e3o Paulo": (9, 1.7, 1.2, 1770),
    "Internacional": (9, 1.8, 1.2, 1780),
    "Gremio": (9, 1.8, 1.3, 1770),
    "Gr\u00eamio": (9, 1.8, 1.3, 1770),
    "Cruzeiro": (8, 1.6, 1.3, 1750),
    "Vasco da Gama": (7, 1.5, 1.4, 1720),
    "Bahia": (7, 1.5, 1.4, 1720),
    "Bragantino": (7, 1.6, 1.4, 1720),
    "Red Bull Bragantino": (7, 1.6, 1.4, 1720),
    "Athletico Paranaense": (7, 1.5, 1.4, 1720),
    "Fortaleza": (8, 1.6, 1.3, 1740),
    "Cuiaba": (5, 1.2, 1.5, 1650),
    "Cuiab\u00e1": (5, 1.2, 1.5, 1650),
    "Criciuma": (5, 1.2, 1.6, 1640),
    "Juventude": (5, 1.2, 1.6, 1640),
    "Atletico Goianiense": (4, 1.1, 1.7, 1610),
    "Vitoria": (5, 1.2, 1.6, 1650),
    # Argentine Primera
    "River Plate": (12, 2.1, 0.9, 1830),
    "Boca Juniors": (10, 1.9, 1.1, 1810),
    "Racing Club": (9, 1.8, 1.2, 1770),
    "Estudiantes": (9, 1.7, 1.2, 1750),
    "San Lorenzo": (8, 1.6, 1.3, 1720),
    "Independiente": (7, 1.5, 1.3, 1720),
    "Velez Sarsfield": (7, 1.5, 1.4, 1710),
    "V\u00e9lez S\u00e1rsfield": (7, 1.5, 1.4, 1710),
    "Talleres": (9, 1.8, 1.2, 1770),
    "Rosario Central": (8, 1.6, 1.3, 1730),
    "Newell's Old Boys": (7, 1.5, 1.4, 1710),
    "Argentinos Juniors": (8, 1.6, 1.3, 1730),
    "Huracan": (6, 1.4, 1.5, 1680),
    "Hurac\u00e1n": (6, 1.4, 1.5, 1680),
    "Defensa y Justicia": (7, 1.5, 1.4, 1710),
    "Godoy Cruz": (6, 1.4, 1.5, 1680),
    "Lanus": (7, 1.5, 1.4, 1710),
    "Banfield": (6, 1.3, 1.5, 1680),
    "Platense": (5, 1.2, 1.5, 1650),
    "Instituto": (5, 1.2, 1.5, 1650),
    # J-League
    "Vissel Kobe": (11, 2.1, 1.0, 1800),
    "Yokohama F. Marinos": (10, 2.0, 1.1, 1780),
    "Kawasaki Frontale": (9, 1.9, 1.2, 1760),
    "Urawa Red Diamonds": (9, 1.8, 1.2, 1750),
    "Kashima Antlers": (9, 1.8, 1.2, 1750),
    "FC Tokyo": (8, 1.7, 1.3, 1730),
    "Cerezo Osaka": (8, 1.6, 1.3, 1720),
    "Gamba Osaka": (8, 1.6, 1.3, 1720),
    "Nagoya Grampus": (8, 1.6, 1.3, 1720),
    "Sanfrecce Hiroshima": (9, 1.8, 1.2, 1750),
    "Albirex Niigata": (6, 1.4, 1.5, 1680),
    "Kyoto Sanga FC": (6, 1.4, 1.5, 1680),
    "Avispa Fukuoka": (6, 1.3, 1.5, 1670),
    "Shonan Bellmare": (6, 1.3, 1.5, 1670),
    "Consadole Sapporo": (6, 1.3, 1.5, 1670),
    "Jubilo Iwata": (5, 1.2, 1.6, 1640),
    "Machida Zelvia": (8, 1.6, 1.3, 1720),
    "Tokyo Verdy": (6, 1.3, 1.5, 1670),
    # Saudi Pro League
    "Al Hilal": (13, 2.7, 0.8, 1900),
    "Al Nassr": (12, 2.5, 1.0, 1870),
    "Al Ittihad": (10, 2.0, 1.1, 1800),
    "Al Ahli": (10, 2.0, 1.1, 1800),
    "Al Shabab": (8, 1.7, 1.3, 1740),
    "Al Ettifaq": (8, 1.7, 1.3, 1730),
    "Al Taawoun": (7, 1.5, 1.4, 1710),
    "Al Fateh": (6, 1.3, 1.5, 1680),
    "Al Raed": (6, 1.3, 1.5, 1670),
    "Abha": (5, 1.2, 1.6, 1640),
    # A-League
    "Melbourne City FC": (10, 1.9, 1.1, 1780),
    "Central Coast Mariners": (10, 2.0, 1.1, 1780),
    "Sydney FC": (9, 1.8, 1.2, 1760),
    "Melbourne Victory": (8, 1.7, 1.3, 1740),
    "Adelaide United": (8, 1.7, 1.3, 1740),
    "Western Sydney Wanderers": (7, 1.5, 1.4, 1710),
    "Brisbane Roar": (6, 1.4, 1.5, 1680),
    "Wellington Phoenix": (7, 1.5, 1.4, 1710),
    "Western United": (6, 1.3, 1.5, 1680),
    "Macarthur FC": (6, 1.4, 1.5, 1680),
    "Perth Glory": (5, 1.2, 1.6, 1640),
    "Newcastle Jets": (5, 1.2, 1.6, 1640),
}

DEFAULT_STATS = (7, 1.4, 1.4, 1780)


def _http_get(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (predictor)"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        print(f"  HTTP {e.code}: {e.reason}")
    except Exception as e:
        print(f"  Error: {e}")
    return None


def _parse_fixture(event: dict) -> tuple[str, str, str, str, datetime] | None:
    try:
        comp = event["competitions"][0]
        home, away = None, None
        for c in comp.get("competitors", []):
            name = c["team"]["displayName"]
            if c.get("homeAway") == "home":
                home = name
            elif c.get("homeAway") == "away":
                away = name
        if not home or not away:
            return None
        raw = event.get("date", "")
        try:
            ko_utc = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        ko_local = ko_utc.astimezone()
        kickoff = ko_local.strftime("%Y-%m-%d %H:%M")
        status = (event.get("status", {}).get("type", {}).get("state") or "").lower()
        return home, away, kickoff, status, ko_local
    except Exception:
        return None


def _team_form(name: str, market_prob: float | None = None, is_home: bool = True) -> TeamForm:
    """Return team form. If stats are unknown and an ESPN-implied win probability
    is supplied, derive form from the market (like fetcher.py does) instead of
    falling back to flat defaults.
    """
    stats = TEAM_STATS.get(name)
    if stats is None and market_prob is not None and 0.05 < market_prob < 0.95:
        # Market-calibrated derivation for clubs missing from TEAM_STATS.
        gs_base = 1.0 + market_prob * (2.4 if is_home else 2.0)
        gc_base = max(0.4, 2.4 - market_prob * (1.9 if is_home else 1.7))
        stats = (
            int(round(min(15, max(0, market_prob * 18)))),
            round(gs_base, 2),
            round(gc_base, 2),
            int(1500 + (market_prob - 0.4) * 1200),
        )
    if stats is None:
        stats = DEFAULT_STATS
    return TeamForm(
        name=name,
        last5_points=stats[0],
        goals_scored_avg=stats[1],
        goals_conceded_avg=stats[2],
        rating=stats[3],
    )


def _american_to_decimal(s) -> float | None:
    try:
        v = int(str(s).replace("+", ""))
    except (TypeError, ValueError):
        return None
    if v == 0:
        return None
    return round((v / 100.0) + 1.0, 2) if v > 0 else round((100.0 / abs(v)) + 1.0, 2)


def _extract_espn_odds(event: dict) -> dict[str, float]:
    """Pull DraftKings h2h + O/U line from ESPN's odds block (when present).

    Returns a dict of decimal odds compatible with our match.odds schema:
        {'1': x, 'X': x, '2': x, 'O2.5': x, 'U2.5': x} — any subset.
    """
    out: dict[str, float] = {}
    try:
        blocks = event["competitions"][0].get("odds") or []
    except (KeyError, IndexError, TypeError):
        return out
    for block in blocks:
        if not isinstance(block, dict):
            continue
        ml = block.get("moneyline") or {}
        for key, side in (("1", "home"), ("2", "away"), ("X", "draw")):
            leg = ml.get(side) or {}
            close = leg.get("close") or leg.get("open") or {}
            dec = _american_to_decimal(close.get("odds"))
            if dec:
                out.setdefault(key, dec)
        total = block.get("total") or {}
        line = block.get("overUnder")
        if line is not None:
            over_leg = (total.get("over") or {}).get("close") or (total.get("over") or {}).get("open") or {}
            under_leg = (total.get("under") or {}).get("close") or (total.get("under") or {}).get("open") or {}
            ok = _american_to_decimal(over_leg.get("odds"))
            uk = _american_to_decimal(under_leg.get("odds"))
            try:
                line_f = float(line)
                if ok:
                    out.setdefault(f"O{line_f}", ok)
                if uk:
                    out.setdefault(f"U{line_f}", uk)
            except (TypeError, ValueError):
                pass
        if out:
            break  # first provider wins (ESPN orders by priority)
    # Derive Double Chance prices from moneyline (ESPN doesn't expose DC directly).
    if "1" in out and "X" in out:
        out["1X"] = round(1 / (1 / out["1"] + 1 / out["X"]), 2)
    if "X" in out and "2" in out:
        out["X2"] = round(1 / (1 / out["X"] + 1 / out["2"]), 2)
    return out


def _fair_odds(prob: float) -> float | None:
    if prob <= 0.001:
        return None
    return round(BOOK_MARGIN / prob, 2)


def _build_match(home: str, away: str, kickoff: str, league: str, idx: int, event_id: str = "", slug: str = "", espn_odds: dict | None = None) -> dict:
    espn_odds = espn_odds or {}
    # Derive market-implied win probs for form calibration when stats are unknown.
    home_prob = away_prob = None
    if all(k in espn_odds for k in ("1", "X", "2")):
        p1, pX, p2 = 1 / espn_odds["1"], 1 / espn_odds["X"], 1 / espn_odds["2"]
        norm = p1 + pX + p2
        home_prob, away_prob = p1 / norm, p2 / norm

    home_form = _team_form(home, home_prob, is_home=True)
    away_form = _team_form(away, away_prob, is_home=False)
    match = Match(
        match_id=f"{league[:3].upper()}-{idx:03d}",
        league=league,
        kickoff=kickoff,
        home=home_form,
        away=away_form,
        odds={},
    )
    probs = model_probabilities(match)

    odds = {}
    for key in ("1", "X", "2", "1X", "X2", "12", "O1.5", "U1.5", "O2.5", "U2.5", "O4.5", "U4.5"):
        val = _fair_odds(probs.get(key, 0))
        if val is not None:
            odds[key] = val
    # Real bookmaker prices override synthesised ones for keys ESPN exposes.
    for k, v in espn_odds.items():
        odds[k] = v

    return {
        "match_id": match.match_id,
        "event_id": event_id,
        "espn_slug": slug,
        "league": league,
        "kickoff": kickoff,
        "home": {
            "name": home,
            "last5_points": home_form.last5_points,
            "goals_scored_avg": home_form.goals_scored_avg,
            "goals_conceded_avg": home_form.goals_conceded_avg,
            "rating": home_form.rating,
        },
        "away": {
            "name": away,
            "last5_points": away_form.last5_points,
            "goals_scored_avg": away_form.goals_scored_avg,
            "goals_conceded_avg": away_form.goals_conceded_avg,
            "rating": away_form.rating,
        },
        "odds": odds,
    }


def _scout_date(slug: str, target_date) -> list[dict]:
    yyyymmdd = target_date.strftime("%Y%m%d")
    url = (
        f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
        f"?dates={yyyymmdd}"
    )
    data = _http_get(url)
    return (data or {}).get("events", [])


def scout() -> list[dict]:
    """Scout ESPN for games kicking off TODAY (local time).

    If today has no fixtures at all, fall back to TOMORROW so the UI is
    never empty on a quiet weekday. Never goes further than 1 day out.
    """
    today = datetime.now().astimezone().date()
    tomorrow = today + timedelta(days=1)

    collected: list[dict] = []
    idx = 1
    unknown: set[str] = set()

    def run_pass(target_date) -> int:
        nonlocal idx
        added_total = 0
        for slug, league in LEAGUES.items():
            events = _scout_date(slug, target_date)
            added = 0
            for event in events:
                parsed = _parse_fixture(event)
                if not parsed:
                    continue
                home, away, kickoff, status, ko_local = parsed
                if status == "post":
                    continue
                # ESPN's `dates` param is anchored to ET game-date, so a fixture
                # tipping off after midnight UTC still belongs to today's slate.
                # Accept events whose local kickoff date is target_date OR
                # target_date+1 to absorb the UTC wraparound (affects MLS,
                # late Brasileirao/Liga MX games most).
                if ko_local.date() not in (target_date, target_date + timedelta(days=1)):
                    continue
                if home not in TEAM_STATS:
                    unknown.add(home)
                if away not in TEAM_STATS:
                    unknown.add(away)
                collected.append(_build_match(
                    home, away, kickoff, league, idx,
                    event_id=str(event.get("id", "")),
                    slug=slug,
                    espn_odds=_extract_espn_odds(event),
                ))
                idx += 1
                added += 1
            if added:
                print(f"  {league}: {added}")
            added_total += added
        return added_total

    print(f"Scouting games for {today.isoformat()}...")
    total = run_pass(today)
    if total == 0:
        print(f"No fixtures today — falling back to tomorrow ({tomorrow.isoformat()})")
        total = run_pass(tomorrow)

    if collected:
        TARGET.write_text(json.dumps(collected, indent=2), encoding="utf-8")
        print(f"Saved {len(collected)} fixtures to {TARGET.name}")
    else:
        print("No fixtures scouted — keeping existing sample file.")

    if unknown:
        print(f"Note: {len(unknown)} club(s) used default stats: {sorted(unknown)[:6]}...")

    return collected


if __name__ == "__main__":
    scout()
