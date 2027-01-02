"""Map between the naming conventions of the different data sources."""

from airsenal.game.enums import Chip

positions = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD", 5: "MNG"}

# The FPL API's names for each chip, as given by an entry's `active_chip`. These are
# different to our names for them.
chips_by_api_name = {
    "wildcard": Chip.WILDCARD,
    "freehit": Chip.FREE_HIT,
    "bboost": Chip.BENCH_BOOST,
    "3xc": Chip.TRIPLE_CAPTAIN,
}
api_names_by_chip = {chip: name for name, chip in chips_by_api_name.items()}

alternative_team_names = {
    "ARS": ["1", "Arsenal", "Arsenal FC"],
    "AVL": ["2", "Aston Villa", "Aston Villa FC"],
    "BOU": ["3", "Bournemouth", "AFC Bournemouth"],
    "BRE": ["4", "Brentford", "Brentford FC"],
    "BHA": [
        "5",
        "Brighton and Hove Albion",
        "Brighton",
        "Brighton & Hove Albion FC",
        "Brighton & Hove Albion",
    ],
    "CHE": ["6", "Chelsea", "Chelsea FC"],
    "COV": ["7", "Coventry City", "Coventry"],
    "CRY": ["8", "Crystal Palace", "Crystal Palace FC"],
    "EVE": ["9", "Everton", "Everton FC"],
    "FUL": ["10", "Fulham", "Fulham FC"],
    "HUL": ["11", "Hull", "Hull City"],
    "IPS": ["12", "Ipswich", "Ipswich Town"],
    "LEE": ["13", "Leeds", "Leeds United", "Leeds Utd"],
    "LIV": ["14", "Liverpool", "Liverpool FC"],
    "MCI": ["15", "Manchester City", "Man City", "Manchester City FC"],
    "MUN": [
        "16",
        "Manchester United",
        "Man Utd",
        "Manchester United FC",
        "Manchester Utd",
    ],
    "NEW": [
        "17",
        "Newcastle United",
        "Newcastle",
        "Newcastle United FC",
        "Newcastle Utd",
    ],
    "NFO": ["18", "Nott'm Forest", "Nottingham Forest"],
    "TOT": ["19", "Tottenham Hotspur", "Spurs", "Tottenham Hotspur FC"],
    "SUN": ["20", "Sunderland"],
    "WHU": ["West Ham United", "West Ham", "West Ham United FC"],
    "WOL": ["Wolves", "Wolverhampton Wanderers", "Wolverhampton Wanderers FC"],
    "LUT": ["Luton", "Luton Town"],
    "SHU": ["Sheffield United", "Sheffield Utd"],
    "NOR": ["Norwich City", "Norwich"],
    "WAT": ["Watford", "Watford FC"],
    "WBA": ["West Bromwich Albion", "West Brom"],
    "SWA": ["Swansea City"],
    "STK": ["Stoke City", "Stoke"],
    "MID": ["Middlesbrough"],
    "QPR": ["Queens Park Rangers"],
    "CAR": ["Cardiff", "Cardiff City", "Cardiff City FC"],
    "HUD": ["Huddersfield Town", "Huddersfield", "Huddersfield Town AFC"],
    "DER": ["Derby", "Derby County"],
    "LEI": ["Leicester", "Leicester City", "Leicester City FC"],
    "SOU": ["Southampton", "Southampton FC"],
    "BUR": ["Burnley", "Burnley FC"],
}


def canonical_team_name(name: str) -> str | None:
    """A team's three-letter code, from the code or any alias; None if unknown."""
    if name in alternative_team_names:
        return name
    for code, aliases in alternative_team_names.items():
        if name in aliases:
            return code
    return None
