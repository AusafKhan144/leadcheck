"""Common English given-name nicknames (formal -> nicknames).

Kept to standard English lists on purpose. Non-English diminutives are left for the
model's own knowledge, so the eval measures something beyond this table.
"""

FORMAL_TO_NICK: dict[str, list[str]] = {
    "abigail": ["abby", "gail"],
    "albert": ["al", "bert"],
    "alexander": ["alex", "al", "xander", "sandy"],
    "alexandra": ["alex", "lexi", "sandra", "sandy"],
    "alfred": ["al", "alf", "fred"],
    "andrew": ["andy", "drew"],
    "anthony": ["tony"],
    "barbara": ["barb", "babs"],
    "benjamin": ["ben", "benny", "benji"],
    "catherine": ["cathy", "kate", "katie", "cat"],
    "charles": ["charlie", "chuck", "chas"],
    "christina": ["chris", "tina", "christy"],
    "christine": ["chris", "tina", "christy"],
    "christopher": ["chris", "kit", "topher"],
    "daniel": ["dan", "danny"],
    "danielle": ["dani", "elle"],
    "david": ["dave", "davy"],
    "deborah": ["deb", "debbie"],
    "donald": ["don", "donnie"],
    "dorothy": ["dot", "dottie"],
    "edward": ["ed", "eddie", "ted", "ned"],
    "elizabeth": ["liz", "beth", "betty", "eliza", "lizzie", "libby", "betsy"],
    "frances": ["fran", "frankie"],
    "francis": ["frank", "fran"],
    "frederick": ["fred", "freddie", "rick"],
    "gregory": ["greg"],
    "henry": ["hank", "harry", "hal"],
    "jacob": ["jake", "jack"],
    "james": ["jim", "jimmy", "jamie"],
    "jennifer": ["jen", "jenny"],
    "john": ["jack", "johnny"],
    "jonathan": ["jon", "jonny"],
    "joseph": ["joe", "joey"],
    "katherine": ["kate", "kathy", "katie", "kat", "kay"],
    "kathleen": ["kathy", "kate", "kat"],
    "kenneth": ["ken", "kenny"],
    "lawrence": ["larry"],
    "margaret": ["maggie", "meg", "peggy", "marge", "greta", "daisy"],
    "matthew": ["matt"],
    "michael": ["mike", "mikey", "mick"],
    "michelle": ["shelly", "chelle"],
    "nathaniel": ["nate", "nat"],
    "nicholas": ["nick", "nicky"],
    "patricia": ["pat", "patty", "trish"],
    "patrick": ["pat", "paddy"],
    "peter": ["pete"],
    "philip": ["phil"],
    "rebecca": ["becky", "becca"],
    "richard": ["rick", "rich", "dick", "ricky"],
    "robert": ["rob", "bob", "bobby", "robbie", "bert"],
    "ronald": ["ron", "ronnie"],
    "samantha": ["sam", "sammy"],
    "samuel": ["sam", "sammy"],
    "stephen": ["steve"],
    "steven": ["steve"],
    "susan": ["sue", "suzy"],
    "theodore": ["ted", "teddy", "theo"],
    "thomas": ["tom", "tommy"],
    "timothy": ["tim", "timmy"],
    "victoria": ["vicky", "tori"],
    "william": ["will", "bill", "billy", "liam", "willy"],
}

NICK_TO_FORMAL: dict[str, list[str]] = {}
for _formal, _nicks in FORMAL_TO_NICK.items():
    for _n in _nicks:
        NICK_TO_FORMAL.setdefault(_n, []).append(_formal)


def nickname_variants(first_name: str) -> dict:
    n = first_name.strip().lower()
    return {
        "first_name": n,
        "formal_forms": sorted(NICK_TO_FORMAL.get(n, [])),
        "nicknames": sorted(FORMAL_TO_NICK.get(n, [])),
        "in_table": n in NICK_TO_FORMAL or n in FORMAL_TO_NICK,
        "note": "English nickname table only; absence is not evidence of a mismatch.",
    }
