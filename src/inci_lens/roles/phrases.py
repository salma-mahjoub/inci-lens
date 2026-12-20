"""Plain words for the functions CosIng uses, in English and French.

The order is the order of display: what a user wants to know about a hair or skin product comes
first (conditioning, moisture, cleansing), technical roles (pH, solvent) come last, so that an
ingredient with many functions is described by its most telling ones. Each phrase paraphrases the
CosIng definition of the function and says what the ingredient does in the product, never that it is
good for health.
"""

PHRASES: dict[str, tuple[str, str]] = {
    "HAIR CONDITIONING": (
        "conditions the hair (softer, shinier, easier to comb)",
        "adoucit et démêle les cheveux (plus souples, plus brillants, plus faciles à coiffer)",
    ),
    "DETANGLING": ("helps detangle the hair", "aide à démêler les cheveux"),
    "SKIN CONDITIONING - EMOLLIENT": (
        "softens and smooths the skin",
        "adoucit et assouplit la peau",
    ),
    "SKIN CONDITIONING - HUMECTANT": (
        "helps the skin hold water",
        "aide la peau à retenir l'eau",
    ),
    "SKIN CONDITIONING - OCCLUSIVE": (
        "forms a barrier that slows water loss from the skin",
        "forme une barrière qui limite la perte d'eau de la peau",
    ),
    "SKIN CONDITIONING - MISCELLANEOUS": (
        "keeps the skin in good condition",
        "garde la peau en bon état",
    ),
    "SKIN CONDITIONING": ("keeps the skin in good condition", "garde la peau en bon état"),
    "HUMECTANT": ("attracts and holds water (moisturising)", "attire et retient l'eau (hydratant)"),
    "MOISTURISING": ("adds water to skin or hair", "apporte de l'eau à la peau ou aux cheveux"),
    "SMOOTHING": ("smooths the surface", "lisse la surface"),
    "SOOTHING": ("soothes the skin", "apaise la peau"),
    "SKIN PROTECTING": (
        "protects the skin from outside aggressions",
        "protège la peau des agressions extérieures",
    ),
    "ANTISTATIC": (
        "reduces static electricity (less flyaway hair)",
        "réduit l'électricité statique (moins de cheveux qui s'électrisent)",
    ),
    "REFATTING": ("replaces the fats the skin loses", "restitue les corps gras que la peau perd"),
    "FILM FORMING": (
        "leaves a thin film on skin or hair",
        "dépose un film fin sur la peau ou les cheveux",
    ),
    "SURFACTANT - CLEANSING": (
        "cleanses (lifts dirt and oil away)",
        "nettoie (décolle la saleté et le gras)",
    ),
    "CLEANSING": ("cleanses (lifts dirt and oil away)", "nettoie (décolle la saleté et le gras)"),
    "SURFACTANT - FOAM BOOSTING": ("boosts the foam", "renforce la mousse"),
    "FOAMING": ("makes the product foam", "fait mousser le produit"),
    "EXFOLIATING": (
        "helps remove dead cells from the surface",
        "aide à éliminer les cellules mortes en surface",
    ),
    "ABRASIVE": ("scrubs the surface", "frotte la surface (effet gommant)"),
    "KERATOLYTIC": ("loosens the outer layer of skin", "ramollit la couche externe de la peau"),
    "ANTI-SEBORRHEIC": (
        "helps against dandruff and an oily scalp",
        "aide contre les pellicules et le cuir chevelu gras",
    ),
    "ANTI-SEBUM": ("limits excess oil (sebum)", "limite l'excès de sébum"),
    "HAIR FIXING": ("holds the hairstyle", "maintient la coiffure"),
    "HAIR WAVING OR STRAIGHTENING": (
        "reshapes the hair (waving or straightening)",
        "change la forme des cheveux (ondulation ou lissage)",
    ),
    "HAIR DYEING": ("colours the hair", "colore les cheveux"),
    "BLEACHING": ("lightens hair or skin", "éclaircit les cheveux ou la peau"),
    "COLORANT": ("gives colour to the product", "donne de la couleur au produit"),
    "UV FILTER": ("filters the sun's UV rays", "filtre les UV du soleil"),
    "UV ABSORBER": ("absorbs UV light", "absorbe les UV"),
    "ANTIOXIDANT": (
        "slows oxidation, which protects the product (and the skin or hair)",
        "ralentit l'oxydation, ce qui protège le produit (et la peau ou les cheveux)",
    ),
    "TONIC": ("tones and refreshes", "tonifie"),
    "REFRESHING": ("gives a feeling of freshness", "donne une sensation de fraîcheur"),
    "ASTRINGENT": ("tightens the skin", "resserre la peau"),
    "DEODORANT": ("limits body odour", "limite les odeurs corporelles"),
    "ANTIPERSPIRANT": ("limits perspiration", "limite la transpiration"),
    "ORAL CARE": ("used for mouth care", "utilisé pour les soins de la bouche"),
    "ANTIPLAQUE": ("helps against dental plaque", "aide contre la plaque dentaire"),
    "NAIL CONDITIONING": ("keeps the nails in good condition", "garde les ongles en bon état"),
    "NAIL SCULPTING": ("shapes artificial nails", "sert à modeler des ongles artificiels"),
    "EYELASH CONDITIONING": ("conditions the eyelashes", "entretient les cils"),
    "DEPILATORY": ("removes hair", "élimine les poils"),
    "EPILATING": ("helps remove hair", "aide à épiler"),
    "TANNING": ("tans the skin", "bronze la peau"),
    "PERFUMING": ("gives a scent", "donne un parfum"),
    "FRAGRANCE": ("gives a scent", "donne un parfum"),
    "FLAVOURING": ("gives a taste", "donne du goût"),
    "PEARLESCENT": ("gives a pearly shine", "donne un éclat nacré"),
    "OPACIFYING": ("makes the product less transparent", "rend le produit moins transparent"),
    "SURFACTANT - EMULSIFYING": (
        "lets oil and water mix",
        "permet à l'huile et à l'eau de se mélanger",
    ),
    "EMULSION STABILISING": (
        "keeps the mixture from separating",
        "empêche le mélange de se séparer",
    ),
    "SURFACTANT - SOLUBILIZING": (
        "helps other ingredients dissolve",
        "aide les autres ingrédients à se dissoudre",
    ),
    "SURFACTANT - HYDROTROPE": (
        "helps other ingredients dissolve",
        "aide les autres ingrédients à se dissoudre",
    ),
    "SURFACTANT - DISPERSING": (
        "spreads particles evenly through the product",
        "répartit les particules dans le produit",
    ),
    "DISPERSING NON-SURFACTANT": (
        "spreads particles evenly through the product",
        "répartit les particules dans le produit",
    ),
    "SURFACE MODIFIER": (
        "changes the surface of other ingredients",
        "modifie la surface des autres ingrédients",
    ),
    "VISCOSITY CONTROLLING": (
        "adjusts the thickness of the product",
        "règle l'épaisseur du produit",
    ),
    "GEL FORMING": ("turns the product into a gel", "donne au produit une texture de gel"),
    "SLIP MODIFIER": ("makes the product glide", "fait glisser le produit"),
    "BINDING": ("holds the ingredients together", "lie les ingrédients entre eux"),
    "ADHESIVE": ("makes things stick", "fait adhérer"),
    "BULKING": ("adds volume to the product", "ajoute du volume au produit"),
    "ABSORBENT": ("absorbs liquids", "absorbe les liquides"),
    "ANTICAKING": ("keeps powders from clumping", "empêche les poudres de s'agglomérer"),
    "PLASTICISER": ("keeps films flexible", "garde les films souples"),
    "PRESERVATIVE": (
        "preserves the product against microbes",
        "conserve le produit en le protégeant des microbes",
    ),
    "ANTIMICROBIAL": (
        "limits the growth of microorganisms",
        "limite le développement des micro-organismes",
    ),
    "CHELATING": (
        "binds metal ions that would spoil the product",
        "capte les ions métalliques qui abîmeraient le produit",
    ),
    "LIGHT STABILIZER": (
        "protects the product from light",
        "protège le produit de la lumière",
    ),
    "ANTICORROSIVE": ("protects the packaging", "protège l'emballage"),
    "pH ADJUSTERS": ("adjusts the pH", "ajuste le pH"),
    "BUFFERING": ("keeps the pH stable", "garde le pH stable"),
    "SOLVENT": ("dissolves other ingredients", "dissout les autres ingrédients"),
    "ANTIFOAMING": ("limits foam", "limite la mousse"),
    "REDUCING": (
        "a reducing agent (changes the chemistry of other ingredients)",
        "agent réducteur",
    ),
    "OXIDISING": (
        "an oxidising agent (changes the chemistry of other ingredients)",
        "agent oxydant",
    ),
    "DENATURANT": (
        "makes alcohol unfit to drink",
        "rend l'alcool impropre à la consommation",
    ),
    "PROPELLANT": ("pushes the product out of a spray", "propulse le produit hors d'un spray"),
    "LYTIC": ("breaks other substances down", "décompose d'autres substances"),
}


def describe(function: str, language: str = "en") -> str:
    """Plain words for a CosIng function; the function itself in lower case when there is none."""
    phrase = PHRASES.get(function)
    return phrase[language == "fr"] if phrase else function.lower()


# CosIng also lists scent, taste, oral care and denaturing for ingredients that are only part of
# a fragrance or a mouthwash (salt, citric acid...): shown only when nothing else is known.
SECONDARY = {"PERFUMING", "FRAGRANCE", "FLAVOURING", "ORAL CARE", "DENATURANT"}


def most_telling(functions: list[str], count: int = 3) -> list[str]:
    """The functions to show: the first of the display order, without two saying the same."""
    main = [f for f in functions if f not in SECONDARY] or functions
    order = {name: i for i, name in enumerate(PHRASES)}
    ranked = sorted(main, key=lambda f: order.get(f, len(order)))
    shown, texts = [], set()
    for function in ranked:
        text = describe(function)
        if text not in texts:
            shown.append(function)
            texts.add(text)
    return shown[:count]
