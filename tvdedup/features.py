"""Model words, binary product vectors (Algorithm 1 of Hartveld et al. 2018) and brands.

Model words
  * title model words: the regex of the paper,
        [a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*
  * key-value model words: ^\\d+(\\.\\d+)?[a-zA-Z]+$|^\\d+(\\.\\d+)?$ , applied to every whitespace
    token of a value. In the baseline the non-numeric part is deleted ('20.8lbs' -> '20.8').
    Our extension keeps the (canonical) unit ('33.7lb' stays '33.7lb').

Binary vector (Algorithm 1): b^p_mw = 1 if
    mw in MW_title and mw is in title(p),  or
    mw in MW_title and mw is in values(p), or
    mw in MW_value and mw is in values(p).
"""
import re
from dataclasses import dataclass

import numpy as np

from .cleaning import clean_key, clean_text

TITLE_MW = re.compile(r"[a-zA-Z0-9]*(?:(?:[0-9]+[^0-9, ]+)|(?:[^0-9, ]+[0-9]+))[a-zA-Z0-9]*")
VALUE_MW = re.compile(r"^\d+(?:\.\d+)?[a-zA-Z]+$|^\d+(?:\.\d+)?$")
LEADING_NUMBER = re.compile(r"^\d+(?:\.\d+)?")

# Brands from Wikipedia's "List of television manufacturers" (the source the MSMP+ paper uses, [15]),
# retrieved Nov 2026, written the way the brand appears on a product ("LG Electronics" -> "lg"),
# completed with the TV brands of this data set that the list misses.
TV_BRANDS = (
    "acer admiral aga aiwa akai alba amstrad andrea apex apple arcam arise audiovox avegon awa "
    "baird bang&olufsen beko benq binatone blaupunkt bpl brionvega bush cello changhong chimei "
    "compal conar conrac cossor craig crosley curtis daewoo dell delmonico dumont durabrand "
    "durastar dynatron ekco electrohome element emerson emi farnsworth ferguson ferranti finlux "
    "fisher fujitsu funai geloso ge goodmans google gradiente graetz grundig haier hallicrafters "
    "hannspree heathkit hinari hisense hitachi hoffman itel itt jensen jvc kec kenmore kent kolin "
    "kloss kogan kolster konka lanix le lg lloyd's loewe luxor magnavox marantz marconiphone matsui "
    "memorex micromax metz mitsubishi mivar motorola muntz murphy nec nokia nordmende onida orion "
    "packard panasonic pensonic philco philips pioneer planar polaroid polytron proline proscan pye "
    "pyle quasar radioshack radiowealth rauland rca realistic rediffusion saba salora samsung "
    "sansui sanyo schneider seiki seleco setchell setron sharp siemens singer skyworth sony soyo "
    "stromberg supersonic sylvania symphonic tandy tanin tatung tcl technics teco teleavia "
    "telefunken teletronics thomson thorn toshiba tpv ultra union vestel videocon videoton vizio "
    "vu walton westinghouse xiaomi zanussi zenith zonda "
    # TV brands that occur in the data but are missing from the Wikipedia list (the MSM paper uses
    # "a manually created list of the most common brand names")
    "affinity avue azend coby compaq contex curtisyoung dynex elo epson gpx hiteker hp insignia "
    "naxa optoma sceptre sigmac sunbritetv upstar venturer viewsonic viore"
).split()
_BRAND_RX = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(b) for b in TV_BRANDS) + r")(?![a-z0-9])")


@dataclass
class Doc:
    """A cleaned product as used by LSH and MSM."""
    idx: int
    shop: str
    title: str
    kv: dict                  # cleaned key -> cleaned value
    brand: str
    title_mw: frozenset
    mw: frozenset             # the 1-entries of the binary vector (Algorithm 1)


def title_model_words(text):
    return {m.group(0) for m in TITLE_MW.finditer(text) if m.group(0)}


def value_model_words(values, keep_units):
    out = set()
    for v in values:
        for tok in v.split():
            if VALUE_MW.match(tok):
                out.add(tok if keep_units else LEADING_NUMBER.match(tok).group(0))
    return out


def detect_brand(title, kv):
    """First listed TV brand in the title; otherwise a listed brand in the 'brand' attribute."""
    m = _BRAND_RX.search(title)
    if m:
        return m.group(1)
    for key in ("brand", "brand name"):
        if key in kv:
            m = _BRAND_RX.search(kv[key])
            if m:
                return m.group(1)
    return None


def preprocess(products, mode):
    """Clean every product and build its binary vector (Algorithm 1)."""
    keep_units = mode == "msmp+u"
    cleaned = []
    for p in products:
        title = clean_text(p.title, mode)
        kv = {}
        for k, v in p.features.items():
            ck, cv = clean_key(k), clean_text(v, mode)
            if ck and cv:
                kv[ck] = cv
        cleaned.append((p, title, kv))

    mw_title_all = set()
    for _, title, _ in cleaned:
        mw_title_all |= title_model_words(title)

    docs = []
    for p, title, kv in cleaned:
        values = list(kv.values())
        t_mw = title_model_words(title)
        in_values = title_model_words(" ".join(values)) & mw_title_all   # mw_title in values(p)
        mw = t_mw | in_values | value_model_words(values, keep_units)
        docs.append(Doc(p.idx, p.shop, title, kv, detect_brand(title, kv), frozenset(t_mw), frozenset(mw)))
    return docs


def build_binary_representation(docs):
    """Vocabulary MW and, per product, the indices of the 1-entries of its binary vector."""
    vocab = sorted(set().union(*(d.mw for d in docs)))
    index = {w: i for i, w in enumerate(vocab)}
    return vocab, [np.array(sorted(index[w] for w in d.mw), dtype=np.int64) for d in docs]
