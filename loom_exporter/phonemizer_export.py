"""Writes a rule-based phonemizer into a phoneme voice (loom.cpp ADR-145).

The phonemizer comes as a GGUF that its own package wrote (for orthography2ipa,
`python -m orthography2ipa.export_to_loom`). Its `loom.phonemizer.*` keys and `loom.text.languages` are
copied unchanged. The exporter does not import the phonemizer package and does not read the script.
"""
from gguf import GGUFReader, GGUFValueType

KEY_PREFIX = "loom.phonemizer."
LANGUAGES = "loom.text.languages"


def phonemizer_keys(path: str) -> dict:
    """The keys to copy, as {name: (value, type, array subtype or None)}."""
    reader = GGUFReader(path)
    keys = {}
    for field in reader.fields.values():
        if field.name.startswith(KEY_PREFIX) or field.name == LANGUAGES:
            kind = field.types[0]
            keys[field.name] = (field.contents(), kind, field.types[-1] if kind == GGUFValueType.ARRAY else None)
    if keys.get(KEY_PREFIX + "kind", (None,))[0] != "lua":
        raise ValueError(f"{path} declares no loom.phonemizer.kind = 'lua'")
    for name in (KEY_PREFIX + "script", LANGUAGES):
        if name not in keys:
            raise ValueError(f"{path} has no {name}")
    return keys


def unencodable(symbol: str, table: set, longest: int) -> str:
    """What `loom::PhonemeVocab::encode`'s longest match over `table` drops from `symbol`."""
    dropped, i = "", 0
    while i < len(symbol):
        for n in range(min(longest, len(symbol) - i), 0, -1):
            if symbol[i:i + n] in table:
                i += n
                break
        else:
            dropped += symbol[i]
            i += 1
    return dropped


def write_phonemizer(w, path: str, symbols: list) -> None:
    keys = phonemizer_keys(path)
    # The engine reads the phonemizer's language index from loom.text.languages, so a voice that
    # declares other languages cannot carry this phonemizer.
    held = w.kv_data[0].get(LANGUAGES)
    if held is not None and list(held.value) != list(keys[LANGUAGES][0]):
        raise ValueError(f"the voice declares {LANGUAGES} = {list(held.value)}, and {path} declares "
                         f"{keys[LANGUAGES][0]}; the phonemizer's language list must be the voice's")
    for name, (value, kind, sub_type) in keys.items():
        w.add_key_value(name, value, kind, sub_type=sub_type)
    table = set(symbols)
    longest = max(map(len, table))
    for code in keys[LANGUAGES][0]:
        emitted = keys.get(f"{KEY_PREFIX}phonemes.{code}", ([],))[0]
        missing = sorted(s for s in emitted if unencodable(s, table, longest))
        if missing:
            print(f"phonemizer {code}: {len(missing)} of {len(emitted)} symbols it can emit lose a part at "
                  f"encode, because the voice's table has no symbol for it: {' '.join(missing)}")
