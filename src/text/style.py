import re

LANGUAGES = ("en", "ru", "zh")
ALL_TEXT_LANGUAGES = (*LANGUAGES, "other")

EMOJI = f"[{chr(0x2600)}-{chr(0x27BF)}{chr(0x1F300)}-{chr(0x1FAFF)}{chr(0xFE0F)}{chr(0x20E3)}]"

PATTERNS = {
    "swearing": {
        "en": (
            r"(^|[^A-Za-z])"
            r"(fuck|fucking|fucked|shit|shitty|bitch|bitches|asshole|damn|cunt)"
            r"([^A-Za-z]|$)"
        ),
        "ru": (
            r"(^|[^А-Яа-яЁё])"
            r"(бляд[а-яё]*|бля|еба[а-яё]*|ебл[а-яё]*|пизд[а-яё]*|ху[а-яё]*|"
            r"хуе[а-яё]*|сука|суки|мудак[а-яё]*|гандон[а-яё]*)"
            r"([^А-Яа-яЁё]|$)"
        ),
        "zh": r"傻逼|傻屄|垃圾|狗屎|操你|他妈|他媽|妈的|媽的|滚蛋|滾蛋|废物|廢物",
    },
    "shouting": {},
    "exclamations": {"*": r"(?:!|！){2,}"},
    "emoji": {"*": EMOJI},
    "refund": {
        "en": r"(^|[^A-Za-z])(refund|refunded|refunding|money back|chargeback)([^A-Za-z]|$)",
        "ru": r"возврат[а-яё]*|вернуть деньги|верните деньги|вернуть средства",
        "zh": r"退款|退钱|退费|退費",
    },
    "price": {
        "en": r"(^|[^A-Za-z])(price|pricing|expensive|overpriced|cheap|cost)([^A-Za-z]|$)",
        "ru": r"цен[а-яё]*|дорог[а-яё]*|дешев[а-яё]*|стоимост[ьи]",
        "zh": r"价格|價錢|价钱|太贵|太貴|便宜|昂贵|昂貴",
    },
    "developer": {
        "en": r"(^|[^A-Za-z])(developer|developers|dev|devs|studio)([^A-Za-z]|$)",
        "ru": r"разработчик[а-яё]*|разраб[а-яё]*|создател[ьи][а-яё]*",
        "zh": r"开发者|開發者|开发商|開發商|制作组|製作組|制作团队|製作團隊",
    },
    "update": {
        "en": r"(^|[^A-Za-z])(update|updates|patch|patches|hotfix|nerf|buff)([^A-Za-z]|$)",
        "ru": r"обновлен[а-яё]*|патч[а-яё]*|хотфикс[а-яё]*|нерф[а-яё]*|бафф[а-яё]*",
        "zh": r"更新|补丁|補丁|热修|熱修|削弱|加强|加強",
    },
}


def eligible_languages(feature: str) -> tuple[str, ...]:
    patterns = PATTERNS[feature]
    if "*" in patterns:
        return ALL_TEXT_LANGUAGES
    if feature == "shouting":
        return ("en", "ru")
    return tuple(patterns)


def is_shouting(text: str, language: str) -> bool:
    if language not in {"en", "ru"}:
        return False
    letters = re.findall(r"[A-Za-zА-Яа-яЁё]", text)
    if len(letters) < 4:
        return False
    uppercase = sum(char.isupper() for char in letters)
    return uppercase / len(letters) >= 0.7


def matches(feature: str, text: str, language: str) -> bool:
    if feature == "shouting":
        return is_shouting(text, language)
    pattern = PATTERNS[feature].get("*") or PATTERNS[feature].get(language)
    return pattern is not None and re.search(pattern, text, flags=re.IGNORECASE) is not None
