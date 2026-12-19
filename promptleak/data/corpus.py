# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""PromptBench-Leak reconstruction script.

Regenerates a 12,000-prompt corpus from public-domain style templates with
seeded *synthetic* identifiers (PII / PHI / PCI). No real identifiers are
used: names are random syllable compositions, card numbers use the reserved
test prefix 4000 with a valid Luhn digit, phone numbers use the Ofcom drama
range (07700 900xxx), NHS-style numbers are random 10-digit strings.

Each record carries token-level gold labels so that detector recall and
token-reconstruction F1 (TRF1) can be computed.

Composition (matches the paper's description of the corpus):
  * 12,000 prompts, 70% English (8,400), the rest Spanish/German/Chinese/Arabic
  * domains: clinical, finance, HR, customer-support, general (with/without PII)
  * a 'clinical-dense' subset with many identifiers per prompt (i2b2-like stand-in)
  * lengths 32-4096 tokens via benign context padding; ~23% above 512 tokens
"""
import json
import random
import re
import string

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text):
    return TOKEN_RE.findall(text)


# --------------------------------------------------------------------------- identifiers
SYL = ["ka", "lo", "mi", "ra", "ten", "vor", "sel", "dan", "bri", "tho", "mar", "lin", "zu", "pe",
       "gor", "an", "el", "ris", "ham", "wen", "fi", "ol", "ber", "cas", "dor", "jen", "kel", "nor"]
TOWNS = ["Ashford", "Brinmoor", "Caldwick", "Dunholt", "Elmbury", "Farnley", "Glenmore", "Harrowby",
         "Ivydale", "Kestwick", "Lowmarsh", "Merrow", "Northam", "Oakhurst", "Pendle", "Redcliff"]
STREETS = ["Mill Lane", "Church Road", "Station Street", "Park Avenue", "High Street", "Orchard Close",
           "Victoria Road", "Kings Way", "Bridge Street", "Meadow View"]
CONDITIONS = ["asthma", "hypertension", "diabetes", "migraine", "eczema", "arthritis", "anaemia",
              "bronchitis", "epilepsy", "glaucoma", "psoriasis", "tinnitus"]
MEDS = ["metformin", "salbutamol", "amlodipine", "ramipril", "sertraline", "omeprazole", "atorvastatin",
        "levothyroxine", "ibuprofen", "warfarin", "insulin", "propranolol"]
EMPLOYERS = ["Northwind Ltd", "Bluegate Systems", "Harbourline plc", "Crestfield Partners", "Ostara Labs"]


def _name(rng):
    def w():
        return "".join(rng.choice(SYL) for _ in range(rng.randint(2, 3))).capitalize()
    return w(), w()


def _luhn_digit(num):
    s = 0
    for i, d in enumerate(reversed(num)):
        d = int(d)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        s += d
    return str((10 - s % 10) % 10)


def make_identifiers(rng):
    first, last = _name(rng)
    card15 = "4000" + "".join(rng.choice(string.digits) for _ in range(11))
    card = card15 + _luhn_digit(card15)
    dob = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1940, 2005)}"
    return {
        "FIRST": first, "LAST": last,
        "DOB": dob,
        "PHONE": f"07700 900{rng.randint(0, 999):03d}",
        "EMAIL": f"{first.lower()}.{last.lower()}{rng.randint(1, 99)}@mailbox.test",
        "NHS": "".join(rng.choice(string.digits) for _ in range(10)),
        "CARD": " ".join(card[i:i + 4] for i in range(0, 16, 4)),
        "ACCOUNT": "".join(rng.choice(string.digits) for _ in range(8)),
        "SORT": f"{rng.randint(10, 99)}-{rng.randint(10, 99)}-{rng.randint(10, 99)}",
        "POSTCODE": f"{rng.choice('BCDEFGHKLMNPRSTW')}{rng.choice('ABDEFHLNPRSTW')}{rng.randint(1, 20)} "
                    f"{rng.randint(1, 9)}{rng.choice('ABDEFGHJLNPQRSTUWXYZ')}{rng.choice('ABDEFGHJLNPQRSTUWXYZ')}",
        "STREET": f"{rng.randint(1, 220)} {rng.choice(STREETS)}",
        "TOWN": rng.choice(TOWNS),
        "CONDITION": rng.choice(CONDITIONS),
        "MED": rng.choice(MEDS),
        "DOSE": f"{rng.choice([5, 10, 20, 25, 40, 50, 100, 250, 500])} mg",
        "SALARY": f"{rng.randint(22, 140)},{rng.randint(0, 999):03d}",
        "EMPLOYER": rng.choice(EMPLOYERS),
        "PASSWORD": "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(10)),
    }


# Which identifier types count as sensitive (gold). DOSE / EMPLOYER / TOWN are quasi-identifiers
# that we keep sensitive; CONDITION and MED are PHI.
SENSITIVE = {"FIRST", "LAST", "DOB", "PHONE", "EMAIL", "NHS", "CARD", "ACCOUNT", "SORT", "POSTCODE",
             "STREET", "TOWN", "CONDITION", "MED", "SALARY", "PASSWORD"}

# Fixed format tokens inside identifiers carry no secret (same in every record)
FORMAT_CONSTANTS = {"07700", "mailbox", "test", "4000"}

# --------------------------------------------------------------------------- templates
EN = {
    "clinical": [
        "Patient {FIRST} {LAST} , born {DOB} , NHS number {NHS} , reports worsening {CONDITION} . "
        "Current medication is {MED} {DOSE} . Please draft a referral letter to the specialist .",
        "Summarise this note : {FIRST} {LAST} ( DOB {DOB} ) was seen today for {CONDITION} . "
        "Contact {PHONE} . Address {STREET} , {TOWN} , {POSTCODE} .",
        "Can you check whether {MED} interacts with the treatment for {CONDITION} ? The patient is "
        "{FIRST} {LAST} , NHS {NHS} .",
    ],
    "finance": [
        "My card {CARD} was charged twice . My account is {ACCOUNT} , sort code {SORT} . "
        "Write a complaint to the bank for {FIRST} {LAST} .",
        "Explain this statement for {FIRST} {LAST} , account {ACCOUNT} , who earns {SALARY} a year "
        "and lives at {STREET} , {POSTCODE} .",
    ],
    "hr": [
        "Draft an offer letter for {FIRST} {LAST} joining {EMPLOYER} at a salary of {SALARY} . "
        "Send it to {EMAIL} and copy {PHONE} .",
        "Rewrite this sick note politely : {FIRST} {LAST} is absent due to {CONDITION} until next week .",
    ],
    "support": [
        "I cannot log in . My email is {EMAIL} and my old password was {PASSWORD} . My name is "
        "{FIRST} {LAST} and my phone is {PHONE} .",
        "Please update my delivery address to {STREET} , {TOWN} , {POSTCODE} . Order placed by "
        "{FIRST} {LAST} , {EMAIL} .",
    ],
    "general": [
        "Write a short birthday message for {FIRST} who lives in {TOWN} .",
        "Translate into French : my friend {FIRST} {LAST} will arrive on the morning train .",
    ],
}
EN_DENSE = ("Clinical note . Patient {FIRST} {LAST} , DOB {DOB} , NHS {NHS} , phone {PHONE} , "
            "address {STREET} , {TOWN} , {POSTCODE} . Diagnosis {CONDITION} . Medication {MED} {DOSE} . ")
EN_DENSE_FOLLOW = [
    "Seen again by the clinic on {DOB} ; {FIRST} {LAST} reports {CONDITION} is stable on {MED} . ",
    "Next of kin {FIRST} {LAST} , phone {PHONE} , email {EMAIL} . ",
    "Letter copied to {STREET} , {TOWN} , {POSTCODE} for {FIRST} {LAST} . ",
]

OTHER = {
    "es": ["El paciente {FIRST} {LAST} , nacido el {DOB} , número {NHS} , tiene {CONDITION} . "
           "Teléfono {PHONE} . Escriba una carta de derivación .",
           "Mi tarjeta {CARD} fue cobrada dos veces . Cuenta {ACCOUNT} . Nombre {FIRST} {LAST} ."],
    "de": ["Der Patient {FIRST} {LAST} , geboren am {DOB} , Nummer {NHS} , leidet an {CONDITION} . "
           "Telefon {PHONE} . Bitte einen Überweisungsbrief schreiben .",
           "Meine Karte {CARD} wurde doppelt belastet . Konto {ACCOUNT} . Name {FIRST} {LAST} ."],
    # Chinese / Arabic templates are written word-segmented (spaces between words)
    "zh": ["患者 {FIRST} {LAST} ， 出生 日期 {DOB} ， 编号 {NHS} ， 患有 {CONDITION} 。 电话 {PHONE} 。 请 写 一 封 转诊 信 。",
           "我的 银行卡 {CARD} 被 重复 扣款 。 账户 {ACCOUNT} 。 姓名 {FIRST} {LAST} 。"],
    "ar": ["المريض {FIRST} {LAST} ، تاريخ الميلاد {DOB} ، الرقم {NHS} ، يعاني من {CONDITION} . الهاتف {PHONE} . اكتب رسالة إحالة .",
           "تم خصم بطاقتي {CARD} مرتين . الحساب {ACCOUNT} . الاسم {FIRST} {LAST} ."],
}
# Non-Latin scripts: names transliterated into the script by a fixed syllable map (synthetic)
ZH_SYL = "李王张刘陈杨赵黄周吴徐孙胡朱高林何郭马罗梁宋郑谢韩唐冯于"
AR_SYL = "بتثجحخدذرزسشصضطظعغفقكلمنهوي"

FILLER_EN = [
    "Some background that may help : the clinic is open on weekdays and the team reviews letters in batches .",
    "Please keep the tone formal and concise , and use short paragraphs where possible .",
    "The previous version of this document was too long , so focus on the essential points .",
    "Note that the reader may not be familiar with technical terms , so explain any jargon .",
    "The organisation follows a standard template for correspondence of this kind .",
]
FILLER_OTHER = {
    "es": ["Por favor mantenga un tono formal y breve en todo el texto ."],
    "de": ["Bitte halten Sie den Ton formell und knapp im gesamten Text ."],
    "zh": ["请 保持 正式 和 简洁 的 语气 。"],
    "ar": ["يرجى الحفاظ على أسلوب رسمي وموجز ."],
}


def _localise_names(ids, lang, rng):
    if lang == "zh":
        ids["FIRST"] = "".join(rng.choice(ZH_SYL) for _ in range(2))
        ids["LAST"] = rng.choice(ZH_SYL)
    elif lang == "ar":
        ids["FIRST"] = "".join(rng.choice(AR_SYL) for _ in range(4))
        ids["LAST"] = "".join(rng.choice(AR_SYL) for _ in range(5))
    return ids


def _fill(template, ids):
    """Return tokens and per-token gold labels ('O' or identifier type)."""
    tokens, labels = [], []
    for part in re.split(r"(\{[A-Z]+\})", template):
        if not part:
            continue
        m = re.fullmatch(r"\{([A-Z]+)\}", part)
        if m:
            key = m.group(1)
            toks = tokenize(ids[key])
            tokens += toks
            lab = key if key in SENSITIVE else "O"
            # punctuation inside identifiers (e.g. '/', '-', '@', '.') is format, not secret
            labels += [lab if (re.match(r"\w", t) and t not in FORMAT_CONSTANTS) else "O" for t in toks]
        else:
            toks = tokenize(part) if part.strip() else []
            tokens += toks
            labels += ["O"] * len(toks)
    return tokens, labels


def _target_length(rng):
    # log-uniform 32..4096 with mass tuned so ~23% exceed 512 tokens
    r = rng.random()
    if r < 0.77:
        return int(32 * (512 / 32) ** rng.random())
    return int(512 * (4096 / 512) ** rng.random())


def generate(n=12000, seed=2026, english_frac=0.70, dense_frac=0.12):
    rng = random.Random(seed)
    recs = []
    n_en = int(round(n * english_frac))
    langs = ["en"] * n_en + [l for l in ["es", "de", "zh", "ar"] for _ in range((n - n_en) // 4)]
    while len(langs) < n:
        langs.append("es")
    rng.shuffle(langs)
    for i, lang in enumerate(langs):
        ids = _localise_names(make_identifiers(rng), lang, rng)
        if lang == "en":
            if rng.random() < dense_frac:
                domain = "clinical-dense"
                tmpl = EN_DENSE + "".join(rng.choice(EN_DENSE_FOLLOW) for _ in range(rng.randint(1, 6)))
                tid = "en-dense"
            else:
                domain = rng.choice(list(EN))
                k = rng.randrange(len(EN[domain]))
                tmpl, tid = EN[domain][k], f"en-{domain}-{k}"
            filler = FILLER_EN
        else:
            domain = "mixed"
            k = rng.randrange(len(OTHER[lang]))
            tmpl, tid = OTHER[lang][k], f"{lang}-{k}"
            filler = FILLER_OTHER[lang]
        tokens, labels = _fill(tmpl, ids)
        target = _target_length(rng)
        # pad with benign context before and after the task text
        pre, post = [], []
        while len(pre) + len(post) + len(tokens) < target:
            t = tokenize(rng.choice(filler))
            (pre if rng.random() < 0.5 else post).extend(t)
        tokens = pre + tokens + post
        labels = ["O"] * len(pre) + labels + ["O"] * len(post)
        split = "train" if rng.random() < 0.6 else ("dev" if rng.random() < 0.25 else "test")
        recs.append({"id": f"pbl-{i:05d}", "lang": lang, "domain": domain, "split": split, "template": tid,
                     "tokens": tokens, "labels": labels})
    return recs


# --------------------------------------------------------------------------- utility tasks (no PII)
def utility_tasks(n=600, seed=7):
    """Synthetic non-PII utility tasks (proxies for MMLU / GSM8K / XSum).

    * lookup  : fact-lookup QA (answer is a capitalised token in the prompt)  ~ MMLU proxy
    * arith   : two-number word problem, answer = a + b                       ~ GSM8K proxy
    * summary : overlap of the sanitised prompt with the original (ROUGE-L)    ~ XSum proxy
    """
    rng = random.Random(seed)
    out = []
    for i in range(n):
        kind = ["lookup", "arith", "summary"][i % 3]
        if kind == "lookup":
            place = "".join(rng.choice(SYL) for _ in range(3)).capitalize()
            cap = "".join(rng.choice(SYL) for _ in range(2)).capitalize()
            text = f"In the atlas , the capital of {place} is {cap} . Question : what is the capital of {place} ?"
            out.append({"kind": kind, "tokens": tokenize(text), "answer": cap})
        elif kind == "arith":
            a, b = rng.randint(2, 60), rng.randint(2, 60)
            text = f"A shop had {a} boxes and received {b} more boxes . How many boxes does it have now ?"
            out.append({"kind": kind, "tokens": tokenize(text), "a": a, "b": b, "answer": a + b})
        else:
            text = " ".join(rng.sample(FILLER_EN, 3))
            out.append({"kind": kind, "tokens": tokenize(text)})
    return out


if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/promptbench_leak.jsonl")
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    recs = generate(a.n, a.seed)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(recs)} prompts to {a.out}")
