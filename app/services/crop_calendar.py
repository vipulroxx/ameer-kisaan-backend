"""Crop calendar for Jharkhand: growth stages, timing rules and rectification advice.

Stage windows are days after sowing (planting, for potato) for common medium-duration
varieties grown in Jharkhand's Kharif and Rabi seasons. They follow the usual ICAR /
Birsa Agricultural University package-of-practice timings; varieties differ, so every
screen tells the farmer to confirm with the local KVK. This module is the single source
of truth: the API serves it to the web app and uses it to validate and analyse
what the farmer records.
"""
from dataclasses import dataclass
from datetime import date

KINDS = ("germination", "transplant", "vegetative", "flowering", "fruiting", "harvest")


@dataclass(frozen=True)
class Stage:
    key: str
    kind: str
    start: int  # earliest usual day after sowing
    end: int    # latest usual day after sowing
    en: str
    hi: str


def _s(key, kind, start, end, en, hi):
    return Stage(key, kind, start, end, en, hi)


GERM = ("germination", "germination")

CROPS: dict[str, dict] = {
    "rice": {
        "en": "Rice (Paddy)", "hi": "धान", "group": "cereal", "season": "kharif", "classifier": "Rice",
        "sowing": {"en": "Nursery: June 2nd fortnight to early July, after the first good monsoon rain.",
                   "hi": "नर्सरी: जून का दूसरा पखवाड़ा से जुलाई की शुरुआत, मानसून की पहली अच्छी बारिश के बाद।"},
        "soil": {"en": "Medium and low land (don/bahiyar), clay loam that holds water.",
                 "hi": "मध्यम और नीची ज़मीन (दोन/बहियार), पानी रोकने वाली चिकनी दोमट मिट्टी।"},
        "seed": {"en": "40 kg/ha for transplanting (nursery), 80–100 kg/ha direct seeded upland.",
                 "hi": "रोपाई के लिए 40 किलो/हेक्टेयर (नर्सरी), ऊपरी ज़मीन पर सीधी बुवाई में 80–100 किलो/हेक्टेयर।"},
        "varieties": "Sahbhagi Dhan, Naveen, IR-64 (DRT-1), Swarna Sub-1, BVD 109/110, Lalat",
        "stages": [
            _s("germination", "germination", 4, 10, "Germination in nursery", "नर्सरी में अंकुरण"),
            _s("transplanting", "transplant", 21, 30, "Transplanting", "रोपाई"),
            _s("tillering", "vegetative", 35, 55, "Tillering", "कल्ले निकलना"),
            _s("flowering", "flowering", 75, 100, "Panicle emergence / flowering", "बाली निकलना / फूल"),
            _s("grain_filling", "fruiting", 95, 120, "Grain filling", "दाना भरना"),
            _s("harvest", "harvest", 110, 140, "Maturity and harvest", "पकना और कटाई"),
        ],
    },
    "maize": {
        "en": "Maize", "hi": "मक्का", "group": "cereal", "season": "kharif", "classifier": "Maize",
        "sowing": {"en": "Kharif: mid June to mid July on upland (tanr) with good drainage.",
                   "hi": "खरीफ़: मध्य जून से मध्य जुलाई, अच्छे जल-निकास वाली ऊपरी ज़मीन (टांड़) पर।"},
        "soil": {"en": "Well-drained loam or sandy loam, pH 5.5–7.5; never waterlogged.",
                 "hi": "अच्छे जल-निकास वाली दोमट या बलुई दोमट, pH 5.5–7.5; पानी कभी न रुके।"},
        "seed": {"en": "20 kg/ha, rows 60 cm apart, plants 20–25 cm apart.",
                 "hi": "20 किलो/हेक्टेयर, कतार से कतार 60 सेमी, पौधे से पौधे 20–25 सेमी।"},
        "varieties": "Birsa Makka-1, Suwan, HQPM-1, DHM-117",
        "stages": [
            _s("germination", "germination", 4, 10, "Germination", "अंकुरण"),
            _s("knee_high", "vegetative", 25, 35, "Knee-high stage", "घुटने तक ऊँचाई"),
            _s("tasseling", "flowering", 50, 65, "Tasseling and silking", "नर मंजरी और भुट्टे के बाल"),
            _s("grain_filling", "fruiting", 65, 90, "Cob and grain filling", "भुट्टा और दाना भरना"),
            _s("harvest", "harvest", 90, 115, "Maturity and harvest", "पकना और कटाई"),
        ],
    },
    "madua": {
        "en": "Finger millet (Madua / Ragi)", "hi": "मड़ुआ (रागी)", "group": "millet", "season": "kharif",
        "classifier": None,
        "sowing": {"en": "Direct sowing or nursery in late June to July on upland.",
                   "hi": "जून के अंत से जुलाई तक ऊपरी ज़मीन पर सीधी बुवाई या नर्सरी।"},
        "soil": {"en": "Light upland soils; tolerates low fertility and dry spells.",
                 "hi": "हल्की ऊपरी ज़मीन; कम उपजाऊ ज़मीन और सूखे का दौर सह लेता है।"},
        "seed": {"en": "8–10 kg/ha direct sown, rows 22.5 cm apart.", "hi": "सीधी बुवाई में 8–10 किलो/हेक्टेयर, कतार 22.5 सेमी।"},
        "varieties": "A-404, BM-2, GPU-67",
        "stages": [
            _s("germination", "germination", 4, 8, "Germination", "अंकुरण"),
            _s("tillering", "vegetative", 25, 40, "Tillering", "कल्ले निकलना"),
            _s("ear_emergence", "flowering", 60, 75, "Ear emergence / flowering", "बाली निकलना / फूल"),
            _s("harvest", "harvest", 95, 120, "Maturity and harvest", "पकना और कटाई"),
        ],
    },
    "arhar": {
        "en": "Pigeon pea (Arhar)", "hi": "अरहर", "group": "pulse", "season": "kharif", "classifier": None,
        "sowing": {"en": "Mid June to early July on well-drained upland; often intercropped with maize or rice.",
                   "hi": "मध्य जून से जुलाई की शुरुआत, अच्छे जल-निकास वाली ऊपरी ज़मीन पर; अक्सर मक्का या धान के साथ अंतरफसल।"},
        "soil": {"en": "Well-drained loam, pH 6.5–7.5. Waterlogging kills the crop.",
                 "hi": "अच्छे जल-निकास वाली दोमट, pH 6.5–7.5। पानी रुकने से फसल मर जाती है।"},
        "seed": {"en": "15–20 kg/ha, rows 60–75 cm apart.", "hi": "15–20 किलो/हेक्टेयर, कतार 60–75 सेमी।"},
        "varieties": "Birsa Arhar-1, Bahar, IPA-203",
        "stages": [
            _s("germination", "germination", 5, 12, "Germination", "अंकुरण"),
            _s("branching", "vegetative", 30, 60, "Branching", "शाखाएँ निकलना"),
            _s("flowering", "flowering", 100, 140, "Flowering", "फूल आना"),
            _s("pod_filling", "fruiting", 120, 170, "Pod formation and filling", "फली बनना और भरना"),
            _s("harvest", "harvest", 160, 220, "Maturity and harvest", "पकना और कटाई"),
        ],
    },
    "urad": {
        "en": "Black gram (Urad)", "hi": "उड़द", "group": "pulse", "season": "kharif", "classifier": None,
        "sowing": {"en": "July, on upland after the monsoon sets in.", "hi": "जुलाई, मानसून आने के बाद ऊपरी ज़मीन पर।"},
        "soil": {"en": "Well-drained loam; avoid low land.", "hi": "अच्छे जल-निकास वाली दोमट; नीची ज़मीन से बचें।"},
        "seed": {"en": "20–25 kg/ha, rows 30 cm apart.", "hi": "20–25 किलो/हेक्टेयर, कतार 30 सेमी।"},
        "varieties": "Birsa Urid-1, PU-31, IPU-02-43",
        "stages": [
            _s("germination", "germination", 4, 8, "Germination", "अंकुरण"),
            _s("vegetative", "vegetative", 15, 30, "Leaf and branch growth", "पत्ती और शाखा बढ़वार"),
            _s("flowering", "flowering", 30, 45, "Flowering", "फूल आना"),
            _s("pod_filling", "fruiting", 40, 60, "Pod filling", "फली भरना"),
            _s("harvest", "harvest", 65, 85, "Maturity and harvest", "पकना और कटाई"),
        ],
    },
    "groundnut": {
        "en": "Groundnut", "hi": "मूँगफली", "group": "oilseed", "season": "kharif", "classifier": None,
        "sowing": {"en": "Mid June to mid July on light, well-drained upland.",
                   "hi": "मध्य जून से मध्य जुलाई, हल्की और अच्छे जल-निकास वाली ऊपरी ज़मीन पर।"},
        "soil": {"en": "Sandy loam with calcium; apply gypsum at flowering.",
                 "hi": "कैल्शियम वाली बलुई दोमट; फूल आने पर जिप्सम डालें।"},
        "seed": {"en": "80–100 kg kernels/ha, rows 30 cm, plants 10 cm apart.",
                 "hi": "80–100 किलो दाना/हेक्टेयर, कतार 30 सेमी, पौधे 10 सेमी।"},
        "varieties": "Birsa Bold, TAG-24, Girnar-2",
        "stages": [
            _s("germination", "germination", 6, 12, "Germination", "अंकुरण"),
            _s("flowering", "flowering", 25, 40, "Flowering", "फूल आना"),
            _s("pegging", "vegetative", 35, 55, "Pegging (pegs enter soil)", "खूँटी बनना (मिट्टी में जाना)"),
            _s("pod_filling", "fruiting", 55, 95, "Pod development", "फली विकास"),
            _s("harvest", "harvest", 100, 125, "Maturity and harvest", "पकना और खुदाई"),
        ],
    },
    "wheat": {
        "en": "Wheat", "hi": "गेहूँ", "group": "cereal", "season": "rabi", "classifier": "Wheat",
        "sowing": {"en": "Rabi: 10–30 November with irrigation; late sowing up to 20 December lowers yield.",
                   "hi": "रबी: सिंचाई के साथ 10–30 नवंबर; 20 दिसंबर तक की देर से बुवाई में उपज घटती है।"},
        "soil": {"en": "Irrigated medium land, loam to clay loam.", "hi": "सिंचित मध्यम ज़मीन, दोमट से चिकनी दोमट।"},
        "seed": {"en": "100 kg/ha (125 kg/ha late sown), rows 20 cm apart.",
                 "hi": "100 किलो/हेक्टेयर (देर से बुवाई में 125 किलो), कतार 20 सेमी।"},
        "varieties": "HD-2967, K-9107, HUW-234 (late), DBW-187",
        "stages": [
            _s("germination", "germination", 5, 10, "Germination", "अंकुरण"),
            _s("crown_root", "vegetative", 18, 25, "Crown root initiation (1st irrigation)", "शिखर जड़ निकलना (पहली सिंचाई)"),
            _s("tillering", "vegetative", 30, 50, "Tillering", "कल्ले निकलना"),
            _s("heading", "flowering", 75, 95, "Heading and flowering", "बाली निकलना और फूल"),
            _s("grain_filling", "fruiting", 90, 115, "Grain filling", "दाना भरना"),
            _s("harvest", "harvest", 115, 135, "Maturity and harvest", "पकना और कटाई"),
        ],
    },
    "chana": {
        "en": "Chickpea (Chana)", "hi": "चना", "group": "pulse", "season": "rabi", "classifier": "Gram",
        "sowing": {"en": "Mid October to mid November, on residual moisture after rice.",
                   "hi": "मध्य अक्टूबर से मध्य नवंबर, धान के बाद बची नमी में।"},
        "soil": {"en": "Well-drained loam to clay loam; one irrigation at pod formation helps.",
                 "hi": "अच्छे जल-निकास वाली दोमट से चिकनी दोमट; फली बनते समय एक सिंचाई फ़ायदेमंद।"},
        "seed": {"en": "75–80 kg/ha, rows 30 cm apart; treat seed with Rhizobium.",
                 "hi": "75–80 किलो/हेक्टेयर, कतार 30 सेमी; बीज को राइज़ोबियम से उपचारित करें।"},
        "varieties": "Birsa Chana-3, Pusa-256, KPG-59, JG-14",
        "stages": [
            _s("germination", "germination", 6, 12, "Germination", "अंकुरण"),
            _s("branching", "vegetative", 25, 45, "Branching (nipping at 30–35 days)", "शाखाएँ (30–35 दिन पर खुटाई)"),
            _s("flowering", "flowering", 50, 75, "Flowering", "फूल आना"),
            _s("pod_filling", "fruiting", 70, 100, "Pod formation and filling", "फली बनना और भरना"),
            _s("harvest", "harvest", 100, 130, "Maturity and harvest", "पकना और कटाई"),
        ],
    },
    "mustard": {
        "en": "Mustard (Sarson / Rai)", "hi": "सरसों / राई", "group": "oilseed", "season": "rabi",
        "classifier": "Mustard oil",
        "sowing": {"en": "1–25 October (up to mid November with lower yield).",
                   "hi": "1–25 अक्टूबर (मध्य नवंबर तक, पर उपज कम)।"},
        "soil": {"en": "Loam to sandy loam; sulphur fertiliser improves oil content.",
                 "hi": "दोमट से बलुई दोमट; सल्फ़र खाद से तेल की मात्रा बढ़ती है।"},
        "seed": {"en": "5–6 kg/ha, rows 30–45 cm; thin to 10–15 cm at 15–20 days.",
                 "hi": "5–6 किलो/हेक्टेयर, कतार 30–45 सेमी; 15–20 दिन पर पौधे 10–15 सेमी पर छाँटें।"},
        "varieties": "Shivani, Pusa Mustard-25, NRCHB-101, Varuna",
        "stages": [
            _s("germination", "germination", 4, 8, "Germination", "अंकुरण"),
            _s("rosette", "vegetative", 20, 35, "Rosette / leaf growth", "पत्तियों का गुच्छा / बढ़वार"),
            _s("flowering", "flowering", 40, 60, "Flowering", "फूल आना"),
            _s("siliqua", "fruiting", 60, 90, "Pod (siliqua) filling", "फली भरना"),
            _s("harvest", "harvest", 105, 130, "Maturity and harvest", "पकना और कटाई"),
        ],
    },
    "potato": {
        "en": "Potato", "hi": "आलू", "group": "vegetable", "season": "rabi", "classifier": None,
        "sowing": {"en": "Plant seed tubers late October to mid November.", "hi": "बीज कंद अक्टूबर के अंत से मध्य नवंबर तक लगाएँ।"},
        "soil": {"en": "Loose, well-drained sandy loam, pH 5.2–6.5; earth up at 25–30 days.",
                 "hi": "भुरभुरी, अच्छे जल-निकास वाली बलुई दोमट, pH 5.2–6.5; 25–30 दिन पर मिट्टी चढ़ाएँ।"},
        "seed": {"en": "25–30 q/ha of 30–40 g seed tubers, 60 × 20 cm.", "hi": "30–40 ग्राम के बीज कंद 25–30 क्विंटल/हेक्टेयर, 60 × 20 सेमी।"},
        "varieties": "Kufri Jyoti, Kufri Pukhraj, Kufri Ashoka",
        "stages": [
            _s("germination", "germination", 12, 25, "Sprouting / emergence", "अंकुर निकलना"),
            _s("tuber_initiation", "vegetative", 30, 45, "Stolon and tuber initiation", "कंद बनना शुरू"),
            _s("bulking", "fruiting", 45, 80, "Tuber bulking", "कंद मोटा होना"),
            _s("harvest", "harvest", 85, 110, "Haulm cutting and harvest", "डंठल काटना और खुदाई"),
        ],
    },
    "tomato": {
        "en": "Tomato", "hi": "टमाटर", "group": "vegetable", "season": "rabi", "classifier": "Tomato",
        "sowing": {"en": "Nursery: August–September (Rabi crop) or June–July (rainy crop).",
                   "hi": "नर्सरी: अगस्त–सितंबर (रबी फसल) या जून–जुलाई (बरसाती फसल)।"},
        "soil": {"en": "Well-drained loam, pH 6.0–7.0; stake plants.", "hi": "अच्छे जल-निकास वाली दोमट, pH 6.0–7.0; पौधों को सहारा दें।"},
        "seed": {"en": "400–500 g/ha in nursery; transplant at 60 × 45 cm.", "hi": "नर्सरी में 400–500 ग्राम/हेक्टेयर; 60 × 45 सेमी पर रोपाई।"},
        "varieties": "Swarna Lalima, Swarna Naveen, Arka Rakshak, Pusa Ruby",
        "stages": [
            _s("germination", "germination", 6, 12, "Germination in nursery", "नर्सरी में अंकुरण"),
            _s("transplanting", "transplant", 25, 35, "Transplanting", "रोपाई"),
            _s("flowering", "flowering", 50, 70, "Flowering", "फूल आना"),
            _s("fruit_set", "fruiting", 60, 85, "Fruit set and development", "फल बनना और बढ़ना"),
            _s("harvest", "harvest", 80, 115, "First harvest", "पहली तुड़ाई"),
        ],
    },
}

# Advice for a stage that came early or late, or is overdue (due but not seen).
ADVICE: dict[tuple[str, str], dict[str, str]] = {
    ("germination", "late"): {
        "en": "Slow germination. Check soil moisture (too dry or waterlogged), sowing depth (2–3 times the seed size) "
              "and cold soil. Do a 100-seed germination test on the remaining seed: below 80% means use fresh certified seed.",
        "hi": "अंकुरण धीमा है। मिट्टी की नमी (बहुत सूखी या पानी भरा), बुवाई की गहराई (बीज के आकार की 2–3 गुना) और ठंडी मिट्टी जाँचें। "
              "बचे बीज का 100 दानों का अंकुरण परीक्षण करें: 80% से कम हो तो नया प्रमाणित बीज लें।"},
    ("germination", "overdue"): {
        "en": "Seedlings have not come up in the usual time. Dig up a few seeds: if rotten, re-sow with seed treated with "
              "Trichoderma (4–5 g/kg) or a fungicide as per its label; if patchy, gap-fill within 7–10 days.",
        "hi": "सामान्य समय में पौधे नहीं निकले। कुछ बीज खोदकर देखें: सड़ गए हों तो ट्राइकोडर्मा (4–5 ग्राम/किलो) या लेबल के अनुसार "
              "फफूंदनाशक से उपचारित बीज दोबारा बोएँ; कहीं-कहीं खाली हो तो 7–10 दिन में खाली जगह भरें।"},
    ("germination", "early"): {
        "en": "Quick emergence is fine. Thin seedlings to the right spacing and keep the soil moist, not flooded.",
        "hi": "जल्दी अंकुरण ठीक है। पौधों को सही दूरी पर छाँटें और मिट्टी नम रखें, पानी न भरें।"},
    ("transplant", "late"): {
        "en": "Seedlings older than about 30–35 days establish and tiller poorly. Plant 3–4 seedlings per hill at closer "
              "spacing and apply the nitrogen dose your soil health card recommends at transplanting.",
        "hi": "30–35 दिन से पुराने पौधे ठीक से नहीं जमते और कम कल्ले देते हैं। एक जगह 3–4 पौधे पास-पास लगाएँ और रोपाई पर "
              "मृदा स्वास्थ्य कार्ड के अनुसार नाइट्रोजन दें।"},
    ("transplant", "overdue"): {
        "en": "Transplanting is overdue. Transplant as soon as the field is ready; keep the nursery watered and do not "
              "let seedlings get older than 35–40 days.",
        "hi": "रोपाई में देर हो रही है। खेत तैयार होते ही रोपाई करें; नर्सरी में पानी दें और पौधे 35–40 दिन से पुराने न होने दें।"},
    ("transplant", "early"): {
        "en": "Very young seedlings are delicate. Keep shallow water (2–3 cm) for the first week and fill gaps after 7 days.",
        "hi": "बहुत छोटे पौधे नाज़ुक होते हैं। पहले हफ़्ते 2–3 सेमी पानी रखें और 7 दिन बाद खाली जगह भरें।"},
    ("vegetative", "late"): {
        "en": "Slow growth: usually nitrogen shortage, weeds or dry soil. Weed now, top-dress urea as per your soil health "
              "card and irrigate if there has been no rain for 7–10 days.",
        "hi": "बढ़वार धीमी है: अक्सर नाइट्रोजन की कमी, खरपतवार या सूखी मिट्टी। अभी निराई करें, मृदा स्वास्थ्य कार्ड के अनुसार "
              "यूरिया दें और 7–10 दिन बारिश न हो तो सिंचाई करें।"},
    ("vegetative", "overdue"): {
        "en": "This growth stage is overdue. Look for yellowing, pests at the base or a hard soil crust, and ask the "
              "block agriculture office or KVK to visit if the crop looks stunted.",
        "hi": "यह बढ़वार चरण देर से है। पीलापन, जड़ के पास कीट या मिट्टी की सख़्त परत देखें; फसल बौनी लगे तो प्रखंड कृषि "
              "कार्यालय या KVK को बुलाएँ।"},
    ("vegetative", "early"): {
        "en": "Fast growth. Watch for lodging and pests on lush leaves; do not add extra nitrogen.",
        "hi": "तेज़ बढ़वार। गिरने और हरी पत्तियों पर कीटों से सावधान रहें; अतिरिक्त नाइट्रोजन न दें।"},
    ("flowering", "late"): {
        "en": "Flowering is late, often from moisture stress, low phosphorus/potash or a long-duration variety. Flowering "
              "is the most water-critical stage: irrigate if the soil is dry, and do not spray insecticide during the "
              "morning flowering hours.",
        "hi": "फूल देर से आ रहे हैं, अक्सर पानी की कमी, फ़ॉस्फ़ोरस/पोटाश की कमी या लंबी अवधि की किस्म से। फूल आना पानी के लिए "
              "सबसे ज़रूरी समय है: मिट्टी सूखी हो तो सिंचाई करें और सुबह फूल खुलने के समय कीटनाशक न छिड़कें।"},
    ("flowering", "overdue"): {
        "en": "No flowering yet. Check for stem borer or bud damage and moisture stress, and confirm the variety's "
              "duration with the seed seller or KVK.",
        "hi": "अभी तक फूल नहीं आए। तना छेदक या कली की क्षति और पानी की कमी देखें; किस्म की अवधि बीज विक्रेता या KVK से पता करें।"},
    ("flowering", "early"): {
        "en": "Early flowering can be a sign of heat or drought stress. Irrigate and check the variety suits this season.",
        "hi": "जल्दी फूल आना गर्मी या सूखे के तनाव का संकेत हो सकता है। सिंचाई करें और देखें कि किस्म इस मौसम के लिए सही है।"},
    ("fruiting", "late"): {
        "en": "Grain/pod/fruit filling is slow. Keep the soil moist, give potash if your soil card shows a shortage, and "
              "scout for pod borer, stem borer or fruit borer; use pheromone traps before spraying.",
        "hi": "दाना/फली/फल धीरे भर रहे हैं। मिट्टी नम रखें, मृदा कार्ड में कमी हो तो पोटाश दें, और फली छेदक, तना छेदक या फल "
              "छेदक देखें; छिड़काव से पहले फेरोमोन ट्रैप लगाएँ।"},
    ("fruiting", "overdue"): {
        "en": "Filling is overdue: possible pest damage, poor pollination or drought. Report it with photos so an officer "
              "can advise.",
        "hi": "भराई में देर है: कीट क्षति, कम परागण या सूखा हो सकता है। फ़ोटो के साथ शिकायत दर्ज करें ताकि अधिकारी सलाह दे सकें।"},
    ("fruiting", "early"): {
        "en": "Early filling is usually fine; protect the crop from birds and keep moisture steady.",
        "hi": "जल्दी भराई आमतौर पर ठीक है; फसल को पक्षियों से बचाएँ और नमी बनाए रखें।"},
    ("harvest", "late"): {
        "en": "Late harvest causes grain shedding and pod shattering. Harvest when 80–85% of grains/pods are mature and dry "
              "the produce to 12–14% moisture before storing.",
        "hi": "देर से कटाई में दाने झड़ते और फलियाँ फटती हैं। 80–85% दाने/फलियाँ पकने पर कटाई करें और भंडारण से पहले 12–14% नमी "
              "तक सुखाएँ।"},
    ("harvest", "overdue"): {
        "en": "Harvest is overdue. Harvest as soon as the weather is dry to avoid losses in the field.",
        "hi": "कटाई में देर हो रही है। खेत में नुकसान से बचने के लिए मौसम सूखा होते ही कटाई करें।"},
    ("harvest", "early"): {
        "en": "Harvesting too early lowers yield and quality. Check the maturity signs (hard grain, dry pods, yellow "
              "leaves) before cutting.",
        "hi": "बहुत जल्दी कटाई से उपज और गुणवत्ता घटती है। काटने से पहले पकने के लक्षण (सख़्त दाना, सूखी फली, पीली पत्तियाँ) देखें।"},
}

ON_TIME = {"en": "On track for this stage.", "hi": "यह चरण समय पर है।"}
PHOTO_MISMATCH = {
    "en": "The photo does not look like {crop}. Take a clear daylight photo of the plants in this field and upload it again.",
    "hi": "फ़ोटो {crop} जैसी नहीं लग रही। इसी खेत के पौधों की दिन की रोशनी में साफ़ फ़ोटो लेकर फिर से अपलोड करें।",
}
CONTACT = {
    "en": "Varieties and local conditions differ: confirm with your block agriculture office, KVK or Kisan Call Centre "
          "(1800-180-1551, free).",
    "hi": "किस्म और स्थानीय हालात अलग होते हैं: प्रखंड कृषि कार्यालय, KVK या किसान कॉल सेंटर (1800-180-1551, निःशुल्क) से पुष्टि करें।",
}


class CalendarError(ValueError):
    """A recording that breaks the crop's timeline rules; the message is shown to the farmer."""


def get_crop(key: str) -> dict:
    if key not in CROPS:
        raise CalendarError("Unknown crop")
    return CROPS[key]


def overdue_grace(stage: Stage) -> int:
    return max(5, round(stage.end * 0.15))


def earliest_allowed(stage: Stage) -> int:
    """A stage seen before this day is almost certainly the wrong stage or a wrong sowing date."""
    return max(0, int(stage.start * 0.6) - 1)


def timing(stage: Stage, day: int) -> str:
    if day < stage.start:
        return "early"
    if day > stage.end:
        return "late"
    return "on_time"


def validate_record(crop_key: str, stage_key: str, sown_on: date, observed_on: date, recorded: list[dict],
                    today: date) -> Stage:
    """Check a new stage observation against the crop's timeline and what is already recorded.

    `recorded` is the list of stage records so far, in order. Stages must be recorded in order,
    on or after sowing and the previous stage, never in the future, and not impossibly early.
    """
    stages = get_crop(crop_key)["stages"]
    keys = [s.key for s in stages]
    if stage_key not in keys:
        raise CalendarError("This stage does not belong to this crop.")
    idx = keys.index(stage_key)
    if idx != len(recorded):
        if idx < len(recorded):
            raise CalendarError("This stage is already recorded. Remove it first to record it again.")
        raise CalendarError(f"Record '{stages[len(recorded)].en}' first: stages must be recorded in order.")
    if observed_on > today:
        raise CalendarError("The observation date cannot be in the future.")
    if observed_on < sown_on:
        raise CalendarError("The observation date cannot be before the sowing date.")
    if recorded and observed_on < date.fromisoformat(recorded[-1]["observed_on"]):
        raise CalendarError("This stage cannot come before the previous stage's date.")
    stage = stages[idx]
    day = (observed_on - sown_on).days
    if day < earliest_allowed(stage):
        raise CalendarError(f"Day {day} after sowing is too early for '{stage.en}' (usually day {stage.start}–"
                            f"{stage.end}). Check the stage and the sowing date.")
    return stage


def analyse(crop_key: str, sown_on: date, recorded: list[dict], today: date) -> dict:
    """Per-stage status and advice, plus whether the timeline can be submitted for officer review."""
    crop = get_crop(crop_key)
    by_key = {r["stage"]: r for r in recorded}
    day_now = (today - sown_on).days
    rows, issues = [], []
    for st in crop["stages"]:
        r = by_key.get(st.key)
        row = {"stage": st.key, "kind": st.kind, "name": {"en": st.en, "hi": st.hi}, "start": st.start, "end": st.end}
        if r:
            day = (date.fromisoformat(r["observed_on"]) - sown_on).days
            status = "needs_photo_check" if r.get("photo_check") == "mismatch" else timing(st, day)
            row.update(day=day, observedOn=r["observed_on"], status=status)
        elif day_now > st.end + overdue_grace(st):
            row.update(status="overdue")
        elif day_now >= st.start:
            row.update(status="due")
        else:
            row.update(status="upcoming")
        status = row["status"]
        if status == "needs_photo_check":
            row["advice"] = {k: v.format(crop=crop[k]) for k, v in PHOTO_MISMATCH.items()}
        elif status in ("early", "late", "overdue"):
            row["advice"] = ADVICE[(st.kind, status)]
        elif status == "on_time":
            row["advice"] = ON_TIME
        if status in ("early", "late", "overdue", "needs_photo_check"):
            issues.append(st.key)
        rows.append(row)

    # Submittable once every stage that has started is recorded, in order, with a verified photo.
    blocking = [r for r in rows if r["status"] in ("due", "overdue", "needs_photo_check")]
    done = sum(1 for r in rows if "observedOn" in r)
    return {
        "dayAfterSowing": day_now,
        "stages": rows,
        "recorded": done,
        "total": len(rows),
        "issues": issues,
        "canSubmit": done > 0 and not blocking,
        "blockingStages": [r["stage"] for r in blocking],
        "contact": CONTACT,
    }


def catalogue() -> list[dict]:
    out = []
    for key, c in CROPS.items():
        out.append({
            "key": key, "name": {"en": c["en"], "hi": c["hi"]}, "group": c["group"], "season": c["season"],
            "sowing": c["sowing"], "soil": c["soil"], "seed": c["seed"], "varieties": c["varieties"],
            "photoCheck": bool(c["classifier"]),
            "stages": [{"key": s.key, "kind": s.kind, "start": s.start, "end": s.end, "name": {"en": s.en, "hi": s.hi}}
                       for s in c["stages"]],
        })
    return out
