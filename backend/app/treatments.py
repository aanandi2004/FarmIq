"""
Treatment knowledge base for FarmIQ.

IMPORTANT SAFETY AND DESIGN NOTES:
  - All information is informational decision support.
  - We do NOT provide specific pesticide doses, mixing instructions, or re-entry
    intervals because those are jurisdiction-, product-, and situation-specific.
  - All entries link to reputable public agricultural guidance where possible.
  - Every TreatmentInfo carries the standard disclaimer in schemas.py.

If a specific (crop, disease) pair is not in the KB, we return a generic
"seek professional diagnosis" entry rather than fabricating data.
"""
from __future__ import annotations

from typing import Dict, Optional

from .schemas import TreatmentInfo


# Primary lookup key: (crop_lower, disease_lower_stripped)
def _k(crop: str, disease: str) -> str:
    return (crop.strip().lower(), disease.strip().lower())


KB: Dict[tuple[str, str], TreatmentInfo] = {}


def _add(crop: str, disease: str, **kwargs) -> None:
    KB[_k(crop, disease)] = TreatmentInfo(
        disease=disease,
        crop=crop,
        organic_treatment=kwargs.get("organic_treatment", []),
        chemical_control=kwargs.get("chemical_control", []),
        prevention=kwargs.get("prevention", []),
        environmental_management=kwargs.get("environmental_management", []),
    )


# ========================= POTATO =========================

_add("potato", "early blight",
    organic_treatment=[
        "Remove and destroy infected crop debris at season end to reduce overwintering inoculum.",
        "Apply copper-based fungicides (Bordeaux mixture, fixed copper) on a protective schedule — "
        "follow local organic regulations and product labels.",
        "Use Bacillus subtilis- or Bacillus amyloliquefaciens-based biocontrol products as a foliar spray "
        "early in disease development.",
    ],
    chemical_control=[
        "Protectant fungicides such as chlorothalonil or mancozeb applied before infection are effective.",
        "For curative control when symptoms appear, systemic products (e.g., those containing "
        "azoxystrobin, pyraclostrobin, or difenoconazole) may be used according to label — "
        "rotate mode-of-action groups to avoid fungicide resistance. ALWAYS consult a local "
        "certified agronomist and follow national registration and label requirements.",
    ],
    prevention=[
        "Plant certified, disease-free seed potatoes — do not use saved seed from infected crops.",
        "Choose resistant potato cultivars where available (e.g., varieties with known early-blight resistance).",
        "Maintain adequate plant nutrition (especially potassium) to support foliage health.",
    ],
    environmental_management=[
        "Practice 3–4 year crop rotation away from solanaceous crops (potato, tomato, pepper, eggplant).",
        "Increase in-row and between-row spacing to improve air circulation and leaf drying.",
        "Use drip or furrow irrigation; avoid overhead sprinkler irrigation that wets the canopy.",
        "Hill potatoes properly to protect tubers from foliar-borne spore wash.",
    ],
)

_add("potato", "late blight",
    organic_treatment=[
        "Copper-based products (e.g., fixed copper, Bordeaux mixture) as protectant sprays; "
        "start before infection risk periods and repeat per label.",
        "Biocontrol organisms such as Bacillus subtilis and Trichoderma species — use as part of "
        "an integrated program, not standalone during high-pressure periods.",
        "Rogue and destroy (bury/burn) any early infected plants immediately.",
    ],
    chemical_control=[
        "This is a high-risk disease: protective fungicides (mancozeb, chlorothalonil) + systemic "
        "anti-oomycete products (e.g., mefenoxam, metalaxyl-M, fluopicolide, cymoxanil, propamocarb) "
        "applied according to disease forecasting models are standard. Rotate FRAC groups strictly; "
        "NEVER rely on a single mode of action. Consult your local plant-diagnostic lab / extension "
        "service for resistance status and legal, registered options — laws vary by country/region.",
    ],
    prevention=[
        "Plant certified seed; destroy all volunteer potatoes and cull piles near the field.",
        "Select late-blight resistant cultivars (e.g., Defender, Elba, Sarpo Mira) when available.",
        "Closely monitor weather: cool (10–20°C / 50–68°F), wet, high-humidity periods favor the disease.",
    ],
    environmental_management=[
        "Avoid overhead irrigation in the evening so foliage dries quickly; water early morning.",
        "Maximize row spacing and orient rows parallel to prevailing wind to speed drying.",
        "Use a late-blight forecasting system (e.g., BLITECAST, NEG-FRY) to time sprays rather than calendar sprays.",
        "At vine kill, allow 2–3 weeks of dry conditions before harvest to reduce tuber infection risk.",
    ],
)

_add("potato", "healthy",
    organic_treatment=[
        "No disease treatment needed — maintain a regular preventive field-monitoring schedule.",
    ],
    chemical_control=[
        "No disease-specific product needed. Follow a standard protective program guided by local extension.",
    ],
    prevention=[
        "Continue crop rotation, certified seed, balanced nutrition, and good water management.",
    ],
    environmental_management=[
        "Keep the canopy dry where practical; scout weekly and record observations for future planning.",
    ],
)


# ========================= TOMATO =========================

_add("tomato", "bacterial spot",
    organic_treatment=[
        "Fixed copper products applied on a 7–10 day protective schedule, starting at transplant.",
        "Biocontrol: Bacillus amyloliquefaciens / B. subtilis-based products; integrate with copper.",
        "Remove and destroy severely infected transplants before field setting.",
    ],
    chemical_control=[
        "Copper bactericides remain the standard protective material in conventional programs as well; "
        "some programs mix copper with mancozeb. Avoid mechanical cultivation when foliage is wet. "
        "Resistance to streptomycin is common — do not rely on it without a sensitivity test. "
        "Consult a local specialist for registered products in your jurisdiction.",
    ],
    prevention=[
        "Use certified, pathogen-free seed and transplants. Hot-water seed treatment (50°C / 122°F "
        "for 25 min) can reduce seedborne inoculum if performed correctly.",
        "Resistant cultivars are available for some Xanthomonas races — check for T2–T5 resistance.",
        "Disinfest tools, stakes, and equipment between fields; handle plants when dry.",
    ],
    environmental_management=[
        "Practice 2–3 year crop rotation away from tomato/pepper and remove solanaceous weeds.",
        "Avoid overhead irrigation; use drip. Improve plant spacing and pruning for air flow.",
        "Work fields only when leaves are fully dry to prevent bacterial spread on hands/equipment.",
    ],
)

_add("tomato", "early blight",
    organic_treatment=[
        "Mulch the soil under plants to prevent soil splash of spores onto lower leaves.",
        "Apply copper fungicides or Bacillus subtilis products on a protectant schedule starting before symptoms.",
        "Remove the lowest 2–3 leaf branches (pruning for air flow) once the first fruit truss is set.",
    ],
    chemical_control=[
        "Protectant fungicides (chlorothalonil, mancozeb) on a 7–10 day schedule; tank-mix or rotate "
        "with systemic QoI / SDHI / DMI products where registered if disease pressure is high. "
        "Follow FRAC resistance-management guidelines and local regulations.",
    ],
    prevention=[
        "Plant resistant or tolerant cultivars (many modern hybrids carry early-blight tolerance).",
        "Use a 3-year rotation out of solanaceous crops.",
        "Control susceptible weeds such as nightshade and volunteer tomatoes.",
    ],
    environmental_management=[
        "Use drip irrigation, avoid overhead watering.",
        "Stake or trellis plants; prune basal suckers for better airflow.",
        "Maintain balanced soil fertility — avoid excessive nitrogen that promotes lush, susceptible foliage.",
    ],
)

_add("tomato", "late blight",
    organic_treatment=[
        "Protectant copper sprays on a tight schedule during cool, wet periods; use the maximum labeled rate.",
        "Remove infected foliage/entire plants as soon as symptoms appear and destroy them (do NOT compost).",
        "Biocontrol products (Bacillus, Trichoderma, phosphite formulations) as part of an integrated program.",
    ],
    chemical_control=[
        "Use anti-oomycete systemic fungicides (e.g., mefenoxam, fluopicolide, cymoxanil, propamocarb) "
        "mixed with a multi-site protectant (mancozeb/chlorothalonil). Strictly rotate FRAC codes. "
        "This is a fast-moving, quarantine-relevant pathogen — engage local extension immediately.",
    ],
    prevention=[
        "Start with certified transplants; inspect every tray before setting.",
        "Grow resistant hybrids (Ph-1, Ph-2, Ph-3 genes) where commercially available.",
        "Monitor weather: 10–20°C (50–68°F) and extended leaf wetness are high-risk.",
    ],
    environmental_management=[
        "Maximize air flow with wide spacing, open-canopy trellising, and proper pruning.",
        "Avoid evening irrigation; water early morning using drip.",
        "Clear nightshade-family weeds that can host the pathogen near the crop.",
    ],
)

_add("tomato", "leaf mold",
    organic_treatment=[
        "Apply copper products or Bacillus-based products protectively under high-humidity conditions.",
        "Prune lower leaves and dense suckers to reduce canopy humidity.",
    ],
    chemical_control=[
        "Protectant fungicides (chlorothalonil, mancozeb) plus systemic DMI/QoI/SDHI options where "
        "resistance is not present. Follow label rates and FRAC rotations.",
    ],
    prevention=[
        "Use leaf-mold resistant cultivars (many greenhouse hybrids carry Cf resistance genes).",
        "Use disease-free seed; disinfest seed if saved.",
    ],
    environmental_management=[
        "Ventilate aggressively in greenhouse/high-tunnel production to keep relative humidity below 85%.",
        "Heat the greenhouse at night if needed to prevent leaf wetness from dew.",
        "Avoid wetting leaves when watering; use drip.",
    ],
)

_add("tomato", "septoria leaf spot",
    organic_treatment=[
        "Apply copper or Bacillus-based products protectively every 7–10 days starting early.",
        "Remove and destroy heavily infected lower leaves.",
    ],
    chemical_control=[
        "Chlorothalonil or mancozeb are the primary protectants; combine with systemic QoI/DMI products "
        "under high pressure. Rotate FRAC codes.",
    ],
    prevention=[
        "3-year rotation out of solanaceous crops; remove susceptible weeds.",
        "Mulch soil surface to prevent rain splash from soil to foliage.",
        "Use pathogen-free seed.",
    ],
    environmental_management=[
        "Drip irrigation; avoid overhead watering.",
        "Stake plants and prune for air movement.",
    ],
)

_add("tomato", "two spotted spider mite",
    organic_treatment=[
        "Release predatory mites (Phytoseiulus persimilis, Neoseiulus californicus) at first sign.",
        "Apply insecticidal soap, horticultural oil (NEVER in full sun / high temps), "
        "or azadirachtin (neem) products — ensure coverage of leaf undersides.",
    ],
    chemical_control=[
        "Miticides (e.g., abamectin, bifenazate, spiromesifen, etoxazole) are often needed; "
        "rotate IRAC groups because spider mites develop resistance extremely quickly. "
        "Avoid broad-spectrum insecticides that kill predatory mites (especially pyrethroids).",
    ],
    prevention=[
        "Scout leaf undersides weekly with a hand lens; use yellow/blue sticky traps.",
        "Keep dust down on road edges — dusty conditions favor mite outbreaks.",
        "Maintain beneficial insect habitat (flowering insectary strips).",
    ],
    environmental_management=[
        "Provide adequate irrigation — water-stressed plants favor mites.",
        "In greenhouse, raise humidity slightly and use overhead sprinkling (cool water, brief) to suppress.",
    ],
)

_add("tomato", "target spot",
    organic_treatment=[
        "Protective copper or Bacillus sprays when humidity is high.",
        "Remove infected leaf litter at end of season.",
    ],
    chemical_control=[
        "Chlorothalonil, mancozeb, plus strobilurin or SDHI mixes per label under high pressure.",
    ],
    prevention=[
        "Choose tolerant cultivars where available.",
        "Destroy plant debris post-harvest; rotate crops.",
    ],
    environmental_management=[
        "Improve canopy airflow — wider spacing, trellising, pruning.",
        "Keep foliage dry via drip irrigation.",
    ],
)

_add("tomato", "mosaic virus",
    organic_treatment=[
        "Remove and destroy all infected plants immediately — there is NO curative treatment for viruses.",
        "Disinfest all tools, stakes, and hands with 10% bleach or approved disinfectant between plants.",
    ],
    chemical_control=[
        "No chemical controls eliminate a virus once a plant is infected. Mineral oil sprays can reduce "
        "aphid/mechanical transmission to neighboring plants in some pathosystems — consult an expert.",
    ],
    prevention=[
        "Use virus-indexed, certified seed and transplants; never save seed from infected fruit.",
        "Resistant cultivars (Tm-1, Tm-2²) are the primary tool for ToMV/TMV.",
        "Control aphids and thrips (for other tomato viruses, e.g., TSWV, PYFV).",
    ],
    environmental_management=[
        "Remove solanaceous weeds that can act as virus reservoirs.",
        "Work infected areas LAST in your daily scouting/pruning routine to prevent mechanical spread.",
    ],
)

_add("tomato", "yellow leaf curl virus",
    organic_treatment=[
        "Remove infected plants and double-bag them before disposal; do NOT leave them in the field.",
        "Protect transplants with fine-mesh insect netting to exclude whitefly vectors.",
    ],
    chemical_control=[
        "Insecticides targeting B. tabaci whitefly (neonicotinoids, pymetrozine, pyriproxyfen, etc.) "
        "can reduce vector populations — rotate IRAC groups aggressively because whiteflies develop "
        "resistance quickly. However, insecticides alone cannot stop TYLCV once it enters a field. "
        "Consult a specialist for the legal, effective program in your region.",
    ],
    prevention=[
        "Plant TYLCV-resistant hybrids — this is the ONLY effective, sustainable management tool.",
        "Use a 2-month crop-free / host-free fallow period between plantings where possible.",
        "Install UV-reflective mulches to repel whiteflies early in the season.",
    ],
    environmental_management=[
        "Manage weeds (especially nightshade-family and volunteer tomatoes) in and around the farm — "
        "they are TYLCV reservoirs and whitefly hosts.",
        "Coordinate with neighboring growers for area-wide whitefly management.",
    ],
)

_add("tomato", "healthy",
    organic_treatment=["No disease treatment needed — maintain preventive monitoring."],
    chemical_control=["No disease-specific product needed."],
    prevention=["Continue certified seed/transplants, rotation, fertility, and scouting."],
    environmental_management=["Keep canopy dry, optimize spacing, use drip irrigation."],
)


# ========================= PEPPER =========================

_add("pepper", "bacterial spot",
    organic_treatment=[
        "Copper-based bactericides on a protectant schedule starting at transplant.",
        "Bacillus amyloliquefaciens / B. subtilis products integrated with copper for resistance management.",
        "Remove severely infected transplants; do not plant symptomatic trays.",
    ],
    chemical_control=[
        "Copper + mancozeb is a standard protectant tank-mix where permitted. Avoid streptomycin unless "
        "local sensitivity tests confirm susceptibility. Follow national registration rules.",
    ],
    prevention=[
        "Certified, pathogen-free seed and transplants; hot-water seed treatment (50°C / 25 min) if saving seed.",
        "Resistant pepper cultivars (Bs1, Bs2, Bs3 genes) available against some races of Xanthomonas.",
        "Sanitize hands and tools; avoid moving plants when wet.",
    ],
    environmental_management=[
        "2–3 year crop rotation; remove solanaceous weeds.",
        "Drip irrigation, avoid overhead sprinklers.",
        "Adequate spacing for canopy drying and air flow.",
    ],
)

_add("pepper", "healthy",
    organic_treatment=["No treatment needed — maintain preventive scouting."],
    chemical_control=["No disease-specific product needed."],
    prevention=["Certified seed, clean transplants, rotation, balanced nutrition."],
    environmental_management=["Avoid wetting foliage; maintain air flow."],
)


# ========================= RICE =========================

_add("rice", "bacterial blight",
    organic_treatment=[
        "Apply copper-based bactericides or botanical extracts (e.g., neem formulations) early in the season "
        "as part of an integrated program — efficacy against BB is moderate at best.",
        "Remove and destroy infected stubble and straw after harvest to reduce primary inoculum.",
    ],
    chemical_control=[
        "No highly effective curative bactericide exists; copper + antibiotics such as streptomycin "
        "(where legally registered) are used preventatively during booting. Relying on chemicals alone "
        "fails long-term due to resistance. Contact your national rice research program for guidelines.",
    ],
    prevention=[
        "RESISTANT VARIETIES are the cornerstone (Xa genes, e.g., Xa21, Xa4, xa5, xa13 — "
        "choose varieties pyramided with multiple genes for durable resistance).",
        "Use certified, disease-free seed; do not save seed from infected fields.",
        "Balance N fertilization — excessive late nitrogen favors BB.",
    ],
    environmental_management=[
        "Avoid very close planting; maintain recommended spacing for light and air penetration.",
        "Drain fields periodically when feasible to reduce prolonged flooding at booting.",
        "Control weeds (especially grasses and sedges) that are alternate hosts.",
    ],
)

_add("rice", "blast",
    organic_treatment=[
        "Apply silicon amendments (slag, diatomaceous earth) to soil — reduces blast severity.",
        "Bacillus-based biocontrols and botanical extracts (e.g., neem) in early stages; field response varies.",
        "Deep-plow crop residues post-harvest to bury overwintering inoculum.",
    ],
    chemical_control=[
        "Systemic fungicides (e.g., tricyclazole, isoprothiolane, azoxystrobin, picoxystrobin, "
        "propiconazole combinations) applied between late tillering and panicle initiation to booting. "
        "Alternate FRAC groups; avoid repeated QoI-only use due to resistance risk. "
        "Use local extension / rice-research-organization recommendations.",
    ],
    prevention=[
        "RESISTANT RICE VARIETIES — choose with Pi genes effective against local Magnaporthe populations.",
        "Certified seed; seed treatment to reduce seedling blast.",
        "Avoid excessive nitrogen fertilizer — split applications with more at early growth, less at booting.",
    ],
    environmental_management=[
        "Maintain a shallow permanent flood (5–10 cm) where irrigation allows; excessive alternate "
        "wetting/drying favors blast.",
        "Provide adequate plant spacing; avoid over-seeding dense canopies.",
        "Blast favors cool nights, long dew periods, and heavy cloud cover — scout especially "
        "during / after such weather.",
    ],
)

_add("rice", "brown spot",
    organic_treatment=[
        "Correct soil nutrient deficiencies immediately (especially potassium, manganese, and silicon).",
        "Seed treatment with Trichoderma / Pseudomonas biocontrol products prior to sowing.",
        "Balanced organic amendments / compost to improve soil health.",
    ],
    chemical_control=[
        "Seed treatment + foliar fungicides (e.g., mancozeb, propiconazole, azoxystrobin) when symptoms "
        "appear on the upper canopy. Follow regional recommendations.",
    ],
    prevention=[
        "Use brown-spot tolerant or resistant varieties where available.",
        "Certified, clean seed is critical — this disease is strongly seedborne.",
        "Maintain balanced N-P-K + silicon nutrition; never let the crop go deficient in K.",
    ],
    environmental_management=[
        "Avoid water stress (both drought and poorly-drained / excessively flooded soils) — "
        "brown spot thrives on stressed plants.",
        "Adequate spacing; remove weeds.",
    ],
)

_add("rice", "tungro",
    organic_treatment=[
        "Uproot and destroy (burn or bury) infected clumps immediately when found to reduce inoculum.",
        "Delay planting by 2–3 weeks if possible to synchronize with neighboring fields and break the "
        "leafhopper (Nephotettix spp.) / virus cycle.",
    ],
    chemical_control=[
        "Insecticides target the leafhopper vector (e.g., imidacloprid, thiamethoxam, buprofezin) — "
        "rotate IRAC groups and avoid pyrethroid overuse. Seed treatment with systemic neonicotinoids "
        "protects young seedlings. BUT — resistance is common. Use in conjunction with resistant varieties "
        "and area-wide coordination; consult a rice entomologist.",
    ],
    prevention=[
        "RESISTANT VARIETIES (carrying tsv1, Glh genes, or locally validated resistance) are the foundation.",
        "Synchronous planting across a village/area — 1–2 month rice-free break between crops.",
        "Use certified seed from non-endemic areas.",
    ],
    environmental_management=[
        "Plow under stubble and weeds immediately after harvest; clean bunds of grasses that host leafhoppers.",
        "Yellow sticky traps can monitor leafhopper populations to time action.",
    ],
)


# ========================= FALLBACK =========================

def _generic_treatment(crop: str, disease: str) -> TreatmentInfo:
    """Catch-all fallback for any disease not explicitly in the KB."""
    return TreatmentInfo(
        disease=disease,
        crop=crop,
        organic_treatment=[
            "This specific (crop, disease) combination is not yet in the FarmIQ treatment "
            "knowledge base. Remove and isolate symptomatic plants from healthy stock where "
            "practical to prevent spread.",
        ],
        chemical_control=[
            "Consult your local agricultural extension service or a certified crop-protection "
            "advisor for products registered in your country/region.",
        ],
        prevention=[
            "General preventive practices: crop rotation, certified seed, balanced fertility, "
            "proper spacing, good water management, and regular scouting.",
        ],
        environmental_management=[
            "Improve air circulation and reduce leaf wetness through irrigation scheduling.",
        ],
    )


def get_treatment(crop: str, disease: str) -> Optional[TreatmentInfo]:
    """Return TreatmentInfo or None if crop/disease is empty.

    The returned TreatmentInfo always uses the caller's `disease` string
    (typically the ML output) so that display casing is preserved consistently.
    """
    if not crop or not disease:
        return None
    key = _k(crop, disease)
    if key in KB:
        entry = KB[key]
        # Preserve the caller-provided display name
        return TreatmentInfo(
            disease=disease,
            crop=crop,
            organic_treatment=list(entry.organic_treatment),
            chemical_control=list(entry.chemical_control),
            prevention=list(entry.prevention),
            environmental_management=list(entry.environmental_management),
            disclaimer=entry.disclaimer,
        )
    generic = _generic_treatment(crop, disease)
    generic.disease = disease
    generic.crop = crop
    return generic
